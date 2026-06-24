from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CLASSES = ["bma", "bmb", "bmz", "bmd", "bpd", "bp20", "bp20plus"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


@dataclass
class Config:
    sr: int = 250
    window_s: float = 16.0
    target_hop_s: float = 0.1
    n_filters: int = 64
    gabor_kernel_sizes: Tuple[int, int, int] = (65, 129, 257)
    f_min: float = 5.0
    f_max: float = 124.0
    embed_dim: int = 32
    branch_depths: Tuple[int, int, int] = (1, 1, 1)
    num_heads: Tuple[int, int, int] = (2, 4, 4)
    window_size: int = 4
    fusion_dim: int = 128
    dropout: float = 0.1
    epochs: int = 40
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 1e-4
    steps_per_epoch: int = 3000
    val_steps: int = 400
    positive_ratio: float = 0.70
    grad_clip: float = 5.0
    amp: bool = True
    seed: int = 1337
    infer_stride_s: float = 0.5
    infer_batch_size: int = 64
    smooth_frames: int = 5
    default_threshold: float = 0.50
    merge_gap_s: float = 0.5
    min_duration_s: float = 0.25
    max_duration_s: float = 30.0

    @property
    def window_samples(self) -> int:
        return int(round(self.window_s * self.sr))

    @property
    def target_hop_samples(self) -> int:
        return int(round(self.target_hop_s * self.sr))

    @property
    def target_frames(self) -> int:
        return int(round(self.window_s / self.target_hop_s))


def load_cfg_from_checkpoint(ckpt: dict) -> Config:
    d = dict(ckpt.get("config", {}))
    for k in ["gabor_kernel_sizes", "branch_depths", "num_heads"]:
        if k in d:
            d[k] = tuple(d[k])
    return Config(**d)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

class LearnablePCEN(nn.Module):
    def __init__(self, channels: int, smooth: int = 31, eps: float = 1e-6):
        super().__init__()
        self.smooth = int(smooth)
        self.eps = eps
        self.log_alpha = nn.Parameter(torch.full((channels,), math.log(0.98)))
        self.log_delta = nn.Parameter(torch.full((channels,), math.log(2.0)))
        self.log_r = nn.Parameter(torch.full((channels,), math.log(0.5)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], nonnegative
        k = self.smooth
        if k > 1:
            M = F.avg_pool1d(x, kernel_size=k, stride=1, padding=k // 2)
            if M.shape[-1] != x.shape[-1]:
                M = M[..., : x.shape[-1]]
        else:
            M = x

        alpha = torch.exp(self.log_alpha).view(1, -1, 1).clamp(0.0, 1.0)
        delta = torch.exp(self.log_delta).view(1, -1, 1).clamp(0.01, 20.0)
        r = torch.exp(self.log_r).view(1, -1, 1).clamp(0.05, 1.0)

        y = (x / (self.eps + M).pow(alpha) + delta).pow(r) - delta.pow(r)
        return y


class GaborLeafBranch(nn.Module):
    """
    LEAF-like trainable frontend:
      learnable complex Gabor filters -> magnitude -> average pooling -> PCEN.
    Different instances use different kernel sizes, giving multi-resolution features.
    """

    def __init__(
        self,
        sr: int,
        n_filters: int,
        kernel_size: int,
        hop_samples: int,
        f_min: float,
        f_max: float,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "Use odd Gabor kernel sizes."

        self.sr = sr
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.hop_samples = hop_samples
        self.f_min = f_min
        self.f_max = f_max

        # Initialize frequencies on a perceptually useful low-frequency grid.
        freqs = np.geomspace(max(f_min, 1e-3), f_max, n_filters)
        q = (freqs - f_min) / (f_max - f_min)
        q = np.clip(q, 1e-4, 1 - 1e-4)
        self.freq_logits = nn.Parameter(torch.tensor(np.log(q / (1 - q)), dtype=torch.float32))

        # sigma in seconds; initialize proportional to kernel duration.
        init_sigma_s = (kernel_size / sr) / 6.0
        self.sigma_unconstrained = nn.Parameter(
            torch.full((n_filters,), math.log(math.exp(init_sigma_s) - 1.0), dtype=torch.float32)
        )

        self.pcen = LearnablePCEN(n_filters, smooth=31)

    def _filters(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = self.kernel_size // 2
        t = torch.arange(-half, half + 1, device=device, dtype=dtype) / float(self.sr)

        freqs = self.f_min + (self.f_max - self.f_min) * torch.sigmoid(self.freq_logits).to(device=device, dtype=dtype)
        sigma = F.softplus(self.sigma_unconstrained).to(device=device, dtype=dtype).clamp(1.0 / self.sr, 4.0)

        tt = t.view(1, -1)
        freqs = freqs.view(-1, 1)
        sigma = sigma.view(-1, 1)

        gauss = torch.exp(-0.5 * (tt / sigma).pow(2))
        real = gauss * torch.cos(2 * math.pi * freqs * tt)
        imag = gauss * torch.sin(2 * math.pi * freqs * tt)

        # Zero-mean and L2 normalize for stability.
        real = real - real.mean(dim=1, keepdim=True)
        imag = imag - imag.mean(dim=1, keepdim=True)
        real = real / (real.norm(dim=1, keepdim=True) + 1e-6)
        imag = imag / (imag.norm(dim=1, keepdim=True) + 1e-6)

        weight = torch.cat([real, imag], dim=0).unsqueeze(1)  # [2F, 1, K]
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, samples]
        x = x.unsqueeze(1)
        weight = self._filters(x.device, x.dtype)
        y = F.conv1d(x, weight, padding=self.kernel_size // 2)
        real, imag = y[:, : self.n_filters], y[:, self.n_filters :]
        mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)

        # Pool to frame rate.
        mag = F.avg_pool1d(
            mag,
            kernel_size=self.hop_samples,
            stride=self.hop_samples,
            ceil_mode=False,
        )
        mag = mag[..., : int(round((x.shape[-1] / self.sr) / (self.hop_samples / self.sr)))]
        mag = self.pcen(mag.clamp_min(0.0))
        return mag.unsqueeze(1)  # [B, 1, F, T]


class MultiResLeafLikeFrontend(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                GaborLeafBranch(
                    sr=cfg.sr,
                    n_filters=cfg.n_filters,
                    kernel_size=k,
                    hop_samples=cfg.target_hop_samples,
                    f_min=cfg.f_min,
                    f_max=cfg.f_max,
                )
                for k in cfg.gabor_kernel_sizes
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [b(x) for b in self.branches]


# -------------------------
# Small Swin implementation
# -------------------------

class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    # x: [B, H, W, C]
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int, B: int) -> torch.Tensor:
    C = windows.shape[-1]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B*nW, N, C]
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj_drop(self.proj(out))
        return out


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, shift_size: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hidden_dim=dim * 4, dropout=dropout)

    def _attn_mask(self, Hp: int, Wp: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.shift_size == 0:
            return None

        img_mask = torch.zeros((1, Hp, Wp, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float("-100.0")).masked_fill(attn_mask == 0, 0.0)
        return attn_mask

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        assert L == H * W

        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = H + pad_b, W + pad_r

        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted = x

        windows = window_partition(shifted, self.window_size)
        mask = self._attn_mask(Hp, Wp, x.device)
        windows = self.attn(windows, mask=mask)

        shifted = window_reverse(windows, self.window_size, Hp, Wp, B)
        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted

        x = x[:, :H, :W, :].contiguous().view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        # x: [B, C, H, W]
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x, H, W


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim * 4)
        self.reduction = nn.Linear(dim * 4, dim * 2, bias=False)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        if H % 2 == 1:
            x = F.pad(x, (0, 0, 0, 0, 0, 1))
            H += 1
        if W % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1, 0, 0))
            W += 1

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        H2, W2 = x.shape[1], x.shape[2]
        x = x.view(B, H2 * W2, 4 * C)
        x = self.reduction(self.norm(x))
        return x, H2, W2


class SwinBranchEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.patch_embed = PatchEmbed(1, cfg.embed_dim)
        dims = [cfg.embed_dim, cfg.embed_dim * 2, cfg.embed_dim * 4]

        self.stage1 = nn.ModuleList([
            SwinBlock(dims[0], cfg.num_heads[0], cfg.window_size, 0, cfg.dropout)
            for _ in range(cfg.branch_depths[0])
        ])
        self.merge1 = PatchMerging(dims[0])

        self.stage2 = nn.ModuleList([
            SwinBlock(
                dims[1],
                cfg.num_heads[1],
                cfg.window_size,
                0 if i % 2 == 0 else cfg.window_size // 2,
                cfg.dropout,
            )
            for i in range(cfg.branch_depths[1])
        ])
        self.merge2 = PatchMerging(dims[1])

        self.stage3 = nn.ModuleList([
            SwinBlock(
                dims[2],
                cfg.num_heads[2],
                cfg.window_size,
                0 if i % 2 == 0 else cfg.window_size // 2,
                cfg.dropout,
            )
            for i in range(cfg.branch_depths[2])
        ])

        self.out_dim = dims[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, H, W = self.patch_embed(x)

        for blk in self.stage1:
            x = blk(x, H, W)
        x, H, W = self.merge1(x, H, W)

        for blk in self.stage2:
            x = blk(x, H, W)
        x, H, W = self.merge2(x, H, W)

        for blk in self.stage3:
            x = blk(x, H, W)

        B, L, C = x.shape
        return x.transpose(1, 2).view(B, C, H, W)


class OriginalWhaleSwin(nn.Module):
    def __init__(self, cfg: Config, n_classes: int = len(CLASSES)):
        super().__init__()
        self.cfg = cfg
        self.frontend = MultiResLeafLikeFrontend(cfg)
        self.encoders = nn.ModuleList([SwinBranchEncoder(cfg) for _ in cfg.gabor_kernel_sizes])

        branch_dim = self.encoders[0].out_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_dim * len(cfg.gabor_kernel_sizes), cfg.fusion_dim, kernel_size=1),
            nn.BatchNorm2d(cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout2d(cfg.dropout),
            nn.Conv2d(cfg.fusion_dim, cfg.fusion_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(cfg.fusion_dim),
            nn.GELU(),
        )
        self.classifier = nn.Conv1d(cfg.fusion_dim, n_classes, kernel_size=1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, samples]
        reps = self.frontend(waveform)
        feats = [enc(rep) for enc, rep in zip(self.encoders, reps)]

        # Align branch feature maps.
        target_h = max(f.shape[-2] for f in feats)
        target_w = max(f.shape[-1] for f in feats)
        feats = [
            F.interpolate(f, size=(target_h, target_w), mode="bilinear", align_corners=False)
            if f.shape[-2:] != (target_h, target_w) else f
            for f in feats
        ]

        x = torch.cat(feats, dim=1)
        x = self.fuse(x)

        # Upsample time to original frame rate and average over frequency.
        x = F.interpolate(x, size=(x.shape[-2], self.cfg.target_frames), mode="bilinear", align_corners=False)
        x = x.mean(dim=2)  # [B, C, T]
        logits = self.classifier(x)  # [B, classes, T]
        return logits


