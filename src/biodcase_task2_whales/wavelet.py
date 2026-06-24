from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import soundfile as sf

try:
    from scipy.signal import fftconvolve
except Exception:  # pragma: no cover
    fftconvolve = None

LABEL_TO_GROUP = {
    "bma": "bmabz",
    "bmb": "bmabz",
    "bmz": "bmabz",
    "bmd": "d",
    "bpd": "d",
    "bp20": "bp",
    "bp20plus": "bp",
}

GROUP_BANDS_HZ = {
    "bmabz": (10.0, 45.0),
    "d": (20.0, 120.0),
    "bp": (10.0, 45.0),
}

GROUP_FREQS_HZ = {
    "bmabz": np.geomspace(7.0, 60.0, 28).astype(np.float32),
    "d": np.geomspace(12.0, 125.0, 36).astype(np.float32),
    "bp": np.geomspace(7.0, 60.0, 28).astype(np.float32),
}


def _read_segment_seconds(path: Path, start_s: float, end_s: float, expected_sr: int) -> tuple[np.ndarray, float]:
    info = sf.info(str(path))
    sr = int(info.samplerate)
    if sr != expected_sr:
        raise RuntimeError(f"{path} has sr={sr}, expected {expected_sr}.")
    start_sample = int(math.floor(start_s * sr))
    end_sample = int(math.ceil(end_s * sr))
    n_samples = max(1, end_sample - start_sample)

    left_pad = max(0, -start_sample)
    file_start = max(0, start_sample)
    file_end = min(info.frames, end_sample)
    read_len = max(0, file_end - file_start)

    if read_len > 0:
        x, _ = sf.read(str(path), start=file_start, frames=read_len, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    else:
        x = np.zeros((0,), dtype=np.float32)

    right_pad = n_samples - left_pad - len(x)
    if left_pad or right_pad:
        x = np.pad(x, (left_pad, max(0, right_pad)), mode="constant")
    if len(x) != n_samples:
        x = x[:n_samples] if len(x) > n_samples else np.pad(x, (0, n_samples - len(x)))
    x = x.astype(np.float32)
    x = x - float(np.mean(x))
    x = x / (float(np.std(x)) + 1e-6)
    return x, float(sr)


def _morlet_kernel(freq_hz: float, sr: float, n_cycles: float = 6.0, support_sigma: float = 3.0) -> np.ndarray:
    sigma = n_cycles / (2.0 * math.pi * max(freq_hz, 1e-6))
    half_n = max(8, int(math.ceil(support_sigma * sigma * sr)))
    t = np.arange(-half_n, half_n + 1, dtype=np.float32) / float(sr)
    wave = np.exp(2j * math.pi * freq_hz * t) * np.exp(-0.5 * (t / sigma) ** 2)
    wave = wave - np.mean(wave)
    wave = wave / (np.sqrt(np.sum(np.abs(wave) ** 2)) + 1e-8)
    return wave.astype(np.complex64)


def _convolve_same(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if fftconvolve is not None:
        return fftconvolve(x, kernel, mode="same")
    return np.convolve(x, kernel, mode="same")


def _wavelet_power_matrix(x: np.ndarray, sr: float, freqs_hz: np.ndarray, n_cycles: float) -> np.ndarray:
    powers = []
    for f in freqs_hz:
        k = _morlet_kernel(float(f), sr, n_cycles=n_cycles)
        y = _convolve_same(x, k)
        powers.append((np.abs(y) ** 2).astype(np.float32))
    return np.stack(powers, axis=0)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(z)))


def wavelet_score_for_event(
    wav_path: Path,
    label: str,
    event_start_s: float,
    event_end_s: float,
    sr: int = 250,
    context_s: float = 2.0,
    n_cycles: float = 6.0,
) -> float:
    """Return the Morlet wavelet verifier score for one candidate event."""
    group = LABEL_TO_GROUP.get(label.lower(), "unknown")
    if group == "unknown":
        return 0.0
    freqs = GROUP_FREQS_HZ[group]
    band_lo, band_hi = GROUP_BANDS_HZ[group]
    band_mask = (freqs >= band_lo) & (freqs <= band_hi)

    read_start_s = event_start_s - context_s
    read_end_s = event_end_s + context_s
    x, sr_float = _read_segment_seconds(wav_path, read_start_s, read_end_s, expected_sr=sr)
    power = _wavelet_power_matrix(x, sr_float, freqs, n_cycles=n_cycles)

    n = power.shape[1]
    t = read_start_s + (np.arange(n, dtype=np.float32) + 0.5) / sr_float
    event_mask = (t >= event_start_s) & (t <= event_end_s)
    if event_mask.sum() < 2:
        return 0.0

    event_power = power[:, event_mask]
    event_total = float(event_power.sum()) + 1e-12
    event_band = power[band_mask][:, event_mask]
    event_band_sum = float(event_band.sum()) + 1e-12
    band_ratio = event_band_sum / event_total

    band_per_time = event_band.sum(axis=0) + 1e-12
    band_max_per_time = event_band.max(axis=0)
    weights = band_per_time / (band_per_time.sum() + 1e-12)
    ridge = float(np.sum((band_max_per_time / band_per_time) * weights))

    context_mask = ~event_mask
    if context_mask.sum() > int(0.25 * sr_float):
        context_band = power[band_mask][:, context_mask]
        event_band_mean = float(event_band.mean()) + 1e-12
        context_band_mean = float(context_band.mean()) + 1e-12
        contrast_db = 10.0 * math.log10(event_band_mean / context_band_mean)
    else:
        contrast_db = 0.0
    contrast_sig = _sigmoid(contrast_db / 6.0)
    return float(0.45 * band_ratio + 0.35 * ridge + 0.20 * contrast_sig)


def keep_with_wavelet(label: str, score: float, thresholds: Dict[str, float]) -> bool:
    group = LABEL_TO_GROUP.get(label.lower(), "unknown")
    if group not in thresholds:
        return True
    return score >= float(thresholds[group])
