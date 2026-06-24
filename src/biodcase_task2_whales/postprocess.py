from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .model import CLASSES, Config


def moving_average_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.stack([np.convolve(row, kernel, mode="same") for row in x], axis=0)


def temporal_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / max(union, 1e-9)


def temporal_nms(events: List[Tuple[str, float, float, float]], iou_thr: float = 0.50) -> List[Tuple[str, float, float, float]]:
    kept: List[Tuple[str, float, float, float]] = []
    for label in CLASSES:
        evs = [e for e in events if e[0] == label]
        evs.sort(key=lambda x: x[3], reverse=True)
        while evs:
            best = evs.pop(0)
            kept.append(best)
            evs = [e for e in evs if temporal_iou((best[1], best[2]), (e[1], e[2])) < iou_thr]
    kept.sort(key=lambda x: (x[1], x[0]))
    return kept


def segments_from_probs(probs: np.ndarray, cfg: Config, thresholds: Dict[str, float]) -> List[Tuple[str, float, float, float]]:
    """Convert class x frame probabilities into event tuples (label, start_s, end_s, confidence)."""
    probs = moving_average_1d(probs, cfg.smooth_frames)
    out: List[Tuple[str, float, float, float]] = []
    gap_frames = int(round(cfg.merge_gap_s / cfg.target_hop_s))
    min_frames = max(1, int(round(cfg.min_duration_s / cfg.target_hop_s)))
    max_frames = int(round(cfg.max_duration_s / cfg.target_hop_s))

    for ci, label in enumerate(CLASSES):
        thr = thresholds.get(label, cfg.default_threshold)
        active = probs[ci] >= thr
        if not np.any(active):
            continue
        idx = np.flatnonzero(active)
        groups = []
        s = int(idx[0])
        prev = int(idx[0])
        for j in idx[1:]:
            j = int(j)
            if j - prev <= gap_frames + 1:
                prev = j
            else:
                groups.append((s, prev))
                s = prev = j
        groups.append((s, prev))

        for s, e in groups:
            length = e - s + 1
            if length < min_frames or length > max_frames:
                continue
            start_s = s * cfg.target_hop_s
            end_s = (e + 1) * cfg.target_hop_s
            conf = float(np.max(probs[ci, s:e + 1]))
            out.append((label, start_s, end_s, conf))

    return temporal_nms(out, iou_thr=0.50)
