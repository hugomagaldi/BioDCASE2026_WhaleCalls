from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
import soundfile as sf


@dataclass
class AudioRecord:
    dataset: str
    filename: str
    path: Path
    duration_s: float


def norm_dataset_name(x: str) -> str:
    return str(x).strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def parse_recording_start_from_filename(filename: str) -> pd.Timestamp:
    """Parse filenames like 2015-02-04T03-00-00_000.wav as UTC."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})", str(filename))
    if not m:
        raise ValueError(f"Cannot parse recording start datetime from filename: {filename}")
    date, hh, mm, ss = m.groups()
    return pd.Timestamp(f"{date}T{hh}:{mm}:{ss}+00:00")


def timestamp_to_iso(ts: pd.Timestamp) -> str:
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat()


def find_wavs(root: Path) -> List[Path]:
    wavs = sorted(root.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav files found under {root}")
    return wavs


def build_audio_records(root: Path) -> List[AudioRecord]:
    records: List[AudioRecord] = []
    for wav in find_wavs(root):
        info = sf.info(str(wav))
        records.append(
            AudioRecord(
                dataset=wav.parent.name,
                filename=wav.name,
                path=wav,
                duration_s=float(info.frames) / float(info.samplerate),
            )
        )
    return records


def read_audio_segment(path: Path, start_sample: int, n_samples: int, expected_sr: int) -> np.ndarray:
    """Read mono audio segment, zero-padding when the window extends beyond file bounds."""
    info = sf.info(str(path))
    sr = int(info.samplerate)
    if sr != expected_sr:
        raise RuntimeError(f"{path} has sr={sr}, expected {expected_sr}.")

    left_pad = max(0, -start_sample)
    file_start = max(0, start_sample)
    file_end = min(info.frames, start_sample + n_samples)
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
    return x.astype(np.float32)


def standardize_wave(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - float(np.mean(x))
    x = x / (float(np.std(x)) + eps)
    return x
