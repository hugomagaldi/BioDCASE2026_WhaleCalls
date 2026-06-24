from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .io_utils import AudioRecord, build_audio_records, parse_recording_start_from_filename, read_audio_segment, standardize_wave, timestamp_to_iso
from .model import CLASSES, Config, OriginalWhaleSwin, load_cfg_from_checkpoint
from .postprocess import segments_from_probs
from .wavelet import keep_with_wavelet, wavelet_score_for_event


def load_json(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    with open(path) as f:
        return json.load(f)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[OriginalWhaleSwin, Config]:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = load_cfg_from_checkpoint(ckpt)
    model = OriginalWhaleSwin(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


@torch.no_grad()
def infer_one_file(
    model: OriginalWhaleSwin,
    record: AudioRecord,
    cfg: Config,
    device: torch.device,
    thresholds: Dict[str, float],
    wavelet_thresholds: Optional[Dict[str, float]] = None,
) -> List[dict]:
    n_global_frames = int(math.ceil(record.duration_s / cfg.target_hop_s))
    sum_probs = np.zeros((len(CLASSES), n_global_frames), dtype=np.float32)
    counts = np.zeros((n_global_frames,), dtype=np.float32)

    max_start = max(0.0, record.duration_s - cfg.window_s)
    starts = list(np.arange(0.0, max_start + 1e-6, cfg.infer_stride_s))
    if not starts or starts[-1] < max_start:
        starts.append(max_start)

    batch_x: List[np.ndarray] = []
    batch_starts: List[float] = []

    def flush() -> None:
        nonlocal batch_x, batch_starts, sum_probs, counts
        if not batch_x:
            return
        x = torch.from_numpy(np.stack(batch_x)).to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        for p, st in zip(probs, batch_starts):
            frame0 = int(round(st / cfg.target_hop_s))
            frame1 = min(n_global_frames, frame0 + cfg.target_frames)
            take = frame1 - frame0
            if take <= 0:
                continue
            sum_probs[:, frame0:frame1] += p[:, :take]
            counts[frame0:frame1] += 1.0
        batch_x = []
        batch_starts = []

    for st in starts:
        start_sample = int(round(st * cfg.sr))
        wav = read_audio_segment(record.path, start_sample, cfg.window_samples, cfg.sr)
        wav = standardize_wave(wav)
        batch_x.append(wav)
        batch_starts.append(st)
        if len(batch_x) >= cfg.infer_batch_size:
            flush()
    flush()

    probs = sum_probs / np.maximum(counts.reshape(1, -1), 1.0)
    detections = segments_from_probs(probs, cfg, thresholds)

    base_dt = parse_recording_start_from_filename(record.filename)
    rows: List[dict] = []
    for label, start_s, end_s, conf in detections:
        start_s = max(0.0, min(float(start_s), record.duration_s))
        end_s = max(0.0, min(float(end_s), record.duration_s))
        if end_s <= start_s:
            continue

        if wavelet_thresholds:
            # The submitted system uses wavelet verification only for the D group.
            try:
                score = wavelet_score_for_event(
                    record.path,
                    label,
                    start_s,
                    end_s,
                    sr=cfg.sr,
                    context_s=2.0,
                    n_cycles=6.0,
                )
            except Exception:
                score = 0.0
            if not keep_with_wavelet(label, score, wavelet_thresholds):
                continue

        rows.append(
            {
                "dataset": record.dataset,
                "filename": record.filename,
                "annotation": label,
                "start_datetime": timestamp_to_iso(base_dt + pd.to_timedelta(start_s, unit="s")),
                "end_datetime": timestamp_to_iso(base_dt + pd.to_timedelta(end_s, unit="s")),
            }
        )
    return rows


def run_prediction(
    audio_root: Path,
    checkpoint: Path,
    output_csv: Path,
    thresholds_json: Path,
    wavelet_thresholds_json: Optional[Path],
    device_name: str = "auto",
    limit_files: Optional[int] = None,
) -> None:
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    model, cfg = load_model(checkpoint, device)
    thresholds = load_json(thresholds_json)
    wavelet_thresholds = load_json(wavelet_thresholds_json) if wavelet_thresholds_json else None

    records = build_audio_records(audio_root)
    if limit_files is not None:
        records = records[: int(limit_files)]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    for record in tqdm(records, desc="files"):
        all_rows.extend(infer_one_file(model, record, cfg, device, thresholds, wavelet_thresholds))

    columns = ["dataset", "filename", "annotation", "start_datetime", "end_datetime"]
    pd.DataFrame(all_rows, columns=columns).to_csv(output_csv, index=False)
    print(f"Wrote {len(all_rows)} detections to {output_csv}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="BioDCASE 2026 Task 2 whale-call inference")
    parser.add_argument("--audio-root", required=True, help="Root containing evaluation-set wav files")
    parser.add_argument("--checkpoint", default="weights/best.pt", help="Path to trained checkpoint")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--thresholds", default="configs/fine_thresholds.json", help="Fine-label thresholds JSON")
    parser.add_argument("--wavelet-thresholds", default="configs/wavelet_thresholds.json", help="Wavelet group thresholds JSON; use '' to disable")
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--limit-files", type=int, default=None, help="Debug: process only first N wav files")
    args = parser.parse_args(argv)

    wavelet_path = Path(args.wavelet_thresholds) if args.wavelet_thresholds else None
    run_prediction(
        audio_root=Path(args.audio_root),
        checkpoint=Path(args.checkpoint),
        output_csv=Path(args.output),
        thresholds_json=Path(args.thresholds),
        wavelet_thresholds_json=wavelet_path,
        device_name=args.device,
        limit_files=args.limit_files,
    )


if __name__ == "__main__":
    main()
