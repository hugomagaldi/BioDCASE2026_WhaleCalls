# BioDCASE 2026 Task 2. SwinWaveD: Multi-resolution Swin Detection with Fine-label Calibration and Wavelet-ridge D-call Verification

This repository contains the inference code for a BioDCASE 2026 Task 2 submission.
The system combines:

1. a multi-resolution learnable Gabor/PCEN frontend with three parallel Swin Transformer encoders, adapted from the 2025 winning architecture family;
2. fine-label threshold calibration and temporal post-processing;
3. a post-hoc Morlet wavelet-ridge verifier applied to D-call candidates (`bmd`, `bpd`) to reduce false positives.

## 

## Repository layout

```text
.
├── configs/
│   ├── fine_thresholds.json          # final 7-label decision thresholds
│   └── wavelet_thresholds.json       # D-call wavelet verifier threshold
├── scripts/
│   ├── run\_inference.py              # main inference command
├── src/biodcase_task2_whales/
│   ├── model.py                      # OriginalWhaleSwin architecture
│   ├── predict.py                    # sliding-window inference and CSV writer
│   ├── postprocess.py                # smoothing, thresholding, merging, NMS
│   ├── wavelet.py                    # Morlet wavelet-ridge verifier
│   └── io_utils.py                   # audio I/O and timestamp helpers
├── submission/
│   └── SwinWaveD_Magaldi.yaml
└── weights/
    └── best.pt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively:

```bash
pip install -e .
```

## Running inference

For the evaluation audio root:

```bash
python scripts/run\_inference.py \\
  --audio-root /path/to/2026_BioDCASE\_evaluation_set \\
  --checkpoint weights/best.pt \\
  --output outputs/detections.csv
```

By default this uses:

```text
configs/fine_thresholds.json
configs/wavelet_thresholds.json
```

To disable the wavelet verifier:

```bash
python scripts/run_inference.py \\
  --audio-root /path/to/2026_BioDCASE_evaluation_set \\
  --checkpoint weights/best.pt \\
  --output outputs/no_wavelet.csv \\
  --wavelet-thresholds ""
```

## Notes

No external datasets or pretrained models are used by this repository. The wavelet verifier is a deterministic post-processing step and does not add trainable parameters.

