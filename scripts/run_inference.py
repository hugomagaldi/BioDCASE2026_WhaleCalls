#!/usr/bin/env python3
"""
Inference entry point for BioDCASE 2026 Task 2.

This wrapper adapts the repository inference code to the Zenodo evaluation-set
folder structure:

    2026_BioDCASE_evaluation_set/
        evaluation/
            audio/
                ddu2019/*.wav
                ddu2021/*.wav
                kerguelen2019/*.wav
                kerguelen2020/*.wav

You may pass any of these as --audio-root:
    /path/to/2026_BioDCASE_evaluation_set
    /path/to/2026_BioDCASE_evaluation_set/evaluation
    /path/to/2026_BioDCASE_evaluation_set/evaluation/audio
    /path/to/a/parent/folder/containing/2026_BioDCASE_evaluation_set

The script rewrites --audio-root to the actual audio directory when possible,
prints a dataset/file-count summary, then calls biodcase_task2_whales.predict.main.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable, Optional


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXPECTED_EVAL_DATASETS = {
    "ddu2019",
    "ddu2021",
    "kerguelen2019",
    "kerguelen2020",
}


def _get_arg_value(argv: list[str], name: str) -> Optional[str]:
    """Return CLI value for --name value or --name=value."""
    prefix = name + "="
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return None


def _set_arg_value(argv: list[str], name: str, value: str) -> list[str]:
    """Set CLI value for --name while preserving other arguments."""
    out = list(argv)
    prefix = name + "="
    for i, arg in enumerate(out):
        if arg == name and i + 1 < len(out):
            out[i + 1] = value
            return out
        if arg.startswith(prefix):
            out[i] = prefix + value
            return out
    out.extend([name, value])
    return out


def _count_wavs_by_parent(audio_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for wav in audio_root.rglob("*.wav"):
        counts[wav.parent.name] = counts.get(wav.parent.name, 0) + 1
    return dict(sorted(counts.items()))


def _looks_like_eval_audio_root(path: Path) -> bool:
    """True when path contains the expected dataset subfolders and wav files."""
    if not path.exists() or not path.is_dir():
        return False
    counts = _count_wavs_by_parent(path)
    return any(ds in counts and counts[ds] > 0 for ds in EXPECTED_EVAL_DATASETS)


def _candidate_audio_roots(path: Path) -> list[Path]:
    """
    Candidate directories to try, from most specific to broadest.

    Handles:
      root = .../2026_BioDCASE_evaluation_set
      root = .../2026_BioDCASE_evaluation_set/evaluation
      root = .../2026_BioDCASE_evaluation_set/evaluation/audio
      root = parent containing 2026_BioDCASE_evaluation_set
    """
    return [
        path,
        path / "audio",
        path / "evaluation" / "audio",
        path / "2026_BioDCASE_evaluation_set" / "evaluation" / "audio",
    ]


def resolve_audio_root(user_audio_root: str) -> Path:
    raw = Path(user_audio_root).expanduser()

    if raw.suffix.lower() == ".zip":
        raise SystemExit(
            f"--audio-root points to a ZIP file: {raw}\n"
            "Please unzip it first, then pass the extracted directory, for example:\n"
            "  --audio-root /path/to/2026_BioDCASE_evaluation_set"
        )

    # Try exact and common Zenodo layout candidates.
    for cand in _candidate_audio_roots(raw):
        cand = cand.resolve()
        if _looks_like_eval_audio_root(cand):
            return cand

    # Fallback: if the supplied directory contains wavs recursively, use it.
    if raw.exists() and raw.is_dir() and any(raw.rglob("*.wav")):
        return raw.resolve()

    raise SystemExit(
        "Could not find evaluation WAV files from --audio-root.\n"
        f"Provided path: {raw}\n\n"
        "Expected one of these layouts:\n"
        "  2026_BioDCASE_evaluation_set/evaluation/audio/ddu2019/*.wav\n"
        "  2026_BioDCASE_evaluation_set/evaluation/audio/ddu2021/*.wav\n"
        "  2026_BioDCASE_evaluation_set/evaluation/audio/kerguelen2019/*.wav\n"
        "  2026_BioDCASE_evaluation_set/evaluation/audio/kerguelen2020/*.wav\n"
    )


def print_audio_summary(audio_root: Path) -> None:
    counts = _count_wavs_by_parent(audio_root)
    expected_present = {k: counts.get(k, 0) for k in sorted(EXPECTED_EVAL_DATASETS)}
    total = sum(counts.values())

    print("=" * 80)
    print("BioDCASE 2026 Task 2 evaluation audio root resolved to:")
    print(f"  {audio_root}")
    print("\nExpected evaluation datasets:")
    for ds, n in expected_present.items():
        print(f"  {ds:14s} {n:5d} wav files")

    extras = {k: v for k, v in counts.items() if k not in EXPECTED_EVAL_DATASETS}
    if extras:
        print("\nExtra wav-containing folders also found:")
        for ds, n in extras.items():
            print(f"  {ds:14s} {n:5d} wav files")

    print(f"\nTotal wav files found recursively: {total}")
    print("=" * 80)

    missing = [ds for ds, n in expected_present.items() if n == 0]
    if missing:
        print(
            "WARNING: some expected evaluation dataset folders were not found or contain no wavs: "
            + ", ".join(missing),
            file=sys.stderr,
        )


def main() -> None:
    audio_root_value = _get_arg_value(sys.argv, "--audio-root")
    if audio_root_value is not None:
        resolved_audio_root = resolve_audio_root(audio_root_value)
        print_audio_summary(resolved_audio_root)
        sys.argv = _set_arg_value(sys.argv, "--audio-root", str(resolved_audio_root))

    from biodcase_task2_whales.predict import main as predict_main

    predict_main()


if __name__ == "__main__":
    main()
