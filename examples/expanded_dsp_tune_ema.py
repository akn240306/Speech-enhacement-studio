#!/usr/bin/env python3
"""Run joint EMA DSP grid search, ablation, diagnostics, plots, and frozen config v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from speech_enhancement.expanded.dsp_tuning_ema import run_joint_ema_tuning


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-manifest", type=Path, default=Path("data/ms_snsd_expanded_v1/manifests/validation_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/expanded_training_v1/dsp_tuning_ema_v2"))
    parser.add_argument("--legacy-tuning-dir", type=Path, default=Path("artifacts/expanded_training_v1/dsp_tuning"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/ms_snsd_expanded_v1"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts/expanded_training_v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=45)
    args = parser.parse_args()

    run_joint_ema_tuning(
        args.val_manifest,
        args.output_dir,
        args.legacy_tuning_dir,
        args.dataset_root,
        args.artifacts_root,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
