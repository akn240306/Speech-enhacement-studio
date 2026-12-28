#!/usr/bin/env python3
"""Run Spectral Subtraction (60) and Wiener (15) grid search on validation manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from speech_enhancement.expanded.dsp_tuning import run_dsp_grid_search
from speech_enhancement.expanded.reporting import generate_dsp_tuning_plots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-manifest", type=Path, default=Path("data/ms_snsd_expanded_v1/manifests/validation_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/expanded_training_v1/dsp_tuning"))
    args = parser.parse_args()

    res = run_dsp_grid_search(args.val_manifest, args.output_dir)
    generate_dsp_tuning_plots(args.output_dir)
    print("\nBest SS:", res["best_spectral_subtraction"]["mean_snr_improvement_db"], "dB")
    print("Best Wiener:", res["best_wiener"]["mean_snr_improvement_db"], "dB")


if __name__ == "__main__":
    main()
