#!/usr/bin/env python3
"""Execute the frozen Final Benchmark (5,400 quality + 540 single-thread timing)."""

from __future__ import annotations

import argparse
from pathlib import Path

from speech_enhancement.expanded.final_benchmark import run_final_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-config", type=Path, default=Path("artifacts/expanded_training_v1/frozen_benchmark_config_ema_v2.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/expanded_final_benchmark_v1"))
    parser.add_argument("--quality-workers", type=int, default=6)
    parser.add_argument("--timing-seed", type=int, default=0)
    args = parser.parse_args()

    run_final_benchmark(
        args.frozen_config,
        args.output_dir,
        quality_workers=args.quality_workers,
        timing_seed=args.timing_seed,
    )


if __name__ == "__main__":
    main()
