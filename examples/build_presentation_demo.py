#!/usr/bin/env python3
"""Build the Presentation Demo Dataset from the frozen expanded Test Dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_enhancement.expanded.demo_dataset import build_presentation_demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("data/ms_snsd_expanded_v1"))
    parser.add_argument("--frozen-config", type=Path, default=Path("artifacts/expanded_training_v1/frozen_benchmark_config_ema_v2.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/presentation_demo"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    res = build_presentation_demo(args.dataset_root, args.frozen_config, args.output_dir, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
