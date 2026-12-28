#!/usr/bin/env python3
"""Build, verify, and visualize the expanded MS-SNSD v1 dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from speech_enhancement.expanded.dataset import ExpandedDatasetConfig, build_expanded_dataset
from speech_enhancement.expanded.reporting import generate_dataset_plots, verify_expanded_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("MS-SNSD-master"))
    parser.add_argument("--output-root", type=Path, default=Path("data/ms_snsd_expanded_v1"))
    args = parser.parse_args()

    cfg = ExpandedDatasetConfig(source_root=args.source_root, output_root=args.output_root)
    summary = build_expanded_dataset(cfg)
    print("\nSummary:", summary["splits"])

    print("\nRunning full verification audit...")
    ver = verify_expanded_dataset(args.output_root)
    print("Verification:", ver)

    print("\nGenerating dataset plots...")
    generate_dataset_plots(args.output_root)
    print("Done!")


if __name__ == "__main__":
    main()
