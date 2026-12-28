#!/usr/bin/env python3
"""Train Magnitude or Complex Masking on the expanded MS-SNSD v1 manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from speech_enhancement.expanded.reporting import generate_learning_curves
from speech_enhancement.expanded.training import ExpandedTrainConfig, train_expanded_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["magnitude", "complex"], required=True)
    parser.add_argument("--train-manifest", type=Path, default=Path("data/ms_snsd_expanded_v1/manifests/train_manifest.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/ms_snsd_expanded_v1/manifests/validation_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--chunk-recordings", type=int, default=256)
    parser.add_argument("--audio-cache-mb", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = ExpandedTrainConfig(
        model_kind=args.model,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        num_threads=args.num_threads,
        chunk_recordings=args.chunk_recordings,
        audio_cache_mb=args.audio_cache_mb,
    )
    res = train_expanded_model(cfg)
    generate_learning_curves(args.output_dir, args.model.title())
    print("\nCompleted:", res["model_kind"], "best_epoch=", res["best_epoch"],
          "best_val_dSNR=", f"{res['best_validation']['validation_mean_snr_improvement']:.3f} dB")


if __name__ == "__main__":
    main()
