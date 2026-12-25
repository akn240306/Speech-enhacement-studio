"""Train the CPU complex mask on an existing, verified M5 paired dataset."""

import argparse
import json
from pathlib import Path

from speech_enhancement.ml.config import TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; no overwrite.")
    parser.add_argument("--config", type=Path, help="Optional JSON training settings. Defaults to the CPU baseline.")
    args = parser.parse_args()
    try:
        from speech_enhancement.ml_complex.training import train

        config = TrainingConfig.from_json(args.config) if args.config else TrainingConfig()
        report = train(args.dataset_root, args.output_dir, config, log=lambda line: print(line, flush=True))
        print(json.dumps({
            "selected_checkpoint": str((args.output_dir / report["selected_checkpoint"]).resolve()),
            "best_epoch": report["best_epoch"],
            "best_validation_complex_spectrum_mse": report["best_validation_complex_spectrum_mse"],
            "stop_reason": report["stop_reason"],
        }, indent=2))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
