"""M6 CPU training từ một dataset M5; không đọc features/scores test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from speech_enhancement.ml.config import TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/m6_pilot.json"))
    parser.add_argument("--output-dir", type=Path, help="New directory; no overwrite.")
    args = parser.parse_args()
    try:
        config = TrainingConfig.from_json(args.config)
        from speech_enhancement.ml.training import train
        if args.output_dir is None:
            parent = Path("artifacts/m6")
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix=f"{args.config.stem}-", dir=parent)) / "run"
        else:
            output = args.output_dir
        print(f"Training output: {output.resolve()}", flush=True)
        report = train(args.dataset_root, output, config, log=lambda line: print(line, flush=True))
        print(json.dumps({"output": str(output.resolve()), "best_epoch": report["best_epoch"],
                          "best_validation_mask_mse": report["best_validation_mask_mse"],
                          "selected_checkpoint": report["selected_checkpoint"],
                          "stop_reason": report["stop_reason"]}, indent=2))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
