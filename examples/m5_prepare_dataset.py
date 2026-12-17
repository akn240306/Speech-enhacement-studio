"""M5: chuẩn bị paired data từ MS-SNSD ZIP local; không download/training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from speech_enhancement.data.pipeline import DatasetConfig, prepare_dataset, verify_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("MS-SNSD-master.zip"))
    parser.add_argument("--config", type=Path, default=Path("configs/m5_smoke.json"))
    parser.add_argument("--output-dir", type=Path, help="New directory; never overwrite.")
    parser.add_argument("--verify-only", type=Path, help="Read-only verification of an existing dataset.")
    args = parser.parse_args()
    try:
        if args.verify_only is not None:
            if args.output_dir is not None:
                parser.error("--verify-only cannot be combined with --output-dir.")
            print(json.dumps(verify_dataset(args.verify_only), indent=2))
            return
        config = DatasetConfig.from_json(args.config)
        if args.output_dir is None:
            parent = Path("data/m5")
            parent.mkdir(parents=True, exist_ok=True)
            # mkdtemp tạo parent run; dataset con vẫn phải chưa tồn tại.
            output = Path(tempfile.mkdtemp(prefix=f"{args.config.stem}-", dir=parent)) / "dataset"
        else:
            output = args.output_dir
        print(f"Preparing local dataset: {output.resolve()}", flush=True)
        report = prepare_dataset(args.archive, output, config)
        print(json.dumps({"output": str(output.resolve()), "status": report["status"],
                          "selected_clean_seconds": report["selected_clean_seconds"],
                          "selected_source_bytes": report["selected_source_bytes"],
                          "mixture_counts": report["mixture_counts"],
                          "verification": report["verification"]}, indent=2))
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
