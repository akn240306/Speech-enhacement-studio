"""Kiểm tra code snapshots trong tutorial ở workspace tạm, không sửa source thật.

Chạy từ repository với Conda env đã có: python -B examples/m8_verify_tutorial.py
Không cài package, không training, không benchmark speech test set.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "docs/evaluation_tutorial.md"
FILE_BLOCK = re.compile(r"<!-- tutorial-file: ([^\n]+) -->\n```python\n(.*?)\n```", re.DOTALL)


def package_versions() -> dict[str, str]:
    return dict(sorted((d.metadata["Name"], d.version) for d in distributions()))


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional existing M6 checkpoint; synthetic integration only")
    parser.add_argument("--baseline", type=Path,
                        help="Optional earlier file/package snapshot to assert unchanged")
    args = parser.parse_args()
    original = {str(path.relative_to(ROOT)): file_hash(path)
                for folder in ("src", "tests", "configs", "manifests", "examples")
                for path in (ROOT / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    versions_before = package_versions()
    text = TUTORIAL.read_text(encoding="utf-8")
    blocks = FILE_BLOCK.findall(text)
    if not blocks or len({name for name, _ in blocks}) != len(blocks):
        raise ValueError("Missing or duplicated tutorial-file blocks")
    with tempfile.TemporaryDirectory(prefix="speech-m8-tutorial-") as temporary:
        workspace = Path(temporary)
        shutil.copytree(ROOT / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "examples", workspace / "examples", ignore=shutil.ignore_patterns("__pycache__"))
        # Composition CLI hash pyproject cùng source để truy vết; snapshot cần file này.
        shutil.copyfile(ROOT / "pyproject.toml", workspace / "pyproject.toml")
        for name, code in blocks:
            target = workspace / name
            if not target.resolve().is_relative_to(workspace.resolve()):
                raise ValueError("Unsafe tutorial path")
            compile(code, name, "exec")  # Kiểm tra syntax, không ghi bytecode.
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code + "\n", encoding="utf-8")
        environment = os.environ.copy()
        environment.update(PYTHONPATH=str(workspace / "src"), PYTHONDONTWRITEBYTECODE="1",
                           PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", MPLBACKEND="Agg",
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if args.checkpoint:
            environment["M8_TUTORIAL_CHECKPOINT"] = str(args.checkpoint.resolve())
        else:
            environment.pop("M8_TUTORIAL_CHECKPOINT", None)
        # Xác nhận Python thật sự import bản source copy, không lẫn editable repo gốc.
        probe = subprocess.run(
            [sys.executable, "-B", "-c",
             "import speech_enhancement; print(speech_enhancement.__file__)"],
            cwd=workspace, env=environment, capture_output=True, text=True, check=True,
        )
        if not Path(probe.stdout.strip()).is_relative_to(workspace):
            raise RuntimeError("Temporary package import isolation failed")
        command = [sys.executable, "-B", "-m", "pytest", "-c", os.devnull, "-q", "-W", "error", "tests"]
        completed = subprocess.run(command, cwd=workspace, env=environment,
                                   text=True, capture_output=True)
        print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, file=sys.stderr, end="")
        result = {"temporary_import_verified": True, "command": command,
                  "exit_code": completed.returncode, "stdout": completed.stdout,
                  "stderr": completed.stderr, "n_extracted_files": len(blocks),
                  "tutorial_sha256": file_hash(TUTORIAL),
                  "optional_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
                  "execution_kind": "tutorial_code_snapshot_checks_not_full_production_suite",
                  "speech_test_benchmark_performed": False, "training_performed": False}

    changed = [name for name, digest in original.items() if file_hash(ROOT / name) != digest]
    if changed or versions_before != package_versions():
        raise RuntimeError(f"Production source/data metadata or environment changed: {changed}")
    result["production_snapshot_files_unchanged"] = len(original)
    result["package_versions_unchanged"] = len(versions_before)
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        differing = [name for name, digest in baseline["files"].items() if file_hash(ROOT / name) != digest]
        if differing or baseline["packages"] != package_versions():
            raise RuntimeError(f"M8 pre-work baseline changed: {differing}")
        result["pre_work_baseline_files_unchanged"] = len(baseline["files"])
    parent = ROOT / "artifacts/m8"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="tutorial-check-", dir=parent))
    with (output / "verification.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"Verification record: {output / 'verification.json'}")
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
