"""Benchmark waveform: default validation; final test cần config đã freeze + --final-test.

Chạy từ root bằng Conda speech-enhancement. Không train hoặc sửa source WAV.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

# Process CLI riêng: đặt trước mọi NumPy/Torch import. Không sửa môi trường hệ thống.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import soundfile as sf

from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark, waveform_sha256
from speech_enhancement.evaluation.reporting import write_json_new, write_reports
from speech_enhancement.methods.spectral_subtraction import SpectralSubtractionConfig, SpectralSubtractionDenoiser
from speech_enhancement.methods.wiener import WienerConfig, WienerDenoiser
from speech_enhancement.transforms.stft import STFTConfig
from speech_enhancement.noise.estimation import NoiseEstimationConfig


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes dataset root.")
    return path


def load_cases(root, split, limit):
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer.")
    mixtures = [r for r in read_jsonl(root / "mixtures.jsonl") if r["split"] == split]
    mixtures.sort(key=lambda row: row["case_id"])
    if len({r["case_id"] for r in mixtures}) != len(mixtures):
        raise ValueError("Duplicate case IDs in manifest.")
    if limit:
        mixtures = mixtures[:limit]
    if not mixtures:
        raise ValueError("No cases selected.")
    source_rows = read_jsonl(root / "sources.jsonl")
    sources = {r["source_id"]: r for r in source_rows}
    if len(sources) != len(source_rows):
        raise ValueError("Duplicate source IDs in manifest.")
    cases = []
    for row in mixtures:
        pair = {}
        for role in ("noisy", "clean"):
            path = inside(root, row[f"{role}_path"])
            if file_hash(path) != row[f"{role}_sha256"]:
                raise ValueError(f"Hash mismatch: {path}")
            info = sf.info(path)
            if (info.channels, info.samplerate, info.frames) != (1, 16000, row["n_samples"]):
                raise ValueError("Expected native mono 16 kHz WAV with manifest length.")
            if row["sample_rate"] != 16000:
                raise ValueError("Manifest sample rate mismatch.")
            pair[role] = load_wav(path, target_sample_rate=None)
        noise_source, clean_source = sources[row["noise_source_id"]], sources[row["clean_source_id"]]
        if noise_source["split"] != split or clean_source["split"] != split:
            raise ValueError("Source split mismatch.")
        metadata = dict(row)
        metadata["noise_type"], metadata["clean_group"] = noise_source["group_id"], clean_source["group_id"]
        # noise_path còn trong metadata để truy vết, tuyệt đối không load làm profile.
        cases.append(BenchmarkCase(row["case_id"], pair["noisy"], pair["clean"],
                                   noise_reference=None, metadata=metadata))
    return cases


class NoisyBaseline:
    """Copy input để làm baseline chất lượng; copy time không phải denoise speed."""
    def enhance(self, audio, *, noise_reference=None):
        return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "noisy")


def build_methods(checkpoint, options=None, *, complex_checkpoint=None):
    options = options or {}
    if set(options) - {"stft", "noise_estimation", "spectral_subtraction", "wiener"}:
        raise ValueError("Unknown method configuration keys.")
    stft = STFTConfig(**options.get("stft", {}))
    noise = NoiseEstimationConfig(**options.get("noise_estimation", {}))
    subtraction = SpectralSubtractionConfig(stft=stft, noise=noise,
                                            **options.get("spectral_subtraction", {}))
    wiener = WienerConfig(stft=stft, noise=noise, **options.get("wiener", {}))
    methods = {"noisy": NoisyBaseline(),
               "spectral_subtraction": SpectralSubtractionDenoiser(subtraction),
               "wiener": WienerDenoiser(wiener)}
    configs = {"noisy": {"is_passthrough_baseline": True, "timing_kind": "copy_only"},
               "spectral_subtraction": subtraction.to_dict(), "wiener": wiener.to_dict()}
    def add_neural(checkpoint_path, denoiser_type):
        import torch

        torch.set_num_threads(1)
        metadata_path = checkpoint_path / "metadata.json"
        metadata_hash = file_hash(metadata_path)
        method = denoiser_type(checkpoint_path, frame_batch_size=512)
        if method.features.stft.sample_rate != 16000 or method.features.stft != stft:
            raise ValueError("Benchmark requires the same 16 kHz STFT configuration.")
        if file_hash(metadata_path) != metadata_hash:
            raise RuntimeError("Checkpoint metadata changed while loading.")
        configs[method.method_id] = {
            "checkpoint_metadata": method.metadata,
            "metadata_sha256": metadata_hash,
            "weights_sha256": method.metadata["weights_sha256"],
            "frame_batch_size": 512, "device": "cpu", "torch_num_threads": torch.get_num_threads(),
        }
        methods[method.method_id] = method

    if checkpoint is not None:
        from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser

        add_neural(checkpoint, NeuralSpectralMaskDenoiser)
    if complex_checkpoint is not None:
        from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser

        add_neural(complex_checkpoint, ComplexNeuralSpectralMaskDenoiser)
    return methods, configs


def cpu_description():
    path = Path("/proc/cpuinfo")
    if path.exists():
        return next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                     if line.startswith("model name")), platform.processor())
    return platform.processor()


def verify_test_distribution(cases, expected_counts):
    actual = Counter(case.metadata["requested_snr_db"] for case in cases)
    if expected_counts is None:
        if actual != {0.: 15, 5.: 15, 10.: 15}:
            raise ValueError("Final pilot must contain all 45 cases with 15 per SNR.")
        return
    if (not isinstance(expected_counts, dict) or not expected_counts
            or any(type(count) is not int or count <= 0 for count in expected_counts.values())):
        raise ValueError("Expected test SNR counts must be a nonempty object of positive integers.")
    expected = {float(level): count for level, count in expected_counts.items()}
    if len(expected) != len(expected_counts) or actual != expected:
        raise ValueError("Test case distribution differs from frozen config.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--complex-checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--limit", type=int, help="0 means all selected split")
    parser.add_argument("--warmup-runs", type=int)
    parser.add_argument("--measured-runs", type=int)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if config and config.get("schema") != "waveform-evaluation-v1":
        parser.error("Unknown evaluation config schema")
    if config.get("device", "cpu") != "cpu" or config.get("native_thread_request", 1) != 1:
        parser.error("This CPU protocol uses native thread request 1")
    for key, default in (("split", "validation"), ("limit", 3), ("warmup_runs", 0), ("measured_runs", 1)):
        if getattr(args, key) is None:
            setattr(args, key, config.get(key, default))
    for key in ("dataset_root", "checkpoint", "complex_checkpoint"):
        if getattr(args, key) is None and config.get(key):
            setattr(args, key, Path(config[key]))
    if args.dataset_root is None:
        parser.error("--dataset-root or config dataset_root is required")
    if type(args.limit) is not int or args.limit < 0 or type(args.warmup_runs) is not int or args.warmup_runs < 0 or type(args.measured_runs) is not int or args.measured_runs < 1:
        parser.error("Invalid limit/warm-up/repeat counts")
    if args.split == "test" and not (args.final_test and args.limit == 0 and args.checkpoint
                                     and args.warmup_runs == 1 and args.measured_runs == 5
                                     and args.config):
        parser.error("Test requires frozen full protocol: --config PATH --final-test, all cases, checkpoint, warmup 1/repeats 5")
    if args.final_test and args.split != "test":
        parser.error("--final-test is only for --split test")
    if args.final_test and not all(config.get(key) for key in
                                  ("expected_manifest_hashes", "expected_checkpoint_hashes",
                                   "method_parameters", "method_order")):
        parser.error("Final test config must freeze manifests/checkpoint/methods")

    expected_complex = config.get("expected_complex_checkpoint_hashes")
    if args.final_test and args.complex_checkpoint is not None and not expected_complex:
        parser.error("Final test with complex masking must freeze the complex checkpoint hashes.")
    if expected_complex is not None:
        if (args.complex_checkpoint is None or not isinstance(expected_complex, dict)
                or set(expected_complex) != {"weights.pt", "metadata.json"}):
            parser.error("Expected a complex checkpoint and frozen hashes for weights.pt and metadata.json.")
        if expected_complex != {name: file_hash(args.complex_checkpoint / name) for name in expected_complex}:
            raise ValueError("Complex checkpoint differs from frozen config.")

    root = args.dataset_root.resolve()
    manifest_hashes = {name: file_hash(root / name) for name in
                       ("mixtures.jsonl", "sources.jsonl", "run.json", "split_audit.json")}
    expected = config.get("expected_manifest_hashes")
    if expected and expected != manifest_hashes:
        raise ValueError("Dataset manifests differ from frozen config.")
    cases = load_cases(root, args.split, args.limit)
    if args.split == "test":
        verify_test_distribution(cases, config.get("expected_test_snr_counts"))
    setup_start = perf_counter()
    methods, configs = build_methods(args.checkpoint, config.get("method_parameters"),
                                     complex_checkpoint=args.complex_checkpoint)
    if expected_complex is not None:
        complex_config = configs["neural_complex_masking"]
        if expected_complex != {"weights.pt": complex_config["weights_sha256"],
                                "metadata.json": complex_config["metadata_sha256"]}:
            raise ValueError("Loaded complex checkpoint differs from frozen config.")
    setup_seconds = perf_counter() - setup_start
    expected_checkpoint = config.get("expected_checkpoint_hashes")
    if expected_checkpoint:
        actual = {name: file_hash(args.checkpoint / name) for name in expected_checkpoint}
        if expected_checkpoint != actual:
            raise ValueError("Checkpoint differs from frozen config.")
    if config.get("method_order") and list(methods) != config["method_order"]:
        raise ValueError("Method order differs from frozen config.")
    output_parent = Path("results/evaluation")
    output_parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{args.split}-", dir=output_parent))
    selected = {}
    for case in cases:
        key = (case.metadata["noise_type"], case.metadata["requested_snr_db"])
        selected.setdefault(key, case.case_id)
    selected_ids = set(selected.values())
    captured = {}

    def capture(case, method_id, run_index, result):
        # Giữ run 0 của TẤT CẢ cases để audit, chỉ chọn previews bằng metadata.
        # Copy/I/O không nằm trong timer. Ghi WAV sau khi toàn bộ đo hoàn tất.
        if run_index == 0:
            captured[(case.case_id, method_id)] = AudioBuffer(
                result.audio.samples.copy(), result.audio.sample_rate
            )

    code_root = Path(__file__).resolve().parents[1]
    source_paths = [*code_root.glob("src/**/*.py"), *code_root.glob("examples/*.py"),
                    *code_root.glob("tests/*.py"), code_root / "pyproject.toml"]
    source_hashes = {str(path.relative_to(code_root)): file_hash(path) for path in source_paths}
    run_metadata = {
        "schema": "waveform-evaluation-run-v1", "status": "started", "argv": sys.argv[1:],
        "system_utc_started": datetime.now(timezone.utc).isoformat(),
        "protocol_prepared_client_date": config.get("prepared_client_date"),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "machine": platform.machine(), "processor": cpu_description(), "logical_cpu_count": os.cpu_count(),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
        "native_thread_requests": {key: os.environ[key] for key in
                                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "thread_note": "Environment requests do not prove every native pool used exactly one thread.",
        "dataset_root": str(root), "split": args.split, "manifest_hashes": manifest_hashes,
        "case_ids": [c.case_id for c in cases], "case_metadata": {c.case_id: dict(c.metadata) for c in cases},
        "method_order": list(methods), "method_configs": configs, "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs, "device": "cpu", "noise_reference": None,
        "setup_seconds_excluded": setup_seconds,
        "preview_case_ids": sorted(selected_ids), "preview_run_index": 0,
        "metric_policy": "full_recording_waveform_snr_no_alignment_no_normalization_v1",
        "timing_boundary": "enhance_only; exclude I/O/setup/copies/metrics/plots",
        "source_sha256": source_hashes, "git_revision": None,
        "revision_note": "Source hashes identify this uncommitted checkout; no commit is fabricated.",
        "frozen_config": config, "frozen_config_sha256": file_hash(args.config) if args.config else None,
    }
    write_json_new(output / "started.json", run_metadata)
    rows = run_benchmark(cases, methods, method_configs=configs,
                         warmup_runs=args.warmup_runs, measured_runs=args.measured_runs,
                         on_result=capture)
    if len(rows) != len(cases) * len(methods) * args.measured_runs:
        raise RuntimeError("Incomplete benchmark row count.")
    summary = write_reports(output, rows, list(methods), args.measured_runs)
    waveforms = output / "waveforms"
    waveforms.mkdir()
    output_index = []
    for number, case in enumerate(cases):
        for method in methods:
            audio = captured.get((case.case_id, method))
            if audio is None:
                continue
            path = waveforms / f"case-{number:03d}-{method}.wav"
            save_wav(path, audio)
            row = next(r for r in rows if (r.case_id, r.method_id, r.run_index) == (case.case_id, method, 0))
            if waveform_sha256(audio) != row.output_waveform_sha256:
                raise RuntimeError("Captured output differs from measured row.")
            output_index.append({"case_id": case.case_id, "method_id": method, "run_index": 0,
                                 "path": str(path.relative_to(output)), "file_sha256": file_hash(path),
                                 "waveform_sha256": row.output_waveform_sha256})
    write_json_new(output / "outputs.json", output_index)
    from speech_enhancement.evaluation.preview import export_previews
    from speech_enhancement.evaluation.charts import export_charts
    export_previews(output, cases, captured, sorted(selected_ids), list(methods))
    export_charts(output, rows, list(methods), summary)
    # Đối chiếu lại nguồn sau run; không tuyên bố thành công nếu source/input đã đổi.
    for case in cases:
        for role in ("clean", "noisy"):
            if file_hash(inside(root, case.metadata[f"{role}_path"])) != case.metadata[f"{role}_sha256"]:
                raise RuntimeError("Input WAV changed during benchmark.")
    if any(file_hash(code_root / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("Source code changed during benchmark.")
    if any(file_hash(root / name) != digest for name, digest in manifest_hashes.items()):
        raise RuntimeError("Manifest changed during benchmark.")
    for method_id, checkpoint in (("neural_spectral_masking", args.checkpoint),
                                  ("neural_complex_masking", args.complex_checkpoint)):
        if checkpoint is not None:
            neural_config = configs[method_id]
            if (file_hash(checkpoint / "weights.pt") != neural_config["weights_sha256"]
                    or file_hash(checkpoint / "metadata.json") != neural_config["metadata_sha256"]):
                raise RuntimeError("Checkpoint changed during benchmark.")
    run_metadata["status"] = "completed_with_failures" if any(r.status != "ok" for r in rows) else "completed"
    run_metadata["execution_counts"] = dict(Counter(r.status for r in rows))
    run_metadata["n_common_complete_cases"] = len(summary["common_complete_case_ids"])
    run_metadata["system_utc_completed"] = datetime.now(timezone.utc).isoformat()
    write_json_new(output / "run.json", run_metadata)
    print(output.resolve())
    print(run_metadata["execution_counts"])


if __name__ == "__main__":
    main()
