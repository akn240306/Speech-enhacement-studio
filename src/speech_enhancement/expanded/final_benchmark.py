"""Final benchmark runner: 5,400-case quality benchmark + 540-case single-thread timing/RTF.

Strict rules:
- Uses ONLY frozen_benchmark_config_ema_v2.json.
- Never modifies dataset, checkpoints, or tuning artifacts.
- Never saves enhanced WAV files to SSD.
- Releases enhanced waveforms immediately after metric calculation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..audio import load_wav
from ..data.archive import file_sha256
from ..data.pipeline import read_jsonl, write_json, write_jsonl
from ..data.splits import stable_key
from ..evaluation.metrics import evaluate_enhancement
from ..evaluation.runner import waveform_sha256
from ..methods.neural import NeuralSpectralMaskDenoiser
from ..methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
from ..methods.spectral_subtraction import SpectralSubtractionConfig, SpectralSubtractionDenoiser
from ..methods.wiener import WienerConfig, WienerDenoiser
from ..noise.estimation import NoiseEstimationConfig
from ..processing.timing import measure_enhancement
from ..transforms.stft import STFTConfig, stft


METHOD_ORDER = (
    "spectral_subtraction",
    "wiener",
    "neural_spectral_masking",
    "neural_complex_masking",
)
METHOD_LABELS = {
    "spectral_subtraction": "Spectral Subtraction",
    "wiener": "Wiener Filtering",
    "neural_spectral_masking": "Magnitude Masking",
    "neural_complex_masking": "Complex Masking",
}
METHOD_COLORS = {
    "spectral_subtraction": "#2b6cb0",
    "wiener": "#38a169",
    "neural_spectral_masking": "#dd6b20",
    "neural_complex_masking": "#805ad5",
}


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_denoisers(cfg: dict[str, Any]) -> dict[str, Any]:
    ss_p = cfg["methods"]["spectral_subtraction"]
    w_p = cfg["methods"]["wiener"]
    mag_p = cfg["methods"]["neural_spectral_masking"]
    cplx_p = cfg["methods"]["neural_complex_masking"]
    return {
        "spectral_subtraction": SpectralSubtractionDenoiser(SpectralSubtractionConfig(
            alpha=float(ss_p["alpha"]),
            beta=float(ss_p["beta"]),
            temporal_smoothing=float(ss_p["temporal_smoothing"]),
            noise=NoiseEstimationConfig(float(ss_p["low_energy_fraction"]), int(ss_p["min_valid_frames"])),
        )),
        "wiener": WienerDenoiser(WienerConfig(
            gain_floor=float(w_p["gain_floor"]),
            temporal_smoothing=float(w_p["temporal_smoothing"]),
            noise=NoiseEstimationConfig(float(w_p["low_energy_fraction"]), int(w_p["min_valid_frames"])),
        )),
        "neural_spectral_masking": NeuralSpectralMaskDenoiser(mag_p["checkpoint_path"]),
        "neural_complex_masking": ComplexNeuralSpectralMaskDenoiser(cplx_p["checkpoint_path"]),
    }


def _verify_frozen_config(cfg_path: Path) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("schema") != "frozen-benchmark-config-v2":
        raise ValueError(f"Expected frozen-benchmark-config-v2, got {cfg.get('schema')}")
    test_manifest = Path(cfg["test_manifest_path"])
    if file_sha256(test_manifest) != cfg["test_manifest_sha256"]:
        raise ValueError("Test manifest SHA-256 mismatch!")
    for key in ("neural_spectral_masking", "neural_complex_masking"):
        ckpt = Path(cfg["methods"][key]["checkpoint_path"]) / "weights.pt"
        if file_sha256(ckpt) != cfg["methods"][key]["weights_sha256"]:
            raise ValueError(f"Checkpoint weights SHA-256 mismatch for {key}")
    return cfg


def _select_timing_subset(entries: list[dict[str, Any]], seed: int = 0, n_clean: int = 10) -> list[dict[str, Any]]:
    clip_ids = sorted(
        {str(e["clean_clip_id"]) for e in entries},
        key=lambda cid: stable_key(seed, "timing-subset-clean", cid),
    )
    chosen_clips = set(clip_ids[:n_clean])
    subset = [e for e in entries if str(e["clean_clip_id"]) in chosen_clips]
    subset.sort(key=lambda e: (str(e["clean_clip_id"]), str(e["noise_category"]), float(e["requested_snr_db"])))
    if len(subset) != n_clean * 9 * 6:
        raise ValueError(f"Expected {n_clean*54} timing subset entries, got {len(subset)}")
    return subset


def _quality_worker(args: tuple[list[dict[str, Any]], str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    chunk, dataset_root_str, cfg = args
    torch.set_num_threads(1)
    dataset_root = Path(dataset_root_str)
    denoisers = _build_denoisers(cfg)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for e in chunk:
        clean_a = load_wav(dataset_root / e["clean_path"], target_sample_rate=None)
        noisy_a = load_wav(dataset_root / e["noisy_path"], target_sample_rate=None)
        clean_src_id = e["clean_source_segments"][0]["source_id"]

        for m_id in METHOD_ORDER:
            try:
                res = denoisers[m_id].enhance(noisy_a, noise_reference=None)
                metrics = evaluate_enhancement(clean_a, noisy_a, res.audio)
                m_in, m_out, m_imp = metrics["input_snr_db"], metrics["output_snr_db"], metrics["snr_improvement_db"]
                status = "ok" if (m_in.status == "finite" and m_out.status == "finite" and m_imp.status == "finite") else "nonfinite"
                rows.append({
                    "case_id": e["case_id"],
                    "method_id": m_id,
                    "clean_clip_id": e["clean_clip_id"],
                    "clean_source_id": clean_src_id,
                    "noise_category": e["noise_category"],
                    "noise_source_id": e["noise_source_id"],
                    "noise_offset": e["noise_start_sample"],
                    "requested_snr_db": float(e["requested_snr_db"]),
                    "measured_input_snr_db": m_in.value if m_in.status == "finite" else "",
                    "output_snr_db": m_out.value if m_out.status == "finite" else "",
                    "snr_improvement_db": m_imp.value if m_imp.status == "finite" else "",
                    "status": status,
                    "error": "",
                    "output_waveform_hash": waveform_sha256(res.audio),
                })
                if status != "ok":
                    failures.append({"case_id": e["case_id"], "method_id": m_id, "reason": f"status in={m_in.status} out={m_out.status} imp={m_imp.status}"})
                del res
            except Exception as err:
                err_msg = f"{type(err).__name__}: {err}"
                failures.append({"case_id": e["case_id"], "method_id": m_id, "reason": err_msg})
                rows.append({
                    "case_id": e["case_id"],
                    "method_id": m_id,
                    "clean_clip_id": e["clean_clip_id"],
                    "clean_source_id": clean_src_id,
                    "noise_category": e["noise_category"],
                    "noise_source_id": e["noise_source_id"],
                    "noise_offset": e["noise_start_sample"],
                    "requested_snr_db": float(e["requested_snr_db"]),
                    "measured_input_snr_db": "",
                    "output_snr_db": "",
                    "snr_improvement_db": "",
                    "status": "error",
                    "error": err_msg,
                    "output_waveform_hash": "",
                })
        del clean_a, noisy_a
    return rows, failures, _peak_rss_mb()


def _run_timing_benchmark(
    subset: list[dict[str, Any]],
    dataset_root: Path,
    cfg: dict[str, Any],
    *,
    warmup_runs: int = 1,
    measured_runs: int = 5,
    log=print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torch.set_num_threads(1)
    denoisers = _build_denoisers(cfg)
    raw_rows: list[dict[str, Any]] = []
    per_method_medians: dict[str, list[float]] = {m: [] for m in METHOD_ORDER}
    audio_dur = 4.0

    t0 = time.monotonic()
    for c_idx, e in enumerate(subset):
        noisy_a = load_wav(dataset_root / e["noisy_path"], target_sample_rate=None)
        # Deterministic counterbalanced execution order
        shift = c_idx % len(METHOD_ORDER)
        order = METHOD_ORDER[shift:] + METHOD_ORDER[:shift]
        for m_id in order:
            d = denoisers[m_id]
            for _ in range(warmup_runs):
                _ = d.enhance(noisy_a, noise_reference=None)
            times: list[float] = []
            for r_i in range(measured_runs):
                _, elapsed = measure_enhancement(d, noisy_a, noise_reference=None)
                times.append(elapsed)
                raw_rows.append({
                    "case_id": e["case_id"],
                    "method_id": m_id,
                    "noise_category": e["noise_category"],
                    "requested_snr_db": float(e["requested_snr_db"]),
                    "run_index": r_i,
                    "elapsed_seconds": elapsed,
                    "rtf": elapsed / audio_dur,
                })
            per_method_medians[m_id].append(float(np.median(times)))
        del noisy_a
        if (c_idx + 1) % 90 == 0 or (c_idx + 1) == len(subset):
            log(f"  [timing] {c_idx + 1}/{len(subset)} cases ({time.monotonic() - t0:.1f}s)")

    summary: dict[str, Any] = {}
    for m_id in METHOD_ORDER:
        arr = np.asarray(per_method_medians[m_id], dtype=np.float64)
        summary[m_id] = {
            "n_cases": len(arr),
            "mean_case_median_ms": float(np.mean(arr) * 1000.0),
            "median_case_median_ms": float(np.median(arr) * 1000.0),
            "p95_case_median_ms": float(np.percentile(arr, 95, method="linear") * 1000.0),
            "p95_method": "numpy.percentile(method='linear')",
            "mean_rtf": float(np.mean(arr / audio_dur)),
            "median_rtf": float(np.median(arr / audio_dur)),
            "p95_rtf": float(np.percentile(arr / audio_dur, 95, method="linear")),
        }
    return raw_rows, summary


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def run_final_benchmark(
    frozen_config_path: Path,
    output_dir: Path,
    *,
    quality_workers: int = 6,
    timing_seed: int = 0,
    log=print,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    plots_dir = output_dir / "plots"
    err_plots_dir = plots_dir / "error_analysis"
    plots_dir.mkdir()
    err_plots_dir.mkdir()

    run_start_utc = datetime.now(timezone.utc).isoformat()
    t_total0 = time.monotonic()

    log("[1/6] Verifying frozen config, manifest hashes, and checkpoints...")
    cfg = _verify_frozen_config(frozen_config_path)
    dataset_root = Path(cfg["dataset_root"])
    test_entries = read_jsonl(Path(cfg["test_manifest_path"]))
    assert len(test_entries) == 5400, f"Expected 5,400 test entries, got {len(test_entries)}"

    write_json(output_dir / "run_config.json", cfg)
    audit = {
        "n_test_entries": len(test_entries),
        "n_clean_clips": len({e["clean_clip_id"] for e in test_entries}),
        "n_noise_categories": len({e["noise_category"] for e in test_entries}),
        "n_noise_sources": len({e["noise_source_id"] for e in test_entries}),
        "category_counts": dict(sorted(Counter(e["noise_category"] for e in test_entries).items())),
        "snr_counts": dict(sorted(Counter(float(e["requested_snr_db"]) for e in test_entries).items())),
        "test_manifest_sha256": cfg["test_manifest_sha256"],
    }
    write_json(output_dir / "dataset_audit.json", audit)

    # Pre-select timing subset BEFORE quality benchmark runs!
    timing_subset = _select_timing_subset(test_entries, seed=timing_seed, n_clean=10)
    write_jsonl(output_dir / "timing_subset_manifest.jsonl", timing_subset)

    # 2. Quality Benchmark (5,400 × 4 = 21,600 evaluations)
    log(f"[2/6] Running Final Quality Benchmark (5,400 × 4 = 21,600 evals, workers={quality_workers})...")
    t_q0 = time.monotonic()
    chunk_size = 180
    chunks = [test_entries[i : i + chunk_size] for i in range(0, len(test_entries), chunk_size)]
    all_rows: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    max_worker_rss = 0.0
    done_cases = 0

    with ProcessPoolExecutor(max_workers=quality_workers) as ex:
        futs = [ex.submit(_quality_worker, (ch, str(dataset_root), cfg)) for ch in chunks]
        for fut in as_completed(futs):
            rows, fails, wrss = fut.result()
            all_rows.extend(rows)
            all_failures.extend(fails)
            max_worker_rss = max(max_worker_rss, wrss)
            done_cases += len(rows) // len(METHOD_ORDER)
            if done_cases % 900 == 0 or done_cases == len(test_entries):
                log(f"  [quality] {done_cases}/{len(test_entries)} cases ({time.monotonic() - t_q0:.1f}s, worker_rss={max_worker_rss:.0f}MB)")

    quality_wall = time.monotonic() - t_q0
    all_rows.sort(key=lambda r: (r["case_id"], METHOD_ORDER.index(r["method_id"])))
    _write_csv(output_dir / "quality_results.csv", list(all_rows[0].keys()), all_rows)
    write_jsonl(output_dir / "failures.jsonl", all_failures)

    # 3. Single-threaded Timing & RTF Benchmark (540 cases, 1 warmup + 5 measured)
    log("[3/6] Running single-thread CPU Timing & RTF Benchmark (540 cases, 1 warmup + 5 measured)...")
    t_t0 = time.monotonic()
    timing_rows, timing_summary = _run_timing_benchmark(timing_subset, dataset_root, cfg, log=log)
    timing_wall = time.monotonic() - t_t0
    _write_csv(output_dir / "timing_results.csv", list(timing_rows[0].keys()), timing_rows)

    # 4. Analysis tables
    log("[4/6] Computing overall, SNR, category, heatmap, stability, error, and val-test tables...")
    by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in METHOD_ORDER}
    for r in all_rows:
        if r["status"] == "ok":
            by_method[r["method_id"]].append(r)

    overall_rows = []
    # Noisy baseline row
    noisy_in = [float(r["measured_input_snr_db"]) for r in by_method[METHOD_ORDER[0]]]
    overall_rows.append({
        "method_id": "noisy_baseline",
        "n_cases": len(noisy_in),
        "mean_input_snr_db": float(np.mean(noisy_in)),
        "mean_output_snr_db": float(np.mean(noisy_in)),
        "mean_snr_improvement_db": 0.0,
        "std_snr_improvement_db": 0.0,
        "median_snr_improvement_db": 0.0,
        "negative_improvement_rate": 0.0,
        "mean_case_median_ms": "",
        "median_case_median_ms": "",
        "p95_case_median_ms": "",
        "mean_rtf": "",
    })
    stability_rows = []
    val_test_rows = []
    error_rows = []
    snr_rows = []
    noise_rows = []
    cell_rows = []

    for m_id in METHOD_ORDER:
        mrows = by_method[m_id]
        ins = np.asarray([float(r["measured_input_snr_db"]) for r in mrows], dtype=np.float64)
        outs = np.asarray([float(r["output_snr_db"]) for r in mrows], dtype=np.float64)
        imps = np.asarray([float(r["snr_improvement_db"]) for r in mrows], dtype=np.float64)
        ts = timing_summary[m_id]

        overall_rows.append({
            "method_id": m_id,
            "n_cases": len(mrows),
            "mean_input_snr_db": float(np.mean(ins)),
            "mean_output_snr_db": float(np.mean(outs)),
            "mean_snr_improvement_db": float(np.mean(imps)),
            "std_snr_improvement_db": float(np.std(imps, ddof=0)),
            "median_snr_improvement_db": float(np.median(imps)),
            "negative_improvement_rate": float(np.mean(imps < 0.0)),
            "mean_case_median_ms": ts["mean_case_median_ms"],
            "median_case_median_ms": ts["median_case_median_ms"],
            "p95_case_median_ms": ts["p95_case_median_ms"],
            "mean_rtf": ts["mean_rtf"],
        })

        q1, q3 = np.percentile(imps, [25, 75])
        stability_rows.append({
            "method_id": m_id,
            "n_cases": len(mrows),
            "mean_db": float(np.mean(imps)),
            "std_db": float(np.std(imps, ddof=0)),
            "median_db": float(np.median(imps)),
            "q1_db": float(q1),
            "q3_db": float(q3),
            "min_db": float(np.min(imps)),
            "max_db": float(np.max(imps)),
            "positive_count": int(np.sum(imps > 0)),
            "positive_rate": float(np.mean(imps > 0)),
            "zero_count": int(np.sum(imps == 0)),
            "zero_rate": float(np.mean(imps == 0)),
            "negative_count": int(np.sum(imps < 0)),
            "negative_rate": float(np.mean(imps < 0)),
        })

        val_dsnr = float(cfg["methods"][m_id]["validation_mean_snr_improvement_db"])
        test_dsnr = float(np.mean(imps))
        val_test_rows.append({
            "method_id": m_id,
            "validation_mean_snr_improvement_db": val_dsnr,
            "test_mean_snr_improvement_db": test_dsnr,
            "diff_test_minus_val_db": test_dsnr - val_dsnr,
        })

        best_r = max(mrows, key=lambda r: float(r["snr_improvement_db"]))
        worst_r = min(mrows, key=lambda r: float(r["snr_improvement_db"]))
        for kind, r in (("best", best_r), ("worst", worst_r)):
            error_rows.append({"method_id": m_id, "extremum": kind, **r})

        for snr in sorted({float(r["requested_snr_db"]) for r in mrows}):
            sub = [r for r in mrows if float(r["requested_snr_db"]) == snr]
            snr_rows.append({
                "method_id": m_id,
                "requested_snr_db": snr,
                "n_cases": len(sub),
                "mean_output_snr_db": float(np.mean([float(r["output_snr_db"]) for r in sub])),
                "mean_snr_improvement_db": float(np.mean([float(r["snr_improvement_db"]) for r in sub])),
            })

        for cat in sorted({r["noise_category"] for r in mrows}):
            sub = [r for r in mrows if r["noise_category"] == cat]
            noise_rows.append({
                "method_id": m_id,
                "noise_category": cat,
                "n_cases": len(sub),
                "mean_output_snr_db": float(np.mean([float(r["output_snr_db"]) for r in sub])),
                "mean_snr_improvement_db": float(np.mean([float(r["snr_improvement_db"]) for r in sub])),
            })
            for snr in sorted({float(r["requested_snr_db"]) for r in mrows}):
                csub = [r for r in sub if float(r["requested_snr_db"]) == snr]
                cell_rows.append({
                    "method_id": m_id,
                    "noise_category": cat,
                    "requested_snr_db": snr,
                    "n_cases": len(csub),
                    "mean_snr_improvement_db": float(np.mean([float(r["snr_improvement_db"]) for r in csub])),
                })

    _write_csv(output_dir / "overall_summary.csv", list(overall_rows[0].keys()), overall_rows)
    _write_csv(output_dir / "summary_by_snr.csv", list(snr_rows[0].keys()), snr_rows)
    _write_csv(output_dir / "summary_by_noise.csv", list(noise_rows[0].keys()), noise_rows)
    _write_csv(output_dir / "summary_by_noise_and_snr.csv", list(cell_rows[0].keys()), cell_rows)
    _write_csv(output_dir / "stability_summary.csv", list(stability_rows[0].keys()), stability_rows)
    _write_csv(output_dir / "error_analysis.csv", list(error_rows[0].keys()), error_rows)
    _write_csv(output_dir / "validation_test_comparison.csv", list(val_test_rows[0].keys()), val_test_rows)

    # 5. Generate all plots (300 DPI)
    log("[5/6] Generating 300 DPI benchmark plots and error analysis visuals...")
    _generate_plots(overall_rows, snr_rows, noise_rows, cell_rows, stability_rows, by_method, timing_summary, plots_dir)
    _generate_error_plots(error_rows, test_entries, dataset_root, cfg, err_plots_dir)

    # 6. Metadata, Summary JSON, and Markdown Report
    log("[6/6] Writing summary.json, run_metadata.json, and benchmark_report.md...")
    run_end_utc = datetime.now(timezone.utc).isoformat()
    total_wall = time.monotonic() - t_total0
    run_meta = {
        "schema": "expanded-final-benchmark-v1",
        "git_commit": _git_commit(),
        "run_start_utc": run_start_utc,
        "run_end_utc": run_end_utc,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_env_for_timing": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "torch_num_threads": 1,
        },
        "quality_workers": quality_workers,
        "timing_seed": timing_seed,
        "n_test_cases": len(test_entries),
        "n_methods": len(METHOD_ORDER),
        "total_quality_evaluations": len(all_rows),
        "total_failures": len(all_failures),
        "timing_cases": len(timing_subset),
        "timing_warmup_runs": 1,
        "timing_measured_runs": 5,
        "quality_wall_seconds": quality_wall,
        "timing_wall_seconds": timing_wall,
        "total_wall_seconds": total_wall,
        "coordinator_peak_rss_mb": _peak_rss_mb(),
        "max_worker_peak_rss_mb": max_worker_rss,
        "enhanced_wavs_saved": 0,
    }
    write_json(output_dir / "run_metadata.json", run_meta)

    summary_json = {
        "overall": overall_rows,
        "timing": timing_summary,
        "validation_test_comparison": val_test_rows,
        "stability": stability_rows,
        "run_metadata": run_meta,
    }
    write_json(output_dir / "summary.json", summary_json)
    _write_report_md(output_dir / "benchmark_report.md", cfg, run_meta, overall_rows, val_test_rows, stability_rows, error_rows)
    log(f"DONE in {total_wall:.1f}s! Failures={len(all_failures)}")
    return summary_json


def _generate_plots(
    overall_rows, snr_rows, noise_rows, cell_rows, stability_rows, by_method, timing_summary, plots_dir: Path
) -> None:
    plt.rcParams.update({"font.size": 10})
    labels = [METHOD_LABELS[m] for m in METHOD_ORDER]
    colors = [METHOD_COLORS[m] for m in METHOD_ORDER]

    # 1. Overall SNR Improvement
    ov_map = {r["method_id"]: r for r in overall_rows}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    vals = [ov_map[m]["mean_snr_improvement_db"] for m in METHOD_ORDER]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:+.3f} dB", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean ΔSNR (dB)")
    ax.set_title("Overall Mean Test SNR Improvement (n=5,400)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "overall_snr_improvement.png", dpi=300)
    plt.close(fig)

    # 2. Overall Output SNR
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lbl_all = ["Noisy Baseline"] + labels
    clr_all = ["#718096"] + colors
    val_all = [ov_map["noisy_baseline"]["mean_output_snr_db"]] + [ov_map[m]["mean_output_snr_db"] for m in METHOD_ORDER]
    bars = ax.bar(lbl_all, val_all, color=clr_all)
    for b, v in zip(bars, val_all):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.3f} dB", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Output SNR (dB)")
    ax.set_title("Overall Mean Test Output SNR (n=5,400)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "overall_output_snr.png", dpi=300)
    plt.close(fig)

    # 3. Output SNR by Input SNR
    snrs = sorted({r["requested_snr_db"] for r in snr_rows})
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(snrs, snrs, linestyle="--", color="#718096", label="Noisy Baseline")
    for m in METHOD_ORDER:
        ys = [next(r["mean_output_snr_db"] for r in snr_rows if r["method_id"] == m and r["requested_snr_db"] == s) for s in snrs]
        ax.plot(snrs, ys, marker="o", color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Mean Output SNR (dB)")
    ax.set_title("Output SNR vs Input SNR (900 cases/SNR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "output_snr_by_input_snr.png", dpi=300)
    plt.close(fig)

    # 4. Improvement by Input SNR
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0, linestyle="--", color="#718096", label="Zero Improvement")
    for m in METHOD_ORDER:
        ys = [next(r["mean_snr_improvement_db"] for r in snr_rows if r["method_id"] == m and r["requested_snr_db"] == s) for s in snrs]
        ax.plot(snrs, ys, marker="o", color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Mean ΔSNR (dB)")
    ax.set_title("SNR Improvement vs Input SNR (900 cases/SNR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "improvement_by_input_snr.png", dpi=300)
    plt.close(fig)

    # 5. Improvement by Noise Category
    cats = sorted({r["noise_category"] for r in noise_rows})
    x = np.arange(len(cats))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, m in enumerate(METHOD_ORDER):
        ys = [next(r["mean_snr_improvement_db"] for r in noise_rows if r["method_id"] == m and r["noise_category"] == c) for c in cats]
        ax.bar(x + (i - 1.5) * w, ys, w, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean ΔSNR (dB)")
    ax.set_title("Mean Test SNR Improvement by Noise Category (600 cases/category)")
    ax.axhline(0, color="#718096", linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "improvement_by_noise.png", dpi=300)
    plt.close(fig)

    # 6. Four Category × SNR Heatmaps with shared color scale
    vmin = min(r["mean_snr_improvement_db"] for r in cell_rows)
    vmax = max(r["mean_snr_improvement_db"] for r in cell_rows)
    fname_map = {
        "spectral_subtraction": "noise_snr_heatmap_ss.png",
        "wiener": "noise_snr_heatmap_wiener.png",
        "neural_spectral_masking": "noise_snr_heatmap_magnitude.png",
        "neural_complex_masking": "noise_snr_heatmap_complex.png",
    }
    for m in METHOD_ORDER:
        mat = np.zeros((len(cats), len(snrs)))
        for i, c in enumerate(cats):
            for j, s in enumerate(snrs):
                mat[i, j] = next(r["mean_snr_improvement_db"] for r in cell_rows if r["method_id"] == m and r["noise_category"] == c and r["requested_snr_db"] == s)
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(snrs)))
        ax.set_xticklabels([f"{int(s)} dB" for s in snrs])
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats, fontsize=8)
        for i in range(len(cats)):
            for j in range(len(snrs)):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7, color="black")
        ax.set_title(f"{METHOD_LABELS[m]}: Mean ΔSNR (dB) — Shared Scale")
        fig.colorbar(im, ax=ax, label="Mean ΔSNR (dB)")
        fig.tight_layout()
        fig.savefig(plots_dir / fname_map[m], dpi=300)
        plt.close(fig)

    # 7. Stability Boxplot
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = [[float(r["snr_improvement_db"]) for r in by_method[m]] for m in METHOD_ORDER]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.axhline(0, linestyle="--", color="#718096")
    ax.set_ylabel("ΔSNR (dB)")
    ax.set_title("Distribution of Per-Case Test SNR Improvement (n=5,400)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "stability_boxplot.png", dpi=300)
    plt.close(fig)

    # 8. Positive / Negative Improvement Rate
    stab_map = {r["method_id"]: r for r in stability_rows}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pos = [stab_map[m]["positive_rate"] * 100 for m in METHOD_ORDER]
    neg = [stab_map[m]["negative_rate"] * 100 for m in METHOD_ORDER]
    ax.bar(labels, pos, color="#38a169", label="Positive ΔSNR (%)")
    ax.bar(labels, neg, bottom=pos, color="#e53e3e", label="Negative ΔSNR (%)")
    ax.set_ylabel("Percentage of Test Cases (%)")
    ax.set_title("Positive vs Negative SNR Improvement Rate (n=5,400)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "positive_negative_rate.png", dpi=300)
    plt.close(fig)

    # 9. Processing Time (ms)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ms_vals = [timing_summary[m]["mean_case_median_ms"] for m in METHOD_ORDER]
    bars = ax.bar(labels, ms_vals, color=colors)
    for b, v in zip(bars, ms_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Case-Median Latency (ms)")
    ax.set_title("Single-Thread CPU Processing Time per 4s Clip (n=540)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "processing_time.png", dpi=300)
    plt.close(fig)

    # 10. RTF
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    rtfs = [timing_summary[m]["mean_rtf"] for m in METHOD_ORDER]
    bars = ax.bar(labels, rtfs, color=colors)
    for b, v in zip(bars, rtfs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Real-Time Factor (RTF)")
    ax.set_title("Offline Single-Thread CPU RTF (lower is faster, n=540)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "rtf.png", dpi=300)
    plt.close(fig)


def _generate_error_plots(
    error_rows: list[dict[str, Any]],
    test_entries: list[dict[str, Any]],
    dataset_root: Path,
    cfg: dict[str, Any],
    err_dir: Path,
) -> None:
    """Regenerate worst cases transiently in RAM with shared axes/scales (no WAV saved)."""
    entry_map = {e["case_id"]: e for e in test_entries}
    denoisers = _build_denoisers(cfg)
    stft_cfg = STFTConfig()

    worst_rows = [r for r in error_rows if r["extremum"] == "worst"]
    seen_cases: set[str] = set()
    for wr in worst_rows:
        cid = wr["case_id"]
        if cid in seen_cases:
            continue
        seen_cases.add(cid)
        e = entry_map[cid]
        clean_a = load_wav(dataset_root / e["clean_path"], target_sample_rate=None)
        noisy_a = load_wav(dataset_root / e["noisy_path"], target_sample_rate=None)
        outs = {m: denoisers[m].enhance(noisy_a, noise_reference=None).audio for m in METHOD_ORDER}

        fig, axes = plt.subplots(2, 6, figsize=(18, 5.5))
        series = [("Clean", clean_a), ("Noisy", noisy_a)] + [(METHOD_LABELS[m], outs[m]) for m in METHOD_ORDER]
        amp = max(float(np.max(np.abs(a.samples))) for _, a in series)
        specs = [np.log10(np.maximum(np.abs(stft(a, stft_cfg).spectrum), 1e-6)) for _, a in series]
        vmax = max(float(np.max(s)) for s in specs)
        vmin = vmax - 5.5
        t_axis = np.arange(clean_a.n_samples) / clean_a.sample_rate

        for idx, ((title, a), sp) in enumerate(zip(series, specs)):
            axes[0, idx].plot(t_axis, a.samples, linewidth=0.35)
            axes[0, idx].set_ylim(-amp * 1.05, amp * 1.05)
            axes[0, idx].set_title(title, fontsize=8)
            axes[1, idx].imshow(sp, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, idx].set_xlabel("Frame")
        fig.suptitle(f"Post-hoc Worst Case ({cid}): {e['noise_category']} @ {e['requested_snr_db']} dB (trigger: {wr['method_id']})")
        fig.tight_layout()
        fig.savefig(err_dir / f"worst_case_{cid}.png", dpi=200)
        plt.close(fig)


def _write_report_md(
    path: Path, cfg, run_meta, overall_rows, val_test_rows, stability_rows, error_rows
) -> None:
    ov = {r["method_id"]: r for r in overall_rows}
    vt = {r["method_id"]: r for r in val_test_rows}
    lines = [
        "# Final Test Benchmark Report — Speech Enhancement Studio",
        "",
        f"- Git commit: `{run_meta['git_commit']}`",
        f"- Frozen config: `artifacts/expanded_training_v1/frozen_benchmark_config_ema_v2.json`",
        f"- Test manifest SHA-256: `{cfg['test_manifest_sha256']}`",
        f"- Test cases: **`{run_meta['n_test_cases']:,}`** (`100` clean × `9` categories × `6` SNR)",
        f"- Quality evaluations: **`{run_meta['total_quality_evaluations']:,}`** (failures: `{run_meta['total_failures']}`)",
        f"- Timing subset: **`{run_meta['timing_cases']}`** cases (`1` warmup + `5` measured, single-thread CPU)",
        f"- Quality wall time: **{run_meta['quality_wall_seconds']:.1f} s** | Timing wall time: **{run_meta['timing_wall_seconds']:.1f} s**",
        f"- Enhanced WAVs saved to SSD: **`{run_meta['enhanced_wavs_saved']}`**",
        "",
        "## Overall Test Performance",
        "| Method | Input SNR | Output SNR | Mean ΔSNR | SD | Median ΔSNR | Neg Rate | Mean Latency (ms) | Mean RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Noisy Baseline | {ov['noisy_baseline']['mean_input_snr_db']:.3f} dB | {ov['noisy_baseline']['mean_output_snr_db']:.3f} dB | 0.000 dB | 0.000 | 0.000 dB | 0.00% | — | — |",
    ]
    for m in METHOD_ORDER:
        r = ov[m]
        lines.append(
            f"| {METHOD_LABELS[m]} | {r['mean_input_snr_db']:.3f} dB | {r['mean_output_snr_db']:.3f} dB | "
            f"{r['mean_snr_improvement_db']:+.3f} dB | {r['std_snr_improvement_db']:.3f} | "
            f"{r['median_snr_improvement_db']:+.3f} dB | {r['negative_improvement_rate']*100:.2f}% | "
            f"{r['mean_case_median_ms']:.2f} | {r['mean_rtf']:.4f} |"
        )
    lines.extend([
        "",
        "## Validation vs Test Comparison",
        "| Method | Validation Mean ΔSNR | Test Mean ΔSNR | Diff (Test - Val) |",
        "|---|---:|---:|---:|",
    ])
    for m in METHOD_ORDER:
        r = vt[m]
        lines.append(
            f"| {METHOD_LABELS[m]} | {r['validation_mean_snr_improvement_db']:+.3f} dB | "
            f"{r['test_mean_snr_improvement_db']:+.3f} dB | {r['diff_test_minus_val_db']:+.3f} dB |"
        )
    lines.extend([
        "",
        "## Scientific Limitations",
        "1. Test Dataset uses upstream MS-SNSD test sources in a custom factorial design, not the official MS-SNSD benchmark protocol.",
        "2. The 5,400 mixtures come from 100 clean clips and 51 noise files and are not fully independent.",
        "3. Test clean speaker identities are unverified (`clnsp*.wav` has no speaker IDs).",
        "4. Some noise categories have very few source files (`VacuumCleaner` has only 1 file).",
        "5. Upstream noise data contains within-split duplicate waveforms noted in the dataset audit.",
        "6. Test noise categories also appeared in training (using different upstream test WAV files).",
        "7. Waveform SNR Improvement does not directly measure perceptual quality or speech intelligibility.",
        "8. Timing/RTF reflects offline single-thread CPU throughput on this machine, not real-time streaming capability.",
        "9. Validation scores were used for model selection and hyperparameter tuning, not unbiased final performance.",
        "10. One test case was manually inspected prior to adding EMA temporal smoothing; therefore the existing test set should not be described as completely unseen during EMA development.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
