"""Verification, visualization, and frozen benchmark config for expanded pipeline."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from ..audio import load_wav
from ..core.contracts import AudioBuffer
from ..data.archive import file_sha256
from ..data.mixing import component_snr_db
from ..data.pipeline import read_jsonl, write_json
from ..transforms.stft import STFTConfig
from .mixing import BoundedAudioCache, reconstruct_mixture


def verify_expanded_dataset(
    dataset_root: Path,
    *,
    sample_train_checks: int = 200,
    sample_val_checks: int = 100,
    check_all_test: bool = True,
    peak_limit: float = 0.95,
    log=print,
) -> dict[str, Any]:
    """Comprehensive verification of splits, quotas, reproducibility, and test WAVs.

    Never runs any denoiser on test set.
    """
    manifests = dataset_root / "manifests"
    inventory = read_jsonl(manifests / "source_inventory.jsonl")
    clean_clips = read_jsonl(manifests / "clean_clips.jsonl")
    train_m = read_jsonl(manifests / "train_manifest.jsonl")
    val_m = read_jsonl(manifests / "validation_manifest.jsonl")
    test_m = read_jsonl(manifests / "test_manifest.jsonl")

    # 1. Source boundary checks
    inv_by_id = {r["source_id"]: r for r in inventory}
    train_spk = {r["group_id"] for r in inventory if r["role"] == "clean" and r["assigned_split"] == "train"}
    val_spk = {r["group_id"] for r in inventory if r["role"] == "clean" and r["assigned_split"] == "validation"}
    assert len(train_spk) == 46 and len(val_spk) == 12 and not (train_spk & val_spk)

    for m in train_m:
        assert m["split"] == "train"
        assert inv_by_id[m["noise_source_id"]]["assigned_split"] == "train"
        assert inv_by_id[m["noise_source_id"]]["upstream_split"] == "train"
        for s in m["clean_source_segments"]:
            assert inv_by_id[s["source_id"]]["assigned_split"] == "train"
            assert inv_by_id[s["source_id"]]["upstream_split"] == "train"

    for m in val_m:
        assert m["split"] == "validation"
        assert inv_by_id[m["noise_source_id"]]["assigned_split"] == "validation"
        assert inv_by_id[m["noise_source_id"]]["upstream_split"] == "train"
        for s in m["clean_source_segments"]:
            assert inv_by_id[s["source_id"]]["assigned_split"] == "validation"
            assert inv_by_id[s["source_id"]]["upstream_split"] == "train"

    for m in test_m:
        assert m["split"] == "test"
        assert inv_by_id[m["noise_source_id"]]["upstream_split"] == "test"
        for s in m["clean_source_segments"]:
            assert inv_by_id[s["source_id"]]["upstream_split"] == "test"

    # 2. Quota checks
    assert len(train_m) == 18000, f"Expected 18000 train mixes, got {len(train_m)}"
    assert len(val_m) == 1980, f"Expected 1980 val mixes, got {len(val_m)}"
    assert len(test_m) == 5400, f"Expected 5400 test mixes, got {len(test_m)}"

    tr_snr = Counter(m["requested_snr_db"] for m in train_m)
    assert all(v == 3000 for v in tr_snr.values()) and len(tr_snr) == 6
    tr_cell = Counter((m["noise_category"], m["requested_snr_db"]) for m in train_m)
    assert len(tr_cell) == 162 and set(tr_cell.values()) <= {111, 112}
    tr_cat = Counter(m["noise_category"] for m in train_m)
    assert len(tr_cat) == 27 and set(tr_cat.values()) <= {666, 667}
    tr_clean_use = Counter(m["clean_clip_id"] for m in train_m)
    assert len(tr_clean_use) == 6000 and set(tr_clean_use.values()) == {3}

    va_cat = Counter(m["noise_category"] for m in val_m)
    assert len(va_cat) == 11 and set(va_cat.values()) == {180}
    va_snr = Counter(m["requested_snr_db"] for m in val_m)
    assert len(va_snr) == 6 and set(va_snr.values()) == {330}
    va_clean_use = Counter(m["clean_clip_id"] for m in val_m)
    assert len(va_clean_use) == 300

    te_cat = Counter(m["noise_category"] for m in test_m)
    assert len(te_cat) == 9 and set(te_cat.values()) == {600}
    te_snr = Counter(m["requested_snr_db"] for m in test_m)
    assert len(te_snr) == 6 and set(te_snr.values()) == {900}
    te_clean_use = Counter(m["clean_clip_id"] for m in test_m)
    assert len(te_clean_use) == 100 and set(te_clean_use.values()) == {54}

    # Check all noise sources represented
    assert len({m["noise_source_id"] for m in train_m}) == 105
    assert len({m["noise_source_id"] for m in val_m}) == 23
    assert len({m["noise_source_id"] for m in test_m}) == 51

    # 3. On-the-fly determinism & metadata match on samples
    cache = BoundedAudioCache(max_bytes=128 * 1024 * 1024)
    max_snr_err_tr = 0.0
    step_tr = max(1, len(train_m) // sample_train_checks)
    for m in train_m[::step_tr]:
        r1 = reconstruct_mixture(m, cache, peak_limit=peak_limit, verify_metadata=True)
        r2 = reconstruct_mixture(m, cache, peak_limit=peak_limit, verify_metadata=False)
        assert np.array_equal(r1.noisy.samples, r2.noisy.samples), "Non-deterministic train mix!"
        assert np.array_equal(r1.noisy.samples, r1.clean.samples + r1.noise.samples)
        assert float(np.max(np.abs(r1.noisy.samples))) <= peak_limit + 2e-7
        max_snr_err_tr = max(max_snr_err_tr, abs(r1.measured_snr_db - float(m["requested_snr_db"])))

    max_snr_err_va = 0.0
    step_va = max(1, len(val_m) // sample_val_checks)
    for m in val_m[::step_va]:
        r1 = reconstruct_mixture(m, cache, peak_limit=peak_limit, verify_metadata=True)
        assert np.array_equal(r1.noisy.samples, r1.clean.samples + r1.noise.samples)
        assert float(np.max(np.abs(r1.noisy.samples))) <= peak_limit + 2e-7
        max_snr_err_va = max(max_snr_err_va, abs(r1.measured_snr_db - float(m["requested_snr_db"])))

    # 4. Test WAV integrity checks (NO denoiser run!)
    max_snr_err_te = 0.0
    max_res_err_te = 0.0
    test_checked = 0
    if check_all_test:
        for idx, m in enumerate(test_m, start=1):
            c_path = dataset_root / m["clean_path"]
            n_path = dataset_root / m["noise_path"]
            x_path = dataset_root / m["noisy_path"]
            for p in (c_path, n_path, x_path):
                info = sf.info(str(p))
                assert info.subtype == "FLOAT", f"Expected FLOAT WAV: {p}"
                assert info.samplerate == 16000 and info.channels == 1 and info.frames == 64000
            clean_a = load_wav(c_path, target_sample_rate=None)
            noise_a = load_wav(n_path, target_sample_rate=None)
            noisy_a = load_wav(x_path, target_sample_rate=None)
            assert np.isfinite(clean_a.samples).all() and np.isfinite(noise_a.samples).all() and np.isfinite(noisy_a.samples).all()
            assert np.array_equal(noisy_a.samples, clean_a.samples + noise_a.samples), f"Non-additive test WAV: {m['case_id']}"
            assert float(np.max(np.abs(noisy_a.samples))) <= peak_limit + 2e-7
            comp_snr = component_snr_db(clean_a, noise_a)
            res = AudioBuffer(noisy_a.samples - clean_a.samples, 16000)
            res_snr = component_snr_db(clean_a, res)
            max_snr_err_te = max(max_snr_err_te, abs(comp_snr - float(m["requested_snr_db"])))
            max_res_err_te = max(max_res_err_te, abs(res_snr - float(m["requested_snr_db"])))
            test_checked += 1
            if idx % 1000 == 0:
                log(f"  [verify test] {idx}/{len(test_m)} WAV triplets checked")

    result = {
        "passed": True,
        "train_mixtures": len(train_m),
        "val_mixtures": len(val_m),
        "test_mixtures": len(test_m),
        "test_wav_triplets_checked": test_checked,
        "max_train_snr_error_db": max_snr_err_tr,
        "max_val_snr_error_db": max_snr_err_va,
        "max_test_component_snr_error_db": max_snr_err_te,
        "max_test_residual_snr_error_db": max_res_err_te,
        "train_clean_usage_min_max": [min(tr_clean_use.values()), max(tr_clean_use.values())],
        "val_clean_usage_min_max": [min(va_clean_use.values()), max(va_clean_use.values())],
        "test_clean_usage_min_max": [min(te_clean_use.values()), max(te_clean_use.values())],
        "noise_sources_represented": {"train": 105, "validation": 23, "test": 51},
        "denoiser_run_on_test": False,
    }
    write_json(dataset_root / "statistics" / "verification_report.json", result)
    return result


def generate_dataset_plots(dataset_root: Path) -> None:
    stats = dataset_root / "statistics"
    plots = stats / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary = json.loads((stats / "dataset_summary.json").read_text(encoding="utf-8"))

    # 1. Mixtures by split
    splits = ["train", "validation", "test"]
    counts = [summary["splits"][s]["mixtures"] for s in splits]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(splits, counts, color=["#2b6cb0", "#38a169", "#dd6b20"])
    ax.set_title("Mixtures by Split")
    ax.set_ylabel("Number of 4s mixtures")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 300, f"{c:,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots / "mixtures_by_split.png", dpi=150)
    plt.close(fig)

    # 2. Noise category distribution (train)
    with (stats / "noise_distribution.csv").open(encoding="utf-8") as f:
        noise_rows = list(csv.DictReader(f))
    tr_n = sorted([r for r in noise_rows if r["split"] == "train"], key=lambda r: r["noise_category"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([r["noise_category"] for r in tr_n], [int(r["mixtures"]) for r in tr_n], color="#2b6cb0")
    ax.set_title("Train Mixtures by Noise Category (27 categories)")
    ax.set_ylabel("Mixtures")
    plt.xticks(rotation=65, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "train_noise_categories.png", dpi=150)
    plt.close(fig)

    # 3. SNR distribution by split
    with (stats / "snr_distribution.csv").open(encoding="utf-8") as f:
        snr_rows = list(csv.DictReader(f))
    snrs = sorted({float(r["snr_db"]) for r in snr_rows})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, sp in zip(axes, splits):
        vals = [int(r["mixtures"]) for s in snrs for r in snr_rows if r["split"] == sp and float(r["snr_db"]) == s]
        ax.bar([str(int(s)) for s in snrs], vals, color="#4a5568")
        ax.set_title(f"{sp.title()} SNR Distribution")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Mixtures")
    fig.tight_layout()
    fig.savefig(plots / "snr_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Noise Category x SNR heatmap (Train)
    with (stats / "noise_snr_distribution.csv").open(encoding="utf-8") as f:
        ns_rows = list(csv.DictReader(f))
    cats = sorted({r["noise_category"] for r in ns_rows if r["split"] == "train"})
    mat = np.zeros((len(cats), len(snrs)), dtype=int)
    for r in ns_rows:
        if r["split"] == "train":
            mat[cats.index(r["noise_category"]), snrs.index(float(r["snr_db"]))] = int(r["mixtures"])
    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=108, vmax=115)
    ax.set_xticks(range(len(snrs)))
    ax.set_xticklabels([f"{int(s)} dB" for s in snrs])
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=8)
    ax.set_title("Train Category × SNR Mixture Counts")
    fig.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(plots / "train_category_snr_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Speaker distribution (clean clips)
    with (stats / "speaker_distribution.csv").open(encoding="utf-8") as f:
        spk_rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, sp in zip(axes, ["train", "validation"]):
        sr = [r for r in spk_rows if r["split"] == sp]
        ax.bar(range(len(sr)), [int(r["clean_clips"]) for r in sr], color="#3182ce" if sp == "train" else "#38a169")
        ax.set_title(f"{sp.title()} Clean Clips per Speaker Group ({len(sr)})")
        ax.set_xlabel("Speaker index")
        ax.set_ylabel("4s Clean Clips")
    fig.tight_layout()
    fig.savefig(plots / "speaker_distribution.png", dpi=150)
    plt.close(fig)


def generate_learning_curves(run_dir: Path, title_prefix: str) -> None:
    history_csv = run_dir / "training_history.csv"
    if not history_csv.is_file():
        return
    with history_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    epochs_all = [int(r["epoch"]) for r in rows]
    val_loss = [float(r["validation_loss"]) for r in rows]
    val_dsnr = [float(r["validation_mean_snr_improvement"]) for r in rows]
    tr_rows = [r for r in rows if r["training_loss"] != ""]
    tr_ep = [int(r["epoch"]) for r in tr_rows]
    tr_loss = [float(r["training_loss"]) for r in tr_rows]
    tr_time = [float(r["training_time"]) for r in tr_rows]

    best_idx = int(np.argmax(val_dsnr[1:])) + 1 if len(val_dsnr) > 1 else 0
    best_ep = epochs_all[best_idx]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(tr_ep, tr_loss, marker="o", label="Train loss")
    axes[0].plot(epochs_all, val_loss, marker="s", label="Val loss")
    axes[0].axvline(best_ep, color="red", linestyle="--", alpha=0.6, label=f"Best ep {best_ep}")
    axes[0].set_title(f"{title_prefix}: Objective Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs_all, val_dsnr, marker="o", color="#2b6cb0", label="Val Mean ΔSNR")
    axes[1].axvline(best_ep, color="red", linestyle="--", alpha=0.6, label=f"Best ep {best_ep}")
    axes[1].set_title(f"{title_prefix}: Val SNR Improvement (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean ΔSNR (dB)")
    axes[1].legend(fontsize=8)

    axes[2].bar(tr_ep, tr_time, color="#4a5568")
    axes[2].set_title(f"{title_prefix}: Training Time / Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Seconds")

    fig.tight_layout()
    fig.savefig(run_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def generate_dsp_tuning_plots(tuning_dir: Path) -> None:
    ss_csv = tuning_dir / "spectral_subtraction_grid.csv"
    w_csv = tuning_dir / "wiener_grid.csv"
    if not ss_csv.is_file() or not w_csv.is_file():
        return
    with ss_csv.open(encoding="utf-8") as f:
        ss_rows = list(csv.DictReader(f))
    with w_csv.open(encoding="utf-8") as f:
        w_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Slice each response curve at its method's best EMA, including legacy CSVs.
    best_ss_ema = float(ss_rows[0].get("temporal_smoothing", 0.0))
    best_w_ema = float(w_rows[0].get("temporal_smoothing", 0.0))
    ss_slice = [r for r in ss_rows if float(r.get("temporal_smoothing", 0.0)) == best_ss_ema]
    w_slice = [r for r in w_rows if float(r.get("temporal_smoothing", 0.0)) == best_w_ema]

    # SS: mean ΔSNR by alpha (grouped by beta for best lef)
    best_lef_ss = float(ss_rows[0]["low_energy_fraction"])
    betas = sorted({float(r["beta"]) for r in ss_rows})
    alphas = sorted({float(r["alpha"]) for r in ss_rows})
    for b in betas:
        ys = [
            float(next(r["mean_snr_improvement_db"] for r in ss_slice if float(r["alpha"]) == a and float(r["beta"]) == b and float(r["low_energy_fraction"]) == best_lef_ss))
            for a in alphas
        ]
        axes[0, 0].plot(alphas, ys, marker="o", label=f"beta={b}")
    axes[0, 0].set_title(f"Spectral Subtraction: alpha vs ΔSNR (lef={best_lef_ss}, EMA={best_ss_ema})")
    axes[0, 0].set_xlabel("alpha")
    axes[0, 0].set_ylabel("Mean ΔSNR (dB)")
    axes[0, 0].legend(fontsize=8)

    # SS: boxplot-like scatter of low_energy_fraction
    lefs = sorted({float(r["low_energy_fraction"]) for r in ss_rows})
    for lef in lefs:
        vals = [float(r["mean_snr_improvement_db"]) for r in ss_rows if float(r["low_energy_fraction"]) == lef]
        axes[0, 1].scatter([lef] * len(vals), vals, alpha=0.6)
    axes[0, 1].set_title("SS: All Configs by low_energy_fraction")
    axes[0, 1].set_xlabel("low_energy_fraction")
    axes[0, 1].set_ylabel("Mean ΔSNR (dB)")

    # Wiener: gain_floor vs ΔSNR per lef
    floors = sorted({float(r["gain_floor"]) for r in w_rows})
    for lef in lefs:
        ys = [
            float(next(r["mean_snr_improvement_db"] for r in w_slice if float(r["gain_floor"]) == gf and float(r["low_energy_fraction"]) == lef))
            for gf in floors
        ]
        axes[1, 0].plot(floors, ys, marker="o", label=f"lef={lef}")
    axes[1, 0].set_title(f"Wiener: gain_floor vs Mean ΔSNR (EMA={best_w_ema})")
    axes[1, 0].set_xlabel("gain_floor")
    axes[1, 0].set_ylabel("Mean ΔSNR (dB)")
    axes[1, 0].legend(fontsize=8)

    # Top 10 SS vs Top 10 Wiener ranked
    axes[1, 1].plot(range(1, min(15, len(ss_rows)) + 1), [float(r["mean_snr_improvement_db"]) for r in ss_rows[:15]], marker="o", label="SS top 15")
    axes[1, 1].plot(range(1, min(15, len(w_rows)) + 1), [float(r["mean_snr_improvement_db"]) for r in w_rows[:15]], marker="s", label="Wiener top 15")
    axes[1, 1].set_title("Ranked Configs: Mean Val ΔSNR")
    axes[1, 1].set_xlabel("Rank")
    axes[1, 1].set_ylabel("Mean ΔSNR (dB)")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(tuning_dir / "dsp_tuning_plots.png", dpi=150)
    plt.close(fig)


def write_frozen_benchmark_config(
    output_path: Path,
    dataset_root: Path,
    artifacts_root: Path,
) -> dict[str, Any]:
    test_manifest = dataset_root / "manifests" / "test_manifest.jsonl"
    best_ss = json.loads((artifacts_root / "dsp_tuning" / "best_spectral_subtraction.json").read_text(encoding="utf-8"))
    best_w = json.loads((artifacts_root / "dsp_tuning" / "best_wiener.json").read_text(encoding="utf-8"))
    mag_res = json.loads((artifacts_root / "magnitude" / "validation_results.json").read_text(encoding="utf-8"))
    cplx_res = json.loads((artifacts_root / "complex" / "validation_results.json").read_text(encoding="utf-8"))

    cfg = {
        "schema": "frozen-benchmark-config-v1",
        "benchmark_executed": False,
        "test_dataset_path": str((dataset_root / "test").resolve()),
        "test_manifest_path": str(test_manifest.resolve()),
        "test_manifest_sha256": file_sha256(test_manifest),
        "stft_configuration": STFTConfig().to_dict(),
        "evaluation_metric_convention": {
            "metric": "waveform_snr_improvement_db",
            "aggregation": "macro_average_across_cases",
            "normalization_or_alignment": "none",
            "dtype": "float64_computation_on_float32_audio",
            "source_module": "src/speech_enhancement/evaluation/metrics.py",
        },
        "methods": {
            "spectral_subtraction": {
                "noise_estimation_mode": "automatic",
                "alpha": best_ss["best_config"]["alpha"],
                "beta": best_ss["best_config"]["beta"],
                "low_energy_fraction": best_ss["best_config"]["low_energy_fraction"],
                "min_valid_frames": best_ss["best_config"]["min_valid_frames"],
                "temporal_smoothing": best_ss["best_config"].get("temporal_smoothing", 0.0),
                "validation_mean_snr_improvement_db": best_ss["best_config"]["mean_snr_improvement_db"],
            },
            "wiener": {
                "noise_estimation_mode": "automatic",
                "gain_floor": best_w["best_config"]["gain_floor"],
                "low_energy_fraction": best_w["best_config"]["low_energy_fraction"],
                "min_valid_frames": best_w["best_config"]["min_valid_frames"],
                "temporal_smoothing": best_w["best_config"].get("temporal_smoothing", 0.0),
                "validation_mean_snr_improvement_db": best_w["best_config"]["mean_snr_improvement_db"],
            },
            "neural_spectral_masking": {
                "checkpoint_path": mag_res["best_checkpoint_path"],
                "weights_sha256": mag_res["weights_sha256"],
                "best_epoch": mag_res["best_epoch"],
                "validation_mean_snr_improvement_db": mag_res["best_validation"]["validation_mean_snr_improvement"],
            },
            "neural_complex_masking": {
                "checkpoint_path": cplx_res["best_checkpoint_path"],
                "weights_sha256": cplx_res["weights_sha256"],
                "best_epoch": cplx_res["best_epoch"],
                "validation_mean_snr_improvement_db": cplx_res["best_validation"]["validation_mean_snr_improvement"],
            },
        },
    }
    write_json(output_path, cfg)
    return cfg
