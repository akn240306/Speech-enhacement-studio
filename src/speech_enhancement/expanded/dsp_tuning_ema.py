"""Full joint EMA grid search, ablation study, musical noise diagnostics, and reporting.

Does not overwrite legacy dsp_tuning/ or frozen_benchmark_config.json.
Never touches test audio or runs any denoiser on the test set.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import resource
import subprocess
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import ShortTimeFFT

from ..audio import save_wav
from ..core.contracts import AudioBuffer
from ..data.archive import file_sha256
from ..data.pipeline import read_jsonl, write_json
from ..evaluation.metrics import evaluate_enhancement
from ..methods.gain_smoothing import temporal_gain_smoothing, validate_temporal_smoothing
from ..methods.spectral_subtraction import (
    SpectralSubtractionConfig,
    SpectralSubtractionDenoiser,
    spectral_subtraction_gain,
)
from ..methods.wiener import WienerConfig, WienerDenoiser, wiener_gain
from ..noise.estimation import NoiseEstimationConfig, estimate_noise_power
from ..transforms.stft import STFTConfig, _make_transform, istft, stft
from .mixing import BoundedAudioCache, reconstruct_mixture


SS_ALPHAS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
SS_BETAS: tuple[float, ...] = (0.001, 0.01, 0.02, 0.05)
WIENER_FLOORS: tuple[float, ...] = (0.0, 0.05, 0.1, math.sqrt(0.02), 0.2)
LOW_ENERGY_FRACTIONS: tuple[float, ...] = (0.1, 0.2, 0.3)
TEMPORAL_SMOOTHING_VALUES: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.9)
MIN_VALID_FRAMES = 5

WAVEFORM_ATOL = 1e-6
METRIC_ATOL_DB = 1e-6
TIE_TOL_DB = 1e-12
NEAR_ZERO_THRESHOLD = 1e-3

OLD_SS_BASELINE = (3.0, 0.01, 0.3, 0.0)
OLD_W_BASELINE = (0.0, 0.3, 0.0)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_ss_keys() -> list[tuple[float, float, float, float]]:
    return [
        (a, b, lef, lam)
        for lef in LOW_ENERGY_FRACTIONS
        for a in SS_ALPHAS
        for b in SS_BETAS
        for lam in TEMPORAL_SMOOTHING_VALUES
    ]


def _build_w_keys() -> list[tuple[float, float, float]]:
    return [
        (gf, lef, lam)
        for lef in LOW_ENERGY_FRACTIONS
        for gf in WIENER_FLOORS
        for lam in TEMPORAL_SMOOTHING_VALUES
    ]


def _gain_stats(gain: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean_abs_temporal_diff D_G, max_abs_diff, exact_zero_prop, near_zero_prop)."""
    if gain.shape[1] > 1:
        diffs = np.abs(np.diff(gain, axis=1))
        d_g = float(np.mean(diffs, dtype=np.float64))
        max_d = float(np.max(diffs))
    else:
        d_g = 0.0
        max_d = 0.0
    zero_prop = float(np.mean(gain == 0.0))
    near_zero_prop = float(np.mean(gain < NEAR_ZERO_THRESHOLD))
    return d_g, max_d, zero_prop, near_zero_prop


def _reconstruct_with_ema(noisy_stft, gain: np.ndarray, lam: float, transform: ShortTimeFFT) -> tuple[AudioBuffer, np.ndarray]:
    if lam > 0.0:
        g_eff = temporal_gain_smoothing(gain, lam)
    else:
        g_eff = gain
    rec = transform.istft(g_eff * noisy_stft.spectrum, k0=0, k1=noisy_stft.analysis_length)
    rec = rec[: noisy_stft.original_length]
    if not np.isfinite(rec).all() or np.max(np.abs(rec)) > np.finfo(np.float32).max:
        raise ValueError("Reconstructed values cannot be represented as finite float32.")
    return AudioBuffer(rec.astype(np.float32), noisy_stft.config.sample_rate), g_eff


def verify_numerical_equivalence(
    val_entries: list[dict[str, Any]],
    stft_cfg: STFTConfig,
    cache: BoundedAudioCache,
    output_path: Path,
) -> dict[str, Any]:
    """Compare optimized tuning path vs production Denoiser.enhance() rigorously."""
    transform = _make_transform(stft_cfg)
    # Pick representative entries spanning diverse categories and all 6 SNRs
    chosen: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, float]] = set()
    target_cats = ("AirConditioner", "AirportAnnouncements", "Babble", "ShuttingDoor", "Typing", "VacuumCleaner")
    for cat in target_cats:
        for e in val_entries:
            if e["noise_category"] == cat and (cat, float(e["requested_snr_db"])) not in seen_pairs:
                chosen.append(e)
                seen_pairs.add((cat, float(e["requested_snr_db"])))
                if len(seen_pairs) >= 12:
                    break
        if len(chosen) >= 12:
            break

    max_abs_diff = 0.0
    max_rms_diff = 0.0
    max_snr_diff = 0.0
    n_checks = 0

    for entry in chosen:
        mixed = reconstruct_mixture(entry, cache)
        noisy_stft = stft(mixed.noisy, stft_cfg)
        noisy_power = np.abs(noisy_stft.spectrum) ** 2
        for lef in LOW_ENERGY_FRACTIONS:
            ne_cfg = NoiseEstimationConfig(low_energy_fraction=lef, min_valid_frames=MIN_VALID_FRAMES)
            est = estimate_noise_power(noisy_stft, config=ne_cfg)
            for alpha, beta in ((0.5, 0.001), (1.5, 0.02), (3.0, 0.01)):
                raw_g = spectral_subtraction_gain(noisy_power, est.power, alpha=alpha, beta=beta)
                for lam in TEMPORAL_SMOOTHING_VALUES:
                    opt_audio, _ = _reconstruct_with_ema(noisy_stft, raw_g, lam, transform)
                    prod_audio = SpectralSubtractionDenoiser(
                        SpectralSubtractionConfig(
                            stft=stft_cfg, noise=ne_cfg, alpha=alpha, beta=beta, temporal_smoothing=lam
                        )
                    ).enhance(mixed.noisy).audio
                    diff = np.abs(opt_audio.samples.astype(np.float64) - prod_audio.samples.astype(np.float64))
                    max_abs_diff = max(max_abs_diff, float(np.max(diff)))
                    max_rms_diff = max(max_rms_diff, float(np.sqrt(np.mean(diff * diff))))
                    m_opt = evaluate_enhancement(mixed.clean, mixed.noisy, opt_audio)
                    m_prod = evaluate_enhancement(mixed.clean, mixed.noisy, prod_audio)
                    for k in ("input_snr_db", "output_snr_db", "snr_improvement_db"):
                        assert m_opt[k].status == m_prod[k].status
                        if m_opt[k].status == "finite":
                            max_snr_diff = max(max_snr_diff, abs(m_opt[k].value - m_prod[k].value))
                    n_checks += 1
            for gf in (0.0, 0.1, 0.2):
                raw_g = wiener_gain(noisy_power, est.power, gain_floor=gf)
                for lam in TEMPORAL_SMOOTHING_VALUES:
                    opt_audio, _ = _reconstruct_with_ema(noisy_stft, raw_g, lam, transform)
                    prod_audio = WienerDenoiser(
                        WienerConfig(stft=stft_cfg, noise=ne_cfg, gain_floor=gf, temporal_smoothing=lam)
                    ).enhance(mixed.noisy).audio
                    diff = np.abs(opt_audio.samples.astype(np.float64) - prod_audio.samples.astype(np.float64))
                    max_abs_diff = max(max_abs_diff, float(np.max(diff)))
                    max_rms_diff = max(max_rms_diff, float(np.sqrt(np.mean(diff * diff))))
                    m_opt = evaluate_enhancement(mixed.clean, mixed.noisy, opt_audio)
                    m_prod = evaluate_enhancement(mixed.clean, mixed.noisy, prod_audio)
                    for k in ("input_snr_db", "output_snr_db", "snr_improvement_db"):
                        assert m_opt[k].status == m_prod[k].status
                        if m_opt[k].status == "finite":
                            max_snr_diff = max(max_snr_diff, abs(m_opt[k].value - m_prod[k].value))
                    n_checks += 1

    # Synthetic edge cases: zero-power bins & silent audio
    silent = AudioBuffer(np.zeros(4096, dtype=np.float32), stft_cfg.sample_rate)
    for lam in TEMPORAL_SMOOTHING_VALUES:
        ss_sil = SpectralSubtractionDenoiser(SpectralSubtractionConfig(stft=stft_cfg, temporal_smoothing=lam)).enhance(silent).audio
        w_sil = WienerDenoiser(WienerConfig(stft=stft_cfg, temporal_smoothing=lam)).enhance(silent).audio
        assert np.array_equal(ss_sil.samples, silent.samples)
        assert np.array_equal(w_sil.samples, silent.samples)
        n_checks += 2

    # Signal with zero-energy region (creates zero-power bins)
    sig = np.zeros(4096, dtype=np.float32)
    t = np.arange(2048) / stft_cfg.sample_rate
    sig[1024:3072] = (0.15 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    zero_bin_audio = AudioBuffer(sig, stft_cfg.sample_rate)
    z_stft = stft(zero_bin_audio, stft_cfg)
    z_pow = np.abs(z_stft.spectrum) ** 2
    z_est = estimate_noise_power(z_stft, config=NoiseEstimationConfig(0.2, MIN_VALID_FRAMES))
    for lam in TEMPORAL_SMOOTHING_VALUES:
        g_ss = spectral_subtraction_gain(z_pow, z_est.power, alpha=2.0, beta=0.01)
        opt_ss, _ = _reconstruct_with_ema(z_stft, g_ss, lam, transform)
        prod_ss = SpectralSubtractionDenoiser(SpectralSubtractionConfig(stft=stft_cfg, alpha=2.0, beta=0.01, temporal_smoothing=lam)).enhance(zero_bin_audio).audio
        d = float(np.max(np.abs(opt_ss.samples - prod_ss.samples)))
        max_abs_diff = max(max_abs_diff, d)
        g_w = wiener_gain(z_pow, z_est.power, gain_floor=0.05)
        opt_w, _ = _reconstruct_with_ema(z_stft, g_w, lam, transform)
        prod_w = WienerDenoiser(WienerConfig(stft=stft_cfg, gain_floor=0.05, temporal_smoothing=lam)).enhance(zero_bin_audio).audio
        d2 = float(np.max(np.abs(opt_w.samples - prod_w.samples)))
        max_abs_diff = max(max_abs_diff, d2)
        n_checks += 2

    passed = (max_abs_diff <= WAVEFORM_ATOL) and (max_snr_diff <= METRIC_ATOL_DB)
    report = {
        "passed": passed,
        "n_validation_cases_checked": len(chosen),
        "n_combinations_checked": n_checks,
        "waveform_atol": WAVEFORM_ATOL,
        "metric_atol_db": METRIC_ATOL_DB,
        "max_abs_waveform_diff": max_abs_diff,
        "max_rms_waveform_diff": max_rms_diff,
        "max_snr_metric_diff_db": max_snr_diff,
        "categories_covered": sorted({e["noise_category"] for e in chosen}),
        "snrs_covered": sorted({float(e["requested_snr_db"]) for e in chosen}),
    }
    write_json(output_path, report)
    if not passed:
        raise ValueError(f"Numerical equivalence failed: {report}")
    return report


def _process_chunk_worker(args: tuple[list[tuple[int, dict[str, Any]]], dict[str, Any]]) -> dict[str, Any]:
    """Worker evaluating a chunk of validation entries across all 300 SS + 75 Wiener configs."""
    indexed_entries, stft_dict = args
    stft_cfg = STFTConfig(
        sample_rate=stft_dict["sample_rate"],
        n_fft=stft_dict["n_fft"],
        win_length=stft_dict["win_length"],
        hop_length=stft_dict["hop_length"],
    )
    transform = _make_transform(stft_cfg)
    cache = BoundedAudioCache(max_bytes=128 * 1024 * 1024)

    ss_keys = _build_ss_keys()
    w_keys = _build_w_keys()
    n_ss = len(ss_keys)
    n_w = len(w_keys)
    n_c = len(indexed_entries)

    ss_in = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_out = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_imp = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_dg = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_z = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_nz = np.full((n_ss, n_c), np.nan, dtype=np.float64)
    ss_fail = np.zeros(n_ss, dtype=np.int64)

    w_in = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_out = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_imp = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_dg = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_z = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_nz = np.full((n_w, n_c), np.nan, dtype=np.float64)
    w_fail = np.zeros(n_w, dtype=np.int64)

    global_indices = [idx for idx, _ in indexed_entries]

    for local_i, (_, entry) in enumerate(indexed_entries):
        mixed = reconstruct_mixture(entry, cache)
        noisy_stft = stft(mixed.noisy, stft_cfg)
        spec = noisy_stft.spectrum
        noisy_power = np.abs(spec) ** 2
        clean_ref = mixed.clean
        noisy_ref = mixed.noisy

        # Precompute clean energy & input SNR once per recording
        ss_idx = 0
        w_idx = 0
        for lef in LOW_ENERGY_FRACTIONS:
            ne_cfg = NoiseEstimationConfig(low_energy_fraction=lef, min_valid_frames=MIN_VALID_FRAMES)
            est = estimate_noise_power(noisy_stft, config=ne_cfg)

            for a in SS_ALPHAS:
                for b in SS_BETAS:
                    raw_g = spectral_subtraction_gain(noisy_power, est.power, alpha=a, beta=b)
                    for lam in TEMPORAL_SMOOTHING_VALUES:
                        try:
                            enh, g_eff = _reconstruct_with_ema(noisy_stft, raw_g, lam, transform)
                            m = evaluate_enhancement(clean_ref, noisy_ref, enh)
                            if m["snr_improvement_db"].status == "finite":
                                ss_in[ss_idx, local_i] = m["input_snr_db"].value
                                ss_out[ss_idx, local_i] = m["output_snr_db"].value
                                ss_imp[ss_idx, local_i] = m["snr_improvement_db"].value
                                d_g, _, zp, nzp = _gain_stats(g_eff)
                                ss_dg[ss_idx, local_i] = d_g
                                ss_z[ss_idx, local_i] = zp
                                ss_nz[ss_idx, local_i] = nzp
                            else:
                                ss_fail[ss_idx] += 1
                        except Exception:
                            ss_fail[ss_idx] += 1
                        ss_idx += 1

            for gf in WIENER_FLOORS:
                raw_g = wiener_gain(noisy_power, est.power, gain_floor=gf)
                for lam in TEMPORAL_SMOOTHING_VALUES:
                    try:
                        enh, g_eff = _reconstruct_with_ema(noisy_stft, raw_g, lam, transform)
                        m = evaluate_enhancement(clean_ref, noisy_ref, enh)
                        if m["snr_improvement_db"].status == "finite":
                            w_in[w_idx, local_i] = m["input_snr_db"].value
                            w_out[w_idx, local_i] = m["output_snr_db"].value
                            w_imp[w_idx, local_i] = m["snr_improvement_db"].value
                            d_g, _, zp, nzp = _gain_stats(g_eff)
                            w_dg[w_idx, local_i] = d_g
                            w_z[w_idx, local_i] = zp
                            w_nz[w_idx, local_i] = nzp
                        else:
                            w_fail[w_idx] += 1
                    except Exception:
                        w_fail[w_idx] += 1
                    w_idx += 1

    return {
        "global_indices": global_indices,
        "ss_in": ss_in, "ss_out": ss_out, "ss_imp": ss_imp,
        "ss_dg": ss_dg, "ss_z": ss_z, "ss_nz": ss_nz, "ss_fail": ss_fail,
        "w_in": w_in, "w_out": w_out, "w_imp": w_imp,
        "w_dg": w_dg, "w_z": w_z, "w_nz": w_nz, "w_fail": w_fail,
        "worker_peak_rss_mb": _peak_rss_mb(),
    }


def _summarize_config(
    in_row: np.ndarray,
    out_row: np.ndarray,
    imp_row: np.ndarray,
    dg_row: np.ndarray,
    z_row: np.ndarray,
    nz_row: np.ndarray,
    n_fail: int,
    cats: list[str],
    snrs: list[float],
) -> dict[str, Any]:
    valid_mask = np.isfinite(imp_row)
    vals = imp_row[valid_mask]
    n_total = len(imp_row)
    n_valid = int(np.sum(valid_mask))
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_snr: dict[str, list[float]] = defaultdict(list)
    by_cell: dict[str, list[float]] = defaultdict(list)
    for i in range(n_total):
        if valid_mask[i]:
            v = float(imp_row[i])
            c = cats[i]
            s = f"{snrs[i]:.1f}"
            by_cat[c].append(v)
            by_snr[s].append(v)
            by_cell[f"{c}__{s}dB"].append(v)

    return {
        "n_total": n_total,
        "n_finite": n_valid,
        "n_failures": int(n_fail),
        "mean_input_snr_db": float(np.mean(in_row[valid_mask])),
        "mean_output_snr_db": float(np.mean(out_row[valid_mask])),
        "mean_snr_improvement_db": float(np.mean(vals)),
        "std_snr_improvement_db": float(np.std(vals, ddof=0)),
        "median_snr_improvement_db": float(np.median(vals)),
        "min_snr_improvement_db": float(np.min(vals)),
        "max_snr_improvement_db": float(np.max(vals)),
        "negative_improvement_count": int(np.sum(vals < 0.0)),
        "negative_improvement_rate": float(np.mean(vals < 0.0)),
        "mean_gain_temporal_variation_dg": float(np.mean(dg_row[valid_mask])),
        "mean_exact_zero_gain_prop": float(np.mean(z_row[valid_mask])),
        "mean_near_zero_gain_prop": float(np.mean(nz_row[valid_mask])),
        "near_zero_threshold": NEAR_ZERO_THRESHOLD,
        "by_noise_category": {k: float(np.mean(v)) for k, v in sorted(by_cat.items())},
        "by_input_snr_db": {k: float(np.mean(v)) for k, v in sorted(by_snr.items(), key=lambda x: float(x[0]))},
        "by_category_snr": {k: float(np.mean(v)) for k, v in sorted(by_cell.items())},
    }


def _rank_key(rec: dict[str, Any]) -> tuple:
    # Only complete runs with 0 failures are eligible; tie-break by smaller temporal_smoothing
    eligible = 1 if rec["n_failures"] == 0 else 0
    # Bucket within TIE_TOL_DB for deterministic tie-break
    score_bucket = round(rec["mean_snr_improvement_db"] / TIE_TOL_DB) * TIE_TOL_DB
    return (-eligible, -score_bucket, rec["temporal_smoothing"])


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def run_joint_ema_tuning(
    val_manifest_path: Path,
    output_dir: Path,
    legacy_tuning_dir: Path,
    dataset_root: Path,
    artifacts_root: Path,
    *,
    workers: int = 8,
    chunk_size: int = 45,
    log=print,
) -> dict[str, Any]:
    """Run complete joint EMA DSP grid search, ablation, diagnostics, plots, and frozen config v2."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    plots_dir = output_dir / "plots"
    previews_dir = output_dir / "previews"
    plots_dir.mkdir()
    previews_dir.mkdir()

    t_start = time.monotonic()
    val_hash_before = file_sha256(val_manifest_path)
    val_entries = read_jsonl(val_manifest_path)
    if len(val_entries) != 1980 or any(e.get("split") != "validation" for e in val_entries):
        raise ValueError("Expected exactly 1,980 validation entries.")

    stft_cfg = STFTConfig()
    cache = BoundedAudioCache(max_bytes=128 * 1024 * 1024)

    # 1. Numerical equivalence verification
    log("[1/6] Running numerical equivalence check vs production denoisers...")
    eq_report = verify_numerical_equivalence(val_entries, stft_cfg, cache, output_dir / "numerical_equivalence.json")
    log(f"  Equivalence PASSED: {eq_report['n_combinations_checked']} checks, max_abs={eq_report['max_abs_waveform_diff']:.2e}, max_snr={eq_report['max_snr_metric_diff_db']:.2e} dB")

    # 2. Full joint Grid Search (300 SS + 75 Wiener × 1,980 validation = 742,500 evaluations)
    ss_keys = _build_ss_keys()
    w_keys = _build_w_keys()
    n_ss, n_w, n_val = len(ss_keys), len(w_keys), len(val_entries)
    log(f"[2/6] Running full joint Grid Search: {n_ss} SS + {n_w} Wiener = {n_ss+n_w} configs × {n_val} cases = {(n_ss+n_w)*n_val:,} evaluations (workers={workers})...")

    ss_in = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_out = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_imp = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_dg = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_z = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_nz = np.full((n_ss, n_val), np.nan, dtype=np.float64)
    ss_fail = np.zeros(n_ss, dtype=np.int64)

    w_in = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_out = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_imp = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_dg = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_z = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_nz = np.full((n_w, n_val), np.nan, dtype=np.float64)
    w_fail = np.zeros(n_w, dtype=np.int64)

    stft_dict = {
        "sample_rate": stft_cfg.sample_rate,
        "n_fft": stft_cfg.n_fft,
        "win_length": stft_cfg.win_length,
        "hop_length": stft_cfg.hop_length,
    }
    indexed = list(enumerate(val_entries))
    chunks = [indexed[i : i + chunk_size] for i in range(0, n_val, chunk_size)]
    done_cases = 0
    max_worker_rss = 0.0
    t_grid0 = time.monotonic()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_chunk_worker, (ch, stft_dict)) for ch in chunks]
        for fut in as_completed(futures):
            res = fut.result()
            gidx = res["global_indices"]
            ss_in[:, gidx] = res["ss_in"]
            ss_out[:, gidx] = res["ss_out"]
            ss_imp[:, gidx] = res["ss_imp"]
            ss_dg[:, gidx] = res["ss_dg"]
            ss_z[:, gidx] = res["ss_z"]
            ss_nz[:, gidx] = res["ss_nz"]
            ss_fail += res["ss_fail"]

            w_in[:, gidx] = res["w_in"]
            w_out[:, gidx] = res["w_out"]
            w_imp[:, gidx] = res["w_imp"]
            w_dg[:, gidx] = res["w_dg"]
            w_z[:, gidx] = res["w_z"]
            w_nz[:, gidx] = res["w_nz"]
            w_fail += res["w_fail"]

            max_worker_rss = max(max_worker_rss, res["worker_peak_rss_mb"])
            done_cases += len(gidx)
            if done_cases % 180 == 0 or done_cases == n_val:
                log(f"  [grid] {done_cases}/{n_val} cases ({time.monotonic() - t_grid0:.1f}s, worker_peak_rss={max_worker_rss:.0f}MB)")

    grid_elapsed = time.monotonic() - t_grid0
    cats = [str(e["noise_category"]) for e in val_entries]
    snrs = [float(e["requested_snr_db"]) for e in val_entries]

    # 3. Verify baseline reproduction against legacy artifacts
    log("[3/6] Verifying baseline reproduction against legacy dsp_tuning artifacts...")
    old_ss_json = json.loads((legacy_tuning_dir / "best_spectral_subtraction.json").read_text(encoding="utf-8"))
    old_w_json = json.loads((legacy_tuning_dir / "best_wiener.json").read_text(encoding="utf-8"))
    old_ss_idx = ss_keys.index(OLD_SS_BASELINE)
    old_w_idx = w_keys.index(OLD_W_BASELINE)
    repro_ss = float(np.mean(ss_imp[old_ss_idx]))
    repro_w = float(np.mean(w_imp[old_w_idx]))
    legacy_ss_val = float(old_ss_json["best_config"]["mean_snr_improvement_db"])
    legacy_w_val = float(old_w_json["best_config"]["mean_snr_improvement_db"])
    ss_diff = abs(repro_ss - legacy_ss_val)
    w_diff = abs(repro_w - legacy_w_val)
    baseline_ver = {
        "passed": (ss_diff <= 1e-9) and (w_diff <= 1e-9),
        "spectral_subtraction": {
            "config": {"alpha": 3.0, "beta": 0.01, "low_energy_fraction": 0.3, "temporal_smoothing": 0.0},
            "legacy_mean_snr_improvement_db": legacy_ss_val,
            "reproduced_mean_snr_improvement_db": repro_ss,
            "abs_diff_db": ss_diff,
        },
        "wiener": {
            "config": {"gain_floor": 0.0, "low_energy_fraction": 0.3, "temporal_smoothing": 0.0},
            "legacy_mean_snr_improvement_db": legacy_w_val,
            "reproduced_mean_snr_improvement_db": repro_w,
            "abs_diff_db": w_diff,
        },
    }
    write_json(output_dir / "baseline_verification.json", baseline_ver)
    log(f"  SS baseline diff={ss_diff:.2e} dB ({repro_ss:.6f}), Wiener baseline diff={w_diff:.2e} dB ({repro_w:.6f})")

    # 4. Aggregate & rank all configs
    log("[4/6] Aggregating grid results, ablation study, and paired comparisons...")
    ss_records = []
    for i, (a, b, lef, lam) in enumerate(ss_keys):
        stats = _summarize_config(ss_in[i], ss_out[i], ss_imp[i], ss_dg[i], ss_z[i], ss_nz[i], int(ss_fail[i]), cats, snrs)
        ss_records.append({
            "_idx": i, "alpha": a, "beta": b, "low_energy_fraction": lef,
            "min_valid_frames": MIN_VALID_FRAMES, "temporal_smoothing": lam, **stats,
        })
    ss_records.sort(key=_rank_key)

    w_records = []
    for i, (gf, lef, lam) in enumerate(w_keys):
        stats = _summarize_config(w_in[i], w_out[i], w_imp[i], w_dg[i], w_z[i], w_nz[i], int(w_fail[i]), cats, snrs)
        w_records.append({
            "_idx": i, "gain_floor": gf, "low_energy_fraction": lef,
            "min_valid_frames": MIN_VALID_FRAMES, "temporal_smoothing": lam, **stats,
        })
    w_records.sort(key=_rank_key)

    base_cols = [
        "min_valid_frames", "temporal_smoothing", "n_total", "n_finite", "n_failures",
        "mean_input_snr_db", "mean_output_snr_db", "mean_snr_improvement_db",
        "std_snr_improvement_db", "median_snr_improvement_db",
        "min_snr_improvement_db", "max_snr_improvement_db",
        "negative_improvement_count", "negative_improvement_rate",
        "mean_gain_temporal_variation_dg", "mean_exact_zero_gain_prop", "mean_near_zero_gain_prop",
    ]
    _write_csv(output_dir / "spectral_subtraction_grid.csv", ["alpha", "beta", "low_energy_fraction", *base_cols], ss_records)
    _write_csv(output_dir / "wiener_grid.csv", ["gain_floor", "low_energy_fraction", *base_cols], w_records)

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k != "_idx"}

    ss_best_base = next(r for r in ss_records if r["temporal_smoothing"] == 0.0)
    ss_best_smooth = next(r for r in ss_records if r["temporal_smoothing"] > 0.0)
    ss_best_overall = ss_records[0]

    w_best_base = next(r for r in w_records if r["temporal_smoothing"] == 0.0)
    w_best_smooth = next(r for r in w_records if r["temporal_smoothing"] > 0.0)
    w_best_overall = w_records[0]

    # Save best JSONs
    write_json(output_dir / "best_spectral_subtraction.json", {
        "method_id": "spectral_subtraction",
        "validation_manifest": str(val_manifest_path),
        "validation_manifest_sha256": val_hash_before,
        "noise_estimation_mode": "automatic",
        "n_configs_evaluated": len(ss_records),
        "equivalence_max_abs_diff": eq_report["max_abs_waveform_diff"],
        "tuning_duration_seconds": grid_elapsed,
        "best_baseline_no_smoothing": _strip(ss_best_base),
        "best_with_smoothing": _strip(ss_best_smooth),
        "best_config": _strip(ss_best_overall),
    })
    write_json(output_dir / "best_wiener.json", {
        "method_id": "wiener",
        "validation_manifest": str(val_manifest_path),
        "validation_manifest_sha256": val_hash_before,
        "noise_estimation_mode": "automatic",
        "n_configs_evaluated": len(w_records),
        "equivalence_max_abs_diff": eq_report["max_abs_waveform_diff"],
        "tuning_duration_seconds": grid_elapsed,
        "best_baseline_no_smoothing": _strip(w_best_base),
        "best_with_smoothing": _strip(w_best_smooth),
        "best_config": _strip(w_best_overall),
    })

    # Ablation CSV
    ablation_rows = []
    for method, rec_list, base_key, imp_mat, keys_list, dg_mat in (
        ("spectral_subtraction", ss_records, OLD_SS_BASELINE, ss_imp, ss_keys, ss_dg),
        ("wiener", w_records, OLD_W_BASELINE, w_imp, w_keys, w_dg),
    ):
        for lam in TEMPORAL_SMOOTHING_VALUES:
            # Controlled: fix old baseline params, vary only lam
            if method == "spectral_subtraction":
                ck = (base_key[0], base_key[1], base_key[2], lam)
            else:
                ck = (base_key[0], base_key[1], lam)
            ctrl_rec = next(r for r in rec_list if r["_idx"] == keys_list.index(ck))
            # Envelope: best achievable at this lam
            env_rec = next(r for r in rec_list if r["temporal_smoothing"] == lam)
            ablation_rows.append({
                "method_id": method,
                "study_type": "controlled_sensitivity",
                "temporal_smoothing": lam,
                "mean_snr_improvement_db": ctrl_rec["mean_snr_improvement_db"],
                "std_snr_improvement_db": ctrl_rec["std_snr_improvement_db"],
                "median_snr_improvement_db": ctrl_rec["median_snr_improvement_db"],
                "negative_improvement_rate": ctrl_rec["negative_improvement_rate"],
                "mean_dg": ctrl_rec["mean_gain_temporal_variation_dg"],
                "mean_exact_zero_prop": ctrl_rec["mean_exact_zero_gain_prop"],
                "mean_near_zero_prop": ctrl_rec["mean_near_zero_gain_prop"],
                "params": json.dumps({k: ctrl_rec[k] for k in (["alpha", "beta", "low_energy_fraction"] if method == "spectral_subtraction" else ["gain_floor", "low_energy_fraction"])}),
            })
            ablation_rows.append({
                "method_id": method,
                "study_type": "optimized_envelope",
                "temporal_smoothing": lam,
                "mean_snr_improvement_db": env_rec["mean_snr_improvement_db"],
                "std_snr_improvement_db": env_rec["std_snr_improvement_db"],
                "median_snr_improvement_db": env_rec["median_snr_improvement_db"],
                "negative_improvement_rate": env_rec["negative_improvement_rate"],
                "mean_dg": env_rec["mean_gain_temporal_variation_dg"],
                "mean_exact_zero_prop": env_rec["mean_exact_zero_gain_prop"],
                "mean_near_zero_prop": env_rec["mean_near_zero_gain_prop"],
                "params": json.dumps({k: env_rec[k] for k in (["alpha", "beta", "low_energy_fraction"] if method == "spectral_subtraction" else ["gain_floor", "low_energy_fraction"])}),
            })
    _write_csv(output_dir / "smoothing_ablation.csv", list(ablation_rows[0].keys()), ablation_rows)

    # Paired comparison CSV (best smoothed vs best baseline on each of 1,980 cases)
    paired_rows = []
    for method, base_rec, sm_rec, imp_mat in (
        ("spectral_subtraction", ss_best_base, ss_best_smooth, ss_imp),
        ("wiener", w_best_base, w_best_smooth, w_imp),
    ):
        diff = imp_mat[sm_rec["_idx"]] - imp_mat[base_rec["_idx"]]
        paired_rows.append({
            "method_id": method,
            "scope": "overall",
            "group": "all",
            "n_cases": len(diff),
            "mean_paired_diff_db": float(np.mean(diff)),
            "median_paired_diff_db": float(np.median(diff)),
            "n_improved": int(np.sum(diff > 0)),
            "n_degraded": int(np.sum(diff < 0)),
            "n_unchanged": int(np.sum(diff == 0)),
        })
        for cat in sorted(set(cats)):
            mask = np.array([c == cat for c in cats])
            d = diff[mask]
            paired_rows.append({
                "method_id": method,
                "scope": "noise_category",
                "group": cat,
                "n_cases": int(np.sum(mask)),
                "mean_paired_diff_db": float(np.mean(d)),
                "median_paired_diff_db": float(np.median(d)),
                "n_improved": int(np.sum(d > 0)),
                "n_degraded": int(np.sum(d < 0)),
                "n_unchanged": int(np.sum(d == 0)),
            })
        for snr in sorted(set(snrs)):
            mask = np.array([s == snr for s in snrs])
            d = diff[mask]
            paired_rows.append({
                "method_id": method,
                "scope": "input_snr_db",
                "group": f"{snr:.1f}",
                "n_cases": int(np.sum(mask)),
                "mean_paired_diff_db": float(np.mean(d)),
                "median_paired_diff_db": float(np.median(d)),
                "n_improved": int(np.sum(d > 0)),
                "n_degraded": int(np.sum(d < 0)),
                "n_unchanged": int(np.sum(d == 0)),
            })
    _write_csv(output_dir / "paired_comparison.csv", list(paired_rows[0].keys()), paired_rows)

    # 5. Previews & Plots
    log("[5/6] Generating validation previews and all diagnostic plots...")
    _generate_previews(val_entries, stft_cfg, cache, ss_best_base, ss_best_smooth, w_best_base, w_best_smooth, previews_dir, plots_dir)
    _generate_all_plots(
        ss_records, w_records, ss_best_base, ss_best_smooth, w_best_base, w_best_smooth,
        ss_imp, w_imp, ablation_rows, plots_dir,
    )

    # Verify manifest hash unchanged
    val_hash_after = file_sha256(val_manifest_path)
    if val_hash_after != val_hash_before:
        raise RuntimeError("Validation manifest hash changed during tuning!")

    total_elapsed = time.monotonic() - t_start
    run_meta = {
        "schema": "dsp-tuning-ema-v2",
        "git_commit": _git_commit(),
        "validation_manifest": str(val_manifest_path),
        "validation_manifest_sha256_before": val_hash_before,
        "validation_manifest_sha256_after": val_hash_after,
        "n_validation_cases": n_val,
        "n_ss_configs": n_ss,
        "n_wiener_configs": n_w,
        "total_evaluations": (n_ss + n_w) * n_val,
        "total_failures": int(np.sum(ss_fail) + np.sum(w_fail)),
        "grid_wall_seconds": grid_elapsed,
        "total_wall_seconds": total_elapsed,
        "workers": workers,
        "chunk_size": chunk_size,
        "coordinator_peak_rss_mb": _peak_rss_mb(),
        "max_worker_peak_rss_mb": max_worker_rss,
        "test_usage": "none",
    }
    write_json(output_dir / "run_metadata.json", run_meta)

    # 6. Markdown report & frozen benchmark config v2
    log("[6/6] Writing tuning_report.md and frozen_benchmark_config_ema_v2.json...")
    _write_markdown_report(
        output_dir / "tuning_report.md", run_meta, eq_report, baseline_ver,
        ss_best_base, ss_best_smooth, ss_best_overall,
        w_best_base, w_best_smooth, w_best_overall,
        ss_records, w_records, artifacts_root,
    )
    frozen_path = artifacts_root / "frozen_benchmark_config_ema_v2.json"
    frozen_cfg = _write_frozen_config_v2(
        frozen_path, dataset_root, artifacts_root, output_dir,
        val_hash_before, ss_best_overall, w_best_overall,
    )
    log(f"DONE in {total_elapsed:.1f}s! SS best={ss_best_overall['mean_snr_improvement_db']:.3f} dB (ema={ss_best_overall['temporal_smoothing']}), Wiener best={w_best_overall['mean_snr_improvement_db']:.3f} dB (ema={w_best_overall['temporal_smoothing']})")
    return {
        "run_metadata": run_meta,
        "ss_best_overall": _strip(ss_best_overall),
        "ss_best_baseline": _strip(ss_best_base),
        "ss_best_smoothed": _strip(ss_best_smooth),
        "w_best_overall": _strip(w_best_overall),
        "w_best_baseline": _strip(w_best_base),
        "w_best_smoothed": _strip(w_best_smooth),
        "frozen_config_path": str(frozen_path),
    }


def _generate_previews(
    val_entries: list[dict[str, Any]],
    stft_cfg: STFTConfig,
    cache: BoundedAudioCache,
    ss_base: dict[str, Any],
    ss_sm: dict[str, Any],
    w_base: dict[str, Any],
    w_sm: dict[str, Any],
    previews_dir: Path,
    plots_dir: Path,
) -> None:
    """Select preview cases strictly by metadata (not scores) and export WAVs + plots."""
    targets = [
        ("AirConditioner", 5.0),
        ("Typing", 0.0),
        ("ShuttingDoor", 10.0),
        ("Babble", -5.0),
        ("NeighborSpeaking", 15.0),
    ]
    selected = []
    for cat, snr in targets:
        match = next(
            (e for e in val_entries if e["noise_category"] == cat and float(e["requested_snr_db"]) == snr),
            None,
        )
        if match is not None:
            selected.append(match)

    transform = _make_transform(stft_cfg)
    meta_rows = []
    for entry in selected:
        cid = entry["case_id"]
        cdir = previews_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        mixed = reconstruct_mixture(entry, cache)
        save_wav(cdir / "clean.wav", mixed.clean)
        save_wav(cdir / "noisy.wav", mixed.noisy)

        noisy_stft = stft(mixed.noisy, stft_cfg)
        noisy_pow = np.abs(noisy_stft.spectrum) ** 2

        est_ss_b = estimate_noise_power(noisy_stft, config=NoiseEstimationConfig(ss_base["low_energy_fraction"], MIN_VALID_FRAMES))
        g_ss_b = spectral_subtraction_gain(noisy_pow, est_ss_b.power, alpha=ss_base["alpha"], beta=ss_base["beta"])
        out_ss_b, _ = _reconstruct_with_ema(noisy_stft, g_ss_b, 0.0, transform)
        save_wav(cdir / "ss_no_ema.wav", out_ss_b)

        est_ss_s = estimate_noise_power(noisy_stft, config=NoiseEstimationConfig(ss_sm["low_energy_fraction"], MIN_VALID_FRAMES))
        g_ss_s_raw = spectral_subtraction_gain(noisy_pow, est_ss_s.power, alpha=ss_sm["alpha"], beta=ss_sm["beta"])
        out_ss_s, g_ss_s = _reconstruct_with_ema(noisy_stft, g_ss_s_raw, ss_sm["temporal_smoothing"], transform)
        save_wav(cdir / "ss_with_ema.wav", out_ss_s)

        est_w_b = estimate_noise_power(noisy_stft, config=NoiseEstimationConfig(w_base["low_energy_fraction"], MIN_VALID_FRAMES))
        g_w_b = wiener_gain(noisy_pow, est_w_b.power, gain_floor=w_base["gain_floor"])
        out_w_b, _ = _reconstruct_with_ema(noisy_stft, g_w_b, 0.0, transform)
        save_wav(cdir / "wiener_no_ema.wav", out_w_b)

        est_w_s = estimate_noise_power(noisy_stft, config=NoiseEstimationConfig(w_sm["low_energy_fraction"], MIN_VALID_FRAMES))
        g_w_s_raw = wiener_gain(noisy_pow, est_w_s.power, gain_floor=w_sm["gain_floor"])
        out_w_s, g_w_s = _reconstruct_with_ema(noisy_stft, g_w_s_raw, w_sm["temporal_smoothing"], transform)
        save_wav(cdir / "wiener_with_ema.wav", out_w_s)

        # Shared spectrogram/gain heatmap plot
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        specs = [
            ("Clean", np.log10(np.maximum(np.abs(stft(mixed.clean, stft_cfg).spectrum), 1e-6))),
            ("Noisy", np.log10(np.maximum(np.abs(noisy_stft.spectrum), 1e-6))),
            (f"SS (EMA=0.0)", np.log10(np.maximum(np.abs(stft(out_ss_b, stft_cfg).spectrum), 1e-6))),
            (f"SS (EMA={ss_sm['temporal_smoothing']})", np.log10(np.maximum(np.abs(stft(out_ss_s, stft_cfg).spectrum), 1e-6))),
        ]
        vmin = min(float(np.min(s)) for _, s in specs)
        vmax = max(float(np.max(s)) for _, s in specs)
        for ax, (title, sp) in zip(axes[0], specs):
            im = ax.imshow(sp, origin="lower", aspect="auto", cmap="magma", vmin=max(vmin, vmax - 6.0), vmax=vmax)
            ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="log10|STFT|")

        gains = [
            ("SS gain (EMA=0.0)", g_ss_b),
            (f"SS gain (EMA={ss_sm['temporal_smoothing']})", g_ss_s),
            ("Wiener gain (EMA=0.0)", g_w_b),
            (f"Wiener gain (EMA={w_sm['temporal_smoothing']})", g_w_s),
        ]
        for ax, (title, gm) in zip(axes[1], gains):
            im2 = ax.imshow(gm, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_title(title, fontsize=9)
        fig.colorbar(im2, ax=axes[1].tolist(), shrink=0.8, label="Gain")

        fig.suptitle(f"Preview {cid} — {entry['noise_category']} @ {entry['requested_snr_db']} dB (selected by metadata)")
        fig.savefig(plots_dir / f"preview_{cid}_diagnostics.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        meta_rows.append({"case_id": cid, "noise_category": entry["noise_category"], "snr_db": entry["requested_snr_db"]})
    write_json(previews_dir / "selected_previews.json", meta_rows)


def _generate_all_plots(
    ss_records: list[dict[str, Any]],
    w_records: list[dict[str, Any]],
    ss_base: dict[str, Any],
    ss_sm: dict[str, Any],
    w_base: dict[str, Any],
    w_sm: dict[str, Any],
    ss_imp: np.ndarray,
    w_imp: np.ndarray,
    ablation_rows: list[dict[str, Any]],
    plots_dir: Path,
) -> None:
    lams = list(TEMPORAL_SMOOTHING_VALUES)

    # 1. Controlled smoothing sensitivity (fixed old baseline params)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, label in (("spectral_subtraction", "SS (α=3.0, β=0.01, lef=0.3)"), ("wiener", "Wiener (gf=0.0, lef=0.3)")):
        ys = [next(r["mean_snr_improvement_db"] for r in ablation_rows if r["method_id"] == m and r["study_type"] == "controlled_sensitivity" and r["temporal_smoothing"] == l) for l in lams]
        ax.plot(lams, ys, marker="o", label=label)
    ax.set_title("Controlled Smoothing Sensitivity (Other Params Fixed at Old Baseline)")
    ax.set_xlabel("temporal_smoothing (λ)")
    ax.set_ylabel("Mean Val ΔSNR (dB)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "controlled_smoothing_sensitivity.png", dpi=150)
    plt.close(fig)

    # 2. Optimized performance envelope (re-optimizing other params at each λ)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, label in (("spectral_subtraction", "Spectral Subtraction (best per λ)"), ("wiener", "Wiener (best per λ)")):
        ys = [next(r["mean_snr_improvement_db"] for r in ablation_rows if r["method_id"] == m and r["study_type"] == "optimized_envelope" and r["temporal_smoothing"] == l) for l in lams]
        ax.plot(lams, ys, marker="s", label=label)
    ax.set_title("Optimized Envelope (Other Hyperparams Re-Optimized per λ)")
    ax.set_xlabel("temporal_smoothing (λ)")
    ax.set_ylabel("Best Mean Val ΔSNR (dB)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "optimized_smoothing_envelope.png", dpi=150)
    plt.close(fig)

    # 3 & 4. SS and Wiener baseline vs smoothed comparison bars
    for fname, title, base_r, sm_r in (
        ("ss_baseline_vs_smoothed.png", "Spectral Subtraction: Best Baseline vs Best Smoothed", ss_base, ss_sm),
        ("wiener_baseline_vs_smoothed.png", "Wiener: Best Baseline vs Best Smoothed", w_base, w_sm),
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = [f"Baseline\n(EMA=0.0)", f"Best Smoothed\n(EMA={sm_r['temporal_smoothing']})"]
        vals = [base_r["mean_snr_improvement_db"], sm_r["mean_snr_improvement_db"]]
        bars = ax.bar(labels, vals, color=["#4a5568", "#2b6cb0"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f} dB", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("Mean Val ΔSNR (dB)")
        fig.tight_layout()
        fig.savefig(plots_dir / fname, dpi=150)
        plt.close(fig)

    # 5. By noise category
    cats = sorted(ss_base["by_noise_category"].keys())
    x = np.arange(len(cats))
    w = 0.2
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 1.5 * w, [ss_base["by_noise_category"][c] for c in cats], w, label="SS EMA=0")
    ax.bar(x - 0.5 * w, [ss_sm["by_noise_category"][c] for c in cats], w, label=f"SS EMA={ss_sm['temporal_smoothing']}")
    ax.bar(x + 0.5 * w, [w_base["by_noise_category"][c] for c in cats], w, label="Wiener EMA=0")
    ax.bar(x + 1.5 * w, [w_sm["by_noise_category"][c] for c in cats], w, label=f"Wiener EMA={w_sm['temporal_smoothing']}")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Mean Val ΔSNR (dB)")
    ax.set_title("Validation Mean ΔSNR by Noise Category")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "by_noise_category.png", dpi=150)
    plt.close(fig)

    # 6. By input SNR
    snrs = sorted(ss_base["by_input_snr_db"].keys(), key=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    snrs_f = [float(s) for s in snrs]
    ax.plot(snrs_f, [ss_base["by_input_snr_db"][s] for s in snrs], marker="o", label="SS EMA=0")
    ax.plot(snrs_f, [ss_sm["by_input_snr_db"][s] for s in snrs], marker="s", label=f"SS EMA={ss_sm['temporal_smoothing']}")
    ax.plot(snrs_f, [w_base["by_input_snr_db"][s] for s in snrs], marker="^", label="Wiener EMA=0")
    ax.plot(snrs_f, [w_sm["by_input_snr_db"][s] for s in snrs], marker="v", label=f"Wiener EMA={w_sm['temporal_smoothing']}")
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Mean Val ΔSNR (dB)")
    ax.set_title("Validation Mean ΔSNR by Input SNR")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "by_input_snr.png", dpi=150)
    plt.close(fig)

    # 7. Per-case ΔSNR distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(ss_imp[ss_base["_idx"]], bins=50, alpha=0.5, label="SS EMA=0")
    axes[0].hist(ss_imp[ss_sm["_idx"]], bins=50, alpha=0.5, label=f"SS EMA={ss_sm['temporal_smoothing']}")
    axes[0].set_title("SS Per-Case ΔSNR Distribution")
    axes[0].set_xlabel("ΔSNR (dB)")
    axes[0].legend(fontsize=8)
    axes[1].hist(w_imp[w_base["_idx"]], bins=50, alpha=0.5, label="Wiener EMA=0")
    axes[1].hist(w_imp[w_sm["_idx"]], bins=50, alpha=0.5, label=f"Wiener EMA={w_sm['temporal_smoothing']}")
    axes[1].set_title("Wiener Per-Case ΔSNR Distribution")
    axes[1].set_xlabel("ΔSNR (dB)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "per_case_dsnr_distribution.png", dpi=150)
    plt.close(fig)

    # 8. Gain variation diagnostics vs EMA (controlled baseline params)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for m, label in (("spectral_subtraction", "SS (old baseline)"), ("wiener", "Wiener (old baseline)")):
        dgs = [next(r["mean_dg"] for r in ablation_rows if r["method_id"] == m and r["study_type"] == "controlled_sensitivity" and r["temporal_smoothing"] == l) for l in lams]
        zs = [next(r["mean_exact_zero_prop"] for r in ablation_rows if r["method_id"] == m and r["study_type"] == "controlled_sensitivity" and r["temporal_smoothing"] == l) for l in lams]
        nzs = [next(r["mean_near_zero_prop"] for r in ablation_rows if r["method_id"] == m and r["study_type"] == "controlled_sensitivity" and r["temporal_smoothing"] == l) for l in lams]
        axes[0].plot(lams, dgs, marker="o", label=label)
        axes[1].plot(lams, zs, marker="o", label=label)
        axes[2].plot(lams, nzs, marker="o", label=label)
    axes[0].set_title("Mean Temporal Gain Variation D_G")
    axes[1].set_title("Exact-Zero Gain Proportion")
    axes[2].set_title(f"Near-Zero Gain Proportion (< {NEAR_ZERO_THRESHOLD})")
    for ax in axes:
        ax.set_xlabel("temporal_smoothing (λ)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "gain_variation_diagnostics.png", dpi=150)
    plt.close(fig)

    # 9. Hyperparameter interaction heatmaps at best EMA
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    best_ss_lef = ss_records[0]["low_energy_fraction"]
    best_ss_lam = ss_records[0]["temporal_smoothing"]
    mat_ss = np.zeros((len(SS_ALPHAS), len(SS_BETAS)))
    for i, a in enumerate(SS_ALPHAS):
        for j, b in enumerate(SS_BETAS):
            rec = next(r for r in ss_records if r["alpha"] == a and r["beta"] == b and r["low_energy_fraction"] == best_ss_lef and r["temporal_smoothing"] == best_ss_lam)
            mat_ss[i, j] = rec["mean_snr_improvement_db"]
    im1 = axes[0].imshow(mat_ss, aspect="auto", cmap="viridis")
    axes[0].set_xticks(range(len(SS_BETAS)))
    axes[0].set_xticklabels([str(b) for b in SS_BETAS])
    axes[0].set_yticks(range(len(SS_ALPHAS)))
    axes[0].set_yticklabels([str(a) for a in SS_ALPHAS])
    axes[0].set_xlabel("beta")
    axes[0].set_ylabel("alpha")
    axes[0].set_title(f"SS α × β (lef={best_ss_lef}, EMA={best_ss_lam})")
    fig.colorbar(im1, ax=axes[0], label="Mean ΔSNR (dB)")

    best_w_lam = w_records[0]["temporal_smoothing"]
    mat_w = np.zeros((len(WIENER_FLOORS), len(LOW_ENERGY_FRACTIONS)))
    for i, gf in enumerate(WIENER_FLOORS):
        for j, lef in enumerate(LOW_ENERGY_FRACTIONS):
            rec = next(r for r in w_records if r["gain_floor"] == gf and r["low_energy_fraction"] == lef and r["temporal_smoothing"] == best_w_lam)
            mat_w[i, j] = rec["mean_snr_improvement_db"]
    im2 = axes[1].imshow(mat_w, aspect="auto", cmap="viridis")
    axes[1].set_xticks(range(len(LOW_ENERGY_FRACTIONS)))
    axes[1].set_xticklabels([str(l) for l in LOW_ENERGY_FRACTIONS])
    axes[1].set_yticks(range(len(WIENER_FLOORS)))
    axes[1].set_yticklabels([f"{gf:.3f}" for gf in WIENER_FLOORS])
    axes[1].set_xlabel("low_energy_fraction")
    axes[1].set_ylabel("gain_floor")
    axes[1].set_title(f"Wiener gf × lef (EMA={best_w_lam})")
    fig.colorbar(im2, ax=axes[1], label="Mean ΔSNR (dB)")
    fig.tight_layout()
    fig.savefig(plots_dir / "hyperparameter_heatmaps.png", dpi=150)
    plt.close(fig)


def _write_markdown_report(
    path: Path,
    run_meta: dict[str, Any],
    eq_report: dict[str, Any],
    baseline_ver: dict[str, Any],
    ss_base: dict[str, Any],
    ss_sm: dict[str, Any],
    ss_all: dict[str, Any],
    w_base: dict[str, Any],
    w_sm: dict[str, Any],
    w_all: dict[str, Any],
    ss_records: list[dict[str, Any]],
    w_records: list[dict[str, Any]],
    artifacts_root: Path,
) -> None:
    mag = json.loads((artifacts_root / "magnitude" / "validation_results.json").read_text(encoding="utf-8"))
    cplx = json.loads((artifacts_root / "complex" / "validation_results.json").read_text(encoding="utf-8"))
    lines = [
        "# Joint DSP Hyperparameter Tuning with EMA Temporal Gain Smoothing (v2)",
        "",
        f"- Git commit: `{run_meta['git_commit']}`",
        f"- Validation manifest: `{run_meta['validation_manifest']}` (`{run_meta['n_validation_cases']}` mixtures)",
        f"- Validation SHA-256 (verified unchanged): `{run_meta['validation_manifest_sha256_before']}`",
        f"- Total configs: **{run_meta['n_ss_configs']} SS + {run_meta['n_wiener_configs']} Wiener = {run_meta['n_ss_configs']+run_meta['n_wiener_configs']}**",
        f"- Total evaluations: **{run_meta['total_evaluations']:,}** (failures: `{run_meta['total_failures']}`)",
        f"- Grid wall-clock time: **{run_meta['grid_wall_seconds']:.1f} s** | Total: **{run_meta['total_wall_seconds']:.1f} s**",
        f"- Peak RSS: coordinator `{run_meta['coordinator_peak_rss_mb']:.1f} MB`, worker max `{run_meta['max_worker_peak_rss_mb']:.1f} MB`",
        f"- Numerical equivalence: passed=`{eq_report['passed']}`, max_abs=`{eq_report['max_abs_waveform_diff']:.2e}`, max_rms=`{eq_report['max_rms_waveform_diff']:.2e}`, max_snr=`{eq_report['max_snr_metric_diff_db']:.2e} dB` ({eq_report['n_combinations_checked']} checks)",
        "",
        "## Ablation Summary",
        "| Method | Best w/o EMA (ΔSNR) | Best w/ EMA (ΔSNR) | Best Overall (ΔSNR) | Δ Mean (Smoothed - Base) | Δ Neg Rate |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Spectral Subtraction | +{ss_base['mean_snr_improvement_db']:.3f} dB (ema=0.0) | +{ss_sm['mean_snr_improvement_db']:.3f} dB (ema={ss_sm['temporal_smoothing']}) | +{ss_all['mean_snr_improvement_db']:.3f} dB (ema={ss_all['temporal_smoothing']}) | {ss_sm['mean_snr_improvement_db']-ss_base['mean_snr_improvement_db']:+.3f} dB | {(ss_sm['negative_improvement_rate']-ss_base['negative_improvement_rate'])*100:+.2f}% |",
        f"| Wiener Filtering | +{w_base['mean_snr_improvement_db']:.3f} dB (ema=0.0) | +{w_sm['mean_snr_improvement_db']:.3f} dB (ema={w_sm['temporal_smoothing']}) | +{w_all['mean_snr_improvement_db']:.3f} dB (ema={w_all['temporal_smoothing']}) | {w_sm['mean_snr_improvement_db']-w_base['mean_snr_improvement_db']:+.3f} dB | {(w_sm['negative_improvement_rate']-w_base['negative_improvement_rate'])*100:+.2f}% |",
        "",
        "## Comparison of Four Methods on Validation (Model-Selection Results, NOT Test)",
        "| Method | Mean Input SNR | Mean Output SNR | Mean ΔSNR | Std | Neg Rate |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Spectral Subtraction (best overall) | {ss_all['mean_input_snr_db']:.3f} dB | {ss_all['mean_output_snr_db']:.3f} dB | +{ss_all['mean_snr_improvement_db']:.3f} dB | {ss_all['std_snr_improvement_db']:.3f} | {ss_all['negative_improvement_rate']*100:.2f}% |",
        f"| Wiener Filtering (best overall) | {w_all['mean_input_snr_db']:.3f} dB | {w_all['mean_output_snr_db']:.3f} dB | +{w_all['mean_snr_improvement_db']:.3f} dB | {w_all['std_snr_improvement_db']:.3f} | {w_all['negative_improvement_rate']*100:.2f}% |",
        f"| Neural Magnitude Masking (ep {mag['best_epoch']}) | {mag['best_validation']['validation_mean_input_snr']:.3f} dB | {mag['best_validation']['validation_mean_output_snr']:.3f} dB | +{mag['best_validation']['validation_mean_snr_improvement']:.3f} dB | {mag['best_validation']['validation_std_snr_improvement']:.3f} | {mag['best_validation']['negative_improvement_rate']*100:.2f}% |",
        f"| Neural Complex Masking (ep {cplx['best_epoch']}) | {cplx['best_validation']['validation_mean_input_snr']:.3f} dB | {cplx['best_validation']['validation_mean_output_snr']:.3f} dB | +{cplx['best_validation']['validation_mean_snr_improvement']:.3f} dB | {cplx['best_validation']['validation_std_snr_improvement']:.3f} | {cplx['best_validation']['negative_improvement_rate']*100:.2f}% |",
        "",
        "## Top 10 Spectral Subtraction Configurations",
        "| α | β | lef | EMA | Mean ΔSNR | Std | Neg Rate | D_G |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ss_records[:10]:
        lines.append(
            f"| {r['alpha']} | {r['beta']} | {r['low_energy_fraction']} | {r['temporal_smoothing']} | "
            f"{r['mean_snr_improvement_db']:.3f} | {r['std_snr_improvement_db']:.3f} | "
            f"{r['negative_improvement_rate']*100:.2f}% | {r['mean_gain_temporal_variation_dg']:.5f} |"
        )
    lines.extend([
        "",
        "## Top 10 Wiener Configurations",
        "| gain_floor | lef | EMA | Mean ΔSNR | Std | Neg Rate | D_G |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in w_records[:10]:
        lines.append(
            f"| {r['gain_floor']:.6f} | {r['low_energy_fraction']} | {r['temporal_smoothing']} | "
            f"{r['mean_snr_improvement_db']:.3f} | {r['std_snr_improvement_db']:.3f} | "
            f"{r['negative_improvement_rate']*100:.2f}% | {r['mean_gain_temporal_variation_dg']:.5f} |"
        )
    lines.extend([
        "",
        "## Notes & Scientific Limitations",
        "- Gain variation (`D_G`) and zero/near-zero proportions are diagnostics only, NOT perceptual musical-noise metrics.",
        "- Validation mixtures share underlying speech/noise sources; do not claim statistical significance from mixture count alone.",
        "- One test case was manually inspected prior to adding EMA; therefore the existing test set should not be described as completely unseen during EMA development.",
        "- No final test benchmark was executed in this task.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_frozen_config_v2(
    output_path: Path,
    dataset_root: Path,
    artifacts_root: Path,
    tuning_dir: Path,
    val_hash: str,
    ss_best: dict[str, Any],
    w_best: dict[str, Any],
) -> dict[str, Any]:
    test_manifest = dataset_root / "manifests" / "test_manifest.jsonl"
    mag_res = json.loads((artifacts_root / "magnitude" / "validation_results.json").read_text(encoding="utf-8"))
    cplx_res = json.loads((artifacts_root / "complex" / "validation_results.json").read_text(encoding="utf-8"))
    cfg = {
        "schema": "frozen-benchmark-config-v2",
        "benchmark_executed": False,
        "git_commit": _git_commit(),
        "dataset_root": str(dataset_root.resolve()),
        "validation_manifest_path": str((dataset_root / "manifests" / "validation_manifest.jsonl").resolve()),
        "validation_manifest_sha256": val_hash,
        "test_dataset_path": str((dataset_root / "test").resolve()),
        "test_manifest_path": str(test_manifest.resolve()),
        "test_manifest_sha256": file_sha256(test_manifest),
        "dsp_tuning_artifacts_dir": str(tuning_dir.resolve()),
        "stft_configuration": STFTConfig().to_dict(),
        "noise_estimation_configuration": {
            "mode": "automatic",
            "min_valid_frames": MIN_VALID_FRAMES,
        },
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
                "alpha": ss_best["alpha"],
                "beta": ss_best["beta"],
                "low_energy_fraction": ss_best["low_energy_fraction"],
                "min_valid_frames": ss_best["min_valid_frames"],
                "temporal_smoothing": ss_best["temporal_smoothing"],
                "validation_mean_snr_improvement_db": ss_best["mean_snr_improvement_db"],
            },
            "wiener": {
                "noise_estimation_mode": "automatic",
                "gain_floor": w_best["gain_floor"],
                "low_energy_fraction": w_best["low_energy_fraction"],
                "min_valid_frames": w_best["min_valid_frames"],
                "temporal_smoothing": w_best["temporal_smoothing"],
                "validation_mean_snr_improvement_db": w_best["mean_snr_improvement_db"],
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
        "protocol_notes": [
            "One test case was manually inspected prior to adding EMA temporal smoothing; keep test set frozen and disclose in final report.",
        ],
    }
    write_json(output_path, cfg)
    return cfg
