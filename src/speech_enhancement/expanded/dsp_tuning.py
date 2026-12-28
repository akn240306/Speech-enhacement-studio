"""Grid search tuning for Spectral Subtraction and Wiener on validation.

Uses Automatic Noise Estimation only (never ground-truth noise).
Reuses validation mixtures, caches STFT per recording, and caches noise power
estimates per low_energy_fraction. Verifies numerical equivalence against
production SpectralSubtractionDenoiser and WienerDenoiser.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
import csv
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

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
from ..transforms.stft import STFTConfig, istft, stft
from .mixing import BoundedAudioCache, reconstruct_mixture


SS_ALPHAS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
SS_BETAS: tuple[float, ...] = (0.001, 0.01, 0.02, 0.05)
WIENER_FLOORS: tuple[float, ...] = (0.0, 0.05, 0.1, math.sqrt(0.02), 0.2)
LOW_ENERGY_FRACTIONS: tuple[float, ...] = (0.1, 0.2, 0.3)
MIN_VALID_FRAMES = 5
WAVEFORM_ATOL = 1e-6
METRIC_ATOL_DB = 1e-6


def _reconstruct_gain(noisy_stft, gain, smoothing):
    if smoothing:
        gain = temporal_gain_smoothing(gain, smoothing)
    return istft(noisy_stft, spectrum=gain * noisy_stft.spectrum)


def _verify_outputs(mixed, optimized, production) -> float:
    difference = float(np.max(np.abs(optimized.samples - production.samples)))
    if difference > WAVEFORM_ATOL:
        raise ValueError(f"Optimized DSP tuning path diverges from production: max_diff={difference}")
    fast = evaluate_enhancement(mixed.clean, mixed.noisy, optimized)
    slow = evaluate_enhancement(mixed.clean, mixed.noisy, production)
    for name in ("input_snr_db", "output_snr_db", "snr_improvement_db"):
        a, b = fast[name], slow[name]
        if (a.status != b.status or (a.status == "finite"
                                     and not math.isclose(a.value, b.value, rel_tol=0, abs_tol=METRIC_ATOL_DB))):
            raise ValueError(f"Optimized DSP tuning metric {name} diverges from production.")
    return difference


def verify_dsp_tuning_equivalence(
    val_entries: list[dict[str, Any]],
    stft_cfg: STFTConfig,
    cache: BoundedAudioCache,
    n_cases: int = 5,
    *,
    temporal_smoothing_values: Sequence[float] = (0.0,),
) -> float:
    """Check waveform (1e-6) and SNR (1e-6 dB) against production."""
    coefficients = tuple(map(validate_temporal_smoothing, temporal_smoothing_values))
    max_diff = 0.0
    sample_entries = val_entries[:n_cases]
    for entry in sample_entries:
        mixed = reconstruct_mixture(entry, cache)
        noisy_stft = stft(mixed.noisy, stft_cfg)
        noisy_power = np.abs(noisy_stft.spectrum) ** 2
        for lef in LOW_ENERGY_FRACTIONS:
            ne_cfg = NoiseEstimationConfig(low_energy_fraction=lef, min_valid_frames=MIN_VALID_FRAMES)
            est = estimate_noise_power(noisy_stft, config=ne_cfg)

            for alpha, beta in ((0.5, 0.001), (1.5, 0.02)):
                gain = spectral_subtraction_gain(noisy_power, est.power, alpha=alpha, beta=beta)
                for coefficient in coefficients:
                    optimized = _reconstruct_gain(noisy_stft, gain, coefficient)
                    production = SpectralSubtractionDenoiser(SpectralSubtractionConfig(
                        stft=stft_cfg, noise=ne_cfg, alpha=alpha, beta=beta,
                        temporal_smoothing=coefficient,
                    )).enhance(mixed.noisy).audio
                    max_diff = max(max_diff, _verify_outputs(mixed, optimized, production))
            for floor in (0.0, 0.1):
                gain = wiener_gain(noisy_power, est.power, gain_floor=floor)
                for coefficient in coefficients:
                    optimized = _reconstruct_gain(noisy_stft, gain, coefficient)
                    production = WienerDenoiser(WienerConfig(
                        stft=stft_cfg, noise=ne_cfg, gain_floor=floor,
                        temporal_smoothing=coefficient,
                    )).enhance(mixed.noisy).audio
                    max_diff = max(max_diff, _verify_outputs(mixed, optimized, production))
    return max_diff


def _summarize_stats(
    in_snrs: list[float],
    out_snrs: list[float],
    imp_snrs: list[float],
    n_total: int,
    n_failures: int,
    by_cat: dict[str, list[float]],
    by_snr: dict[float, list[float]],
) -> dict[str, Any]:
    arr = np.asarray(imp_snrs, dtype=np.float64)
    return {
        "n_total": n_total,
        "n_finite": len(imp_snrs),
        "n_failures": n_failures,
        "mean_input_snr_db": float(np.mean(in_snrs)),
        "mean_output_snr_db": float(np.mean(out_snrs)),
        "mean_snr_improvement_db": float(np.mean(arr)),
        "std_snr_improvement_db": float(np.std(arr)),
        "median_snr_improvement_db": float(np.median(arr)),
        "negative_improvement_count": int(np.sum(arr < 0.0)),
        "negative_improvement_rate": float(np.mean(arr < 0.0)),
        "by_noise_category": {k: float(np.mean(v)) for k, v in sorted(by_cat.items())},
        "by_input_snr_db": {str(k): float(np.mean(v)) for k, v in sorted(by_snr.items())},
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_dsp_grid_search(
    val_manifest_path: Path,
    output_dir: Path,
    *,
    stft_cfg: STFTConfig | None = None,
    log: Callable[[str], None] = print,
    max_val_records: int | None = None,
    temporal_smoothing_values: Sequence[float] = (0.0,),
) -> dict[str, Any]:
    """Run 60 subtraction and 15 Wiener configurations per EMA coefficient."""
    coefficients = tuple(map(validate_temporal_smoothing, temporal_smoothing_values))
    if not coefficients or len(set(coefficients)) != len(coefficients):
        raise ValueError("temporal_smoothing_values must contain unique coefficients.")
    stft_cfg = STFTConfig() if stft_cfg is None else stft_cfg
    output_dir.mkdir(parents=True, exist_ok=True)

    val_entries = read_jsonl(val_manifest_path)
    if any(e.get("split") != "validation" for e in val_entries):
        raise ValueError("DSP tuning must use validation manifest only!")
    if max_val_records is not None:
        val_entries = val_entries[:max_val_records]

    cache = BoundedAudioCache(max_bytes=128 * 1024 * 1024)
    t0 = time.monotonic()

    log(f"[DSP tuning] Verifying numerical equivalence against production denoisers...")
    max_eq_diff = verify_dsp_tuning_equivalence(
        val_entries, stft_cfg, cache, n_cases=min(5, len(val_entries)),
        temporal_smoothing_values=coefficients,
    )
    log(f"[DSP tuning] Equivalence verified: max |diff| = {max_eq_diff:.2e}")

    ss_keys = [(a, b, lef, c) for lef in LOW_ENERGY_FRACTIONS
               for a in SS_ALPHAS for b in SS_BETAS for c in coefficients]
    w_keys = [(gf, lef, c) for lef in LOW_ENERGY_FRACTIONS for gf in WIENER_FLOORS for c in coefficients]

    # Accumulators per config
    ss_in = {k: [] for k in ss_keys}
    ss_out = {k: [] for k in ss_keys}
    ss_imp = {k: [] for k in ss_keys}
    ss_fail = dict.fromkeys(ss_keys, 0)
    ss_cat = {k: defaultdict(list) for k in ss_keys}
    ss_snr = {k: defaultdict(list) for k in ss_keys}

    w_in = {k: [] for k in w_keys}
    w_out = {k: [] for k in w_keys}
    w_imp = {k: [] for k in w_keys}
    w_fail = dict.fromkeys(w_keys, 0)
    w_cat = {k: defaultdict(list) for k in w_keys}
    w_snr = {k: defaultdict(list) for k in w_keys}

    log(f"[DSP tuning] Evaluating {len(ss_keys)} SS + {len(w_keys)} Wiener configs on {len(val_entries)} validation mixtures...")
    t_loop = time.monotonic()
    for idx, entry in enumerate(val_entries, start=1):
        mixed = reconstruct_mixture(entry, cache)
        cat = str(entry["noise_category"])
        req_snr = float(entry["requested_snr_db"])
        noisy_stft = stft(mixed.noisy, stft_cfg)
        noisy_power = np.abs(noisy_stft.spectrum) ** 2

        for lef in LOW_ENERGY_FRACTIONS:
            ne_cfg = NoiseEstimationConfig(low_energy_fraction=lef, min_valid_frames=MIN_VALID_FRAMES)
            est = estimate_noise_power(noisy_stft, config=ne_cfg)

            # All 20 Spectral Subtraction configs sharing this noise estimate
            for a in SS_ALPHAS:
                for b in SS_BETAS:
                    try:
                        gain = spectral_subtraction_gain(noisy_power, est.power, alpha=a, beta=b)
                    except (ValueError, FloatingPointError):
                        for c in coefficients:
                            ss_fail[(a, b, lef, c)] += 1
                        continue
                    for c in coefficients:
                        key = (a, b, lef, c)
                        try:
                            enhanced = _reconstruct_gain(noisy_stft, gain, c)
                            m = evaluate_enhancement(mixed.clean, mixed.noisy, enhanced)
                            if m["snr_improvement_db"].status == "finite":
                                ss_in[key].append(float(m["input_snr_db"].value))
                                ss_out[key].append(float(m["output_snr_db"].value))
                                val = float(m["snr_improvement_db"].value)
                                ss_imp[key].append(val)
                                ss_cat[key][cat].append(val)
                                ss_snr[key][req_snr].append(val)
                            else:
                                ss_fail[key] += 1
                        except Exception:
                            ss_fail[key] += 1

            # Reuse the original gain across the coefficients.
            for gf in WIENER_FLOORS:
                try:
                    gain = wiener_gain(noisy_power, est.power, gain_floor=gf)
                except (ValueError, FloatingPointError):
                    for c in coefficients:
                        w_fail[(gf, lef, c)] += 1
                    continue
                for c in coefficients:
                    key = (gf, lef, c)
                    try:
                        enhanced = _reconstruct_gain(noisy_stft, gain, c)
                        m = evaluate_enhancement(mixed.clean, mixed.noisy, enhanced)
                        if m["snr_improvement_db"].status == "finite":
                            w_in[key].append(float(m["input_snr_db"].value))
                            w_out[key].append(float(m["output_snr_db"].value))
                            val = float(m["snr_improvement_db"].value)
                            w_imp[key].append(val)
                            w_cat[key][cat].append(val)
                            w_snr[key][req_snr].append(val)
                        else:
                            w_fail[key] += 1
                    except Exception:
                        w_fail[key] += 1

        if idx % 200 == 0 or idx == len(val_entries):
            log(f"  [DSP tuning] {idx}/{len(val_entries)} recordings ({time.monotonic() - t_loop:.1f}s)")

    elapsed = time.monotonic() - t0
    n_total = len(val_entries)

    # Summarize Spectral Subtraction grid
    ss_records: list[dict[str, Any]] = []
    for k in ss_keys:
        a, b, lef, c = k
        stats = _summarize_stats(ss_in[k], ss_out[k], ss_imp[k], n_total, ss_fail[k], ss_cat[k], ss_snr[k])
        ss_records.append({"alpha": a, "beta": b, "low_energy_fraction": lef,
                           "min_valid_frames": MIN_VALID_FRAMES, "temporal_smoothing": c, **stats})
    ss_records.sort(key=lambda r: (r["n_failures"] == 0, r["mean_snr_improvement_db"]), reverse=True)
    best_ss = ss_records[0]

    # Summarize Wiener grid
    w_records: list[dict[str, Any]] = []
    for k in w_keys:
        gf, lef, c = k
        stats = _summarize_stats(w_in[k], w_out[k], w_imp[k], n_total, w_fail[k], w_cat[k], w_snr[k])
        w_records.append({"gain_floor": gf, "low_energy_fraction": lef,
                          "min_valid_frames": MIN_VALID_FRAMES, "temporal_smoothing": c, **stats})
    w_records.sort(key=lambda r: (r["n_failures"] == 0, r["mean_snr_improvement_db"]), reverse=True)
    best_w = w_records[0]

    base_cols = [
        "min_valid_frames", "temporal_smoothing", "n_total", "n_finite", "n_failures",
        "mean_input_snr_db", "mean_output_snr_db", "mean_snr_improvement_db",
        "std_snr_improvement_db", "median_snr_improvement_db",
        "negative_improvement_count", "negative_improvement_rate",
    ]
    _write_csv(
        output_dir / "spectral_subtraction_grid.csv",
        ["alpha", "beta", "low_energy_fraction", *base_cols],
        [{k: r[k] for k in ["alpha", "beta", "low_energy_fraction", *base_cols]} for r in ss_records],
    )
    _write_csv(
        output_dir / "wiener_grid.csv",
        ["gain_floor", "low_energy_fraction", *base_cols],
        [{k: r[k] for k in ["gain_floor", "low_energy_fraction", *base_cols]} for r in w_records],
    )

    val_hash = file_sha256(val_manifest_path)
    write_json(output_dir / "best_spectral_subtraction.json", {
        "method_id": "spectral_subtraction",
        "validation_manifest": str(val_manifest_path),
        "validation_manifest_sha256": val_hash,
        "noise_estimation_mode": "automatic",
        "n_configs_evaluated": len(ss_records),
        "equivalence_max_abs_diff": max_eq_diff,
        "tuning_duration_seconds": elapsed,
        "best_config": best_ss,
    })
    write_json(output_dir / "best_wiener.json", {
        "method_id": "wiener",
        "validation_manifest": str(val_manifest_path),
        "validation_manifest_sha256": val_hash,
        "noise_estimation_mode": "automatic",
        "n_configs_evaluated": len(w_records),
        "equivalence_max_abs_diff": max_eq_diff,
        "tuning_duration_seconds": elapsed,
        "best_config": best_w,
    })

    # Markdown report
    lines = [
        "# DSP Hyperparameter Tuning Report",
        "",
        f"- Validation manifest: `{val_manifest_path}` ({n_total} mixtures)",
        "- Noise estimation mode: **Automatic** (`min_valid_frames=5`)",
        f"- Numerical equivalence check vs production denoisers: max |diff| = `{max_eq_diff:.2e}`",
        f"- Total tuning duration: **{elapsed:.2f} s**",
        "",
        f"## Best Spectral Subtraction ({len(ss_records)} configurations evaluated)",
        f"- `alpha = {best_ss['alpha']}`",
        f"- `beta = {best_ss['beta']}`",
        f"- `low_energy_fraction = {best_ss['low_energy_fraction']}`",
        f"- `temporal_smoothing = {best_ss['temporal_smoothing']}`",
        f"- Mean Input SNR: **{best_ss['mean_input_snr_db']:.3f} dB**",
        f"- Mean Output SNR: **{best_ss['mean_output_snr_db']:.3f} dB**",
        f"- Mean SNR Improvement: **{best_ss['mean_snr_improvement_db']:.3f} dB** (std={best_ss['std_snr_improvement_db']:.3f}, median={best_ss['median_snr_improvement_db']:.3f})",
        f"- Negative Improvement: {best_ss['negative_improvement_count']} / {best_ss['n_finite']} ({best_ss['negative_improvement_rate']*100:.2f}%)",
        f"- Failures: {best_ss['n_failures']}",
        "",
        f"## Best Wiener Filtering ({len(w_records)} configurations evaluated)",
        f"- `gain_floor = {best_w['gain_floor']:.6f}`",
        f"- `low_energy_fraction = {best_w['low_energy_fraction']}`",
        f"- `temporal_smoothing = {best_w['temporal_smoothing']}`",
        f"- Mean Input SNR: **{best_w['mean_input_snr_db']:.3f} dB**",
        f"- Mean Output SNR: **{best_w['mean_output_snr_db']:.3f} dB**",
        f"- Mean SNR Improvement: **{best_w['mean_snr_improvement_db']:.3f} dB** (std={best_w['std_snr_improvement_db']:.3f}, median={best_w['median_snr_improvement_db']:.3f})",
        f"- Negative Improvement: {best_w['negative_improvement_count']} / {best_w['n_finite']} ({best_w['negative_improvement_rate']*100:.2f}%)",
        f"- Failures: {best_w['n_failures']}",
        "",
        "## Top 5 Spectral Subtraction Configurations",
        "| alpha | beta | low_energy_fraction | EMA | Mean dSNR (dB) | Std | Median | Neg Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ss_records[:5]:
        lines.append(
            f"| {r['alpha']} | {r['beta']} | {r['low_energy_fraction']} | {r['temporal_smoothing']} | "
            f"{r['mean_snr_improvement_db']:.3f} | {r['std_snr_improvement_db']:.3f} | "
            f"{r['median_snr_improvement_db']:.3f} | {r['negative_improvement_rate']*100:.2f}% |"
        )
    lines.extend([
        "",
        "## Top 5 Wiener Configurations",
        "| gain_floor | low_energy_fraction | EMA | Mean dSNR (dB) | Std | Median | Neg Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in w_records[:5]:
        lines.append(
            f"| {r['gain_floor']:.6f} | {r['low_energy_fraction']} | {r['temporal_smoothing']} | "
            f"{r['mean_snr_improvement_db']:.3f} | {r['std_snr_improvement_db']:.3f} | "
            f"{r['median_snr_improvement_db']:.3f} | {r['negative_improvement_rate']*100:.2f}% |"
        )
    (output_dir / "tuning_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "best_spectral_subtraction": best_ss,
        "best_wiener": best_w,
        "n_ss_configs": len(ss_records),
        "n_wiener_configs": len(w_records),
        "equivalence_max_abs_diff": max_eq_diff,
        "tuning_duration_seconds": elapsed,
    }
