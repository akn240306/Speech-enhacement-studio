"""Memory-bounded on-the-fly CPU training for Magnitude and Complex Masking.

Preserves exact model architectures, features, training objectives, and checkpoint
schemas for 100% compatibility with existing loaders, registry, and GUI.
Selects best checkpoint by Mean Validation Waveform SNR Improvement.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Literal

import numpy as np
import torch
from torch.nn import functional as F

from ..data.archive import file_sha256
from ..data.pipeline import read_jsonl, write_json
from ..evaluation.metrics import evaluate_enhancement
from ..ml.checkpoint import load_checkpoint as load_mag_checkpoint, save_checkpoint as save_mag_checkpoint
from ..ml.config import FeatureConfig, ModelConfig
from ..ml.features import FeatureNormalizer, context_windows, ideal_ratio_mask, log_magnitude
from ..ml.model import TinyMaskMLP
from ..ml_complex.checkpoint import load_checkpoint as load_cplx_checkpoint, save_checkpoint as save_cplx_checkpoint
from ..ml_complex.config import FEATURES as CPLX_FEATURES, FEATURE_WIDTH as CPLX_FEATURE_WIDTH, N_BINS as CPLX_N_BINS
from ..ml_complex.features import complex_features
from ..ml_complex.losses import complex_spectrum_mse, masked_spectrum
from ..ml_complex.model import ComplexMaskMLP
from ..transforms.stft import istft, stft
from .mixing import BoundedAudioCache, reconstruct_mixture


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux getrusage)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass(frozen=True)
class ExpandedTrainConfig:
    model_kind: Literal["magnitude", "complex"]
    train_manifest: Path
    val_manifest: Path
    output_dir: Path
    seed: int = 0
    epochs: int = 10
    batch_size: int = 512
    learning_rate: float = 1e-3
    patience: int = 3
    num_threads: int = 8
    chunk_recordings: int = 256
    audio_cache_mb: int = 256
    peak_limit: float = 0.95
    skip_epoch0_val: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["train_manifest"] = str(self.train_manifest)
        data["val_manifest"] = str(self.val_manifest)
        data["output_dir"] = str(self.output_dir)
        return data


def _check_no_test_entries(entries: list[dict[str, Any]], expected_split: str) -> None:
    if not entries:
        raise ValueError(f"Empty {expected_split} manifest.")
    bad = [e.get("case_id") for e in entries if e.get("split") != expected_split]
    if bad:
        raise ValueError(f"Manifest contains non-{expected_split} entries: {bad[:5]}")


def fit_streaming_normalizer(
    train_entries: list[dict[str, Any]],
    model_kind: Literal["magnitude", "complex"],
    features_cfg: FeatureConfig,
    cache: BoundedAudioCache,
    *,
    peak_limit: float = 0.95,
    log: Callable[[str], None] = print,
    report_every: int = 2000,
) -> FeatureNormalizer:
    """Fit mean/std strictly on Train split via streaming float64 Welford merge."""
    _check_no_test_entries(train_entries, "train")
    width = features_cfg.n_bins if model_kind == "magnitude" else CPLX_FEATURE_WIDTH
    count = 0
    mean = np.zeros(width, dtype=np.float64)
    m2 = np.zeros(width, dtype=np.float64)
    fit_ids: list[str] = []

    t0 = time.monotonic()
    for idx, entry in enumerate(train_entries, start=1):
        mixed = reconstruct_mixture(entry, cache, peak_limit=peak_limit)
        noisy_stft = stft(mixed.noisy, features_cfg.stft)
        if model_kind == "magnitude":
            x = log_magnitude(noisy_stft, features_cfg).astype(np.float64)
        else:
            x = complex_features(noisy_stft).astype(np.float64)
        block_mean = x.mean(axis=0)
        block_m2 = np.sum((x - block_mean) ** 2, axis=0)
        delta = block_mean - mean
        total = count + x.shape[0]
        m2 += block_m2 + delta**2 * count * x.shape[0] / total
        mean += delta * x.shape[0] / total
        count = total
        fit_ids.append(str(entry["case_id"]))
        if report_every and idx % report_every == 0:
            log(f"  [normalizer] {idx}/{len(train_entries)} recordings ({time.monotonic() - t0:.1f}s)")

    std = np.maximum(np.sqrt(m2 / count), features_cfg.std_floor)
    log(f"  [normalizer] done: {len(fit_ids)} train recordings, {count} frames ({time.monotonic() - t0:.1f}s)")
    return FeatureNormalizer(mean.astype(np.float32), std.astype(np.float32), tuple(fit_ids), count)


def _save_normalizer(path: Path, norm: FeatureNormalizer) -> None:
    write_json(path, norm.to_dict())


def _load_normalizer(path: Path) -> FeatureNormalizer:
    return FeatureNormalizer.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _build_windows_for_chunk(
    norm_features_list: list[np.ndarray],
    flat_rec_idx: np.ndarray,
    flat_frame_idx: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Gather context windows from recording-level feature arrays for a minibatch."""
    n = len(flat_rec_idx)
    width = norm_features_list[0].shape[1]
    out = np.empty((n, (2 * radius + 1) * width), dtype=np.float32)
    offsets = np.arange(-radius, radius + 1)
    for i in range(n):
        arr = norm_features_list[int(flat_rec_idx[i])]
        c = int(flat_frame_idx[i])
        idx = np.clip(c + offsets, 0, arr.shape[0] - 1)
        out[i] = arr[idx].reshape(-1)
    return out


def _build_chunk_windows_fast(
    norm_features_list: list[np.ndarray],
    rec_ids: np.ndarray,
    frame_ids: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Vectorized chunk batch gather when all recordings share the same shape (T, F)."""
    if not norm_features_list:
        raise ValueError("Empty chunk.")
    t0_shape = norm_features_list[0].shape
    if all(a.shape == t0_shape for a in norm_features_list):
        stacked = norm_features_list  # Caller can pass a pre-stacked 3D array
        t_len = t0_shape[0]
        offsets = np.arange(-radius, radius + 1)
        indices = np.clip(frame_ids[:, None] + offsets[None, :], 0, t_len - 1)
        # Out shape: (B, 2r+1, F) -> (B, (2r+1)*F)
        gathered = np.empty((len(rec_ids), 2 * radius + 1, t0_shape[1]), dtype=np.float32)
        for j in range(len(rec_ids)):
            gathered[j] = stacked[int(rec_ids[j])][indices[j]]
        return gathered.reshape(len(rec_ids), -1)
    return _build_windows_for_chunk(norm_features_list, rec_ids, frame_ids, radius)


def evaluate_validation_full(
    model: torch.nn.Module,
    model_kind: Literal["magnitude", "complex"],
    val_entries: list[dict[str, Any]],
    normalizer: FeatureNormalizer,
    features_cfg: FeatureConfig,
    cache: BoundedAudioCache,
    *,
    batch_size: int = 512,
    peak_limit: float = 0.95,
    log: Callable[[str], None] = print,
    report_every: int = 0,
) -> dict[str, Any]:
    """Run deterministic full validation: objective loss + waveform SNR improvement."""
    _check_no_test_entries(val_entries, "validation")
    model.eval()
    radius = features_cfg.context_radius
    losses: list[float] = []
    in_snrs: list[float] = []
    out_snrs: list[float] = []
    imp_snrs: list[float] = []
    failures: list[dict[str, str]] = []
    nonfinite_count = 0

    t0 = time.monotonic()
    with torch.inference_mode():
        for idx, entry in enumerate(val_entries, start=1):
            try:
                mixed = reconstruct_mixture(entry, cache, peak_limit=peak_limit)
                noisy_stft = stft(mixed.noisy, features_cfg.stft)
                clean_stft = stft(mixed.clean, features_cfg.stft)
                if model_kind == "magnitude":
                    noise_stft = stft(mixed.noise, features_cfg.stft)
                    raw_feat = log_magnitude(noisy_stft, features_cfg)
                    target = ideal_ratio_mask(clean_stft, noise_stft)
                    norm_feat = normalizer.apply(raw_feat)
                    n_frames = len(norm_feat)
                    pred_mask = np.empty_like(target)
                    sq_err = 0.0
                    for start in range(0, n_frames, batch_size):
                        end = min(start + batch_size, n_frames)
                        win = context_windows(norm_feat, np.arange(start, end), radius)
                        p = model(torch.from_numpy(win))
                        pred_mask[start:end] = p.numpy()
                        t_b = torch.from_numpy(target[start:end].copy())
                        sq_err += float(torch.sum((p - t_b) ** 2, dtype=torch.float64))
                    losses.append(sq_err / target.size)
                    enhanced = istft(noisy_stft, spectrum=noisy_stft.spectrum * pred_mask.T)
                else:
                    raw_feat = complex_features(noisy_stft)
                    norm_feat = normalizer.apply(raw_feat)
                    noisy_t = noisy_stft.spectrum.T.astype(np.complex64)
                    clean_t = clean_stft.spectrum.T.astype(np.complex64)
                    n_frames = len(norm_feat)
                    est_t = np.empty_like(noisy_t)
                    sq_err = 0.0
                    for start in range(0, n_frames, batch_size):
                        end = min(start + batch_size, n_frames)
                        win = context_windows(norm_feat, np.arange(start, end), radius)
                        p_mask = model(torch.from_numpy(win))
                        nr = torch.from_numpy(noisy_t[start:end].real.copy())
                        ni = torch.from_numpy(noisy_t[start:end].imag.copy())
                        cr = torch.from_numpy(clean_t[start:end].real.copy())
                        ci = torch.from_numpy(clean_t[start:end].imag.copy())
                        est = masked_spectrum(p_mask, nr, ni)
                        est_t[start:end] = est.numpy()
                        sq_err += float(
                            torch.sum((est.real - cr).square() + (est.imag - ci).square(), dtype=torch.float64)
                        )
                    losses.append(sq_err / (n_frames * CPLX_N_BINS))
                    enhanced = istft(noisy_stft, spectrum=est_t.T)

                metrics = evaluate_enhancement(mixed.clean, mixed.noisy, enhanced)
                m_in = metrics["input_snr_db"]
                m_out = metrics["output_snr_db"]
                m_imp = metrics["snr_improvement_db"]
                if m_in.status == "finite" and m_out.status == "finite" and m_imp.status == "finite":
                    in_snrs.append(float(m_in.value))
                    out_snrs.append(float(m_out.value))
                    imp_snrs.append(float(m_imp.value))
                else:
                    nonfinite_count += 1
                    failures.append({
                        "case_id": str(entry["case_id"]),
                        "reason": f"status in={m_in.status} out={m_out.status} imp={m_imp.status}",
                    })
            except Exception as err:
                failures.append({"case_id": str(entry["case_id"]), "reason": f"{type(err).__name__}: {err}"})
            if report_every and idx % report_every == 0:
                log(f"    [val] {idx}/{len(val_entries)} ({time.monotonic() - t0:.1f}s)")

    elapsed = time.monotonic() - t0
    n_ok = len(imp_snrs)
    if n_ok == 0:
        raise RuntimeError("Validation produced zero finite cases.")
    imp_arr = np.asarray(imp_snrs, dtype=np.float64)
    return {
        "n_total": len(val_entries),
        "n_finite": n_ok,
        "n_failures": len(failures),
        "nonfinite_count": nonfinite_count,
        "validation_loss": float(np.mean(losses)) if losses else float("nan"),
        "validation_mean_input_snr": float(np.mean(in_snrs)),
        "validation_mean_output_snr": float(np.mean(out_snrs)),
        "validation_mean_snr_improvement": float(np.mean(imp_arr)),
        "validation_std_snr_improvement": float(np.std(imp_arr)),
        "validation_median_snr_improvement": float(np.median(imp_arr)),
        "negative_improvement_count": int(np.sum(imp_arr < 0.0)),
        "negative_improvement_rate": float(np.mean(imp_arr < 0.0)),
        "validation_time_seconds": elapsed,
        "failures": failures[:20],
    }


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    fieldnames = [
        "epoch",
        "training_loss",
        "validation_loss",
        "validation_mean_input_snr",
        "validation_mean_output_snr",
        "validation_mean_snr_improvement",
        "training_time",
        "validation_time",
        "learning_rate",
        "peak_rss_mb",
        "checkpoint_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def train_expanded_model(
    cfg: ExpandedTrainConfig,
    *,
    log: Callable[[str], None] = print,
    max_train_records: int | None = None,
    max_val_records: int | None = None,
) -> dict[str, Any]:
    """Train Magnitude or Complex Masking using chunked on-the-fly mixing."""
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_entries = read_jsonl(cfg.train_manifest)
    val_entries = read_jsonl(cfg.val_manifest)
    _check_no_test_entries(train_entries, "train")
    _check_no_test_entries(val_entries, "validation")

    if max_train_records is not None:
        train_entries = train_entries[:max_train_records]
    if max_val_records is not None:
        val_entries = val_entries[:max_val_records]

    features_cfg = FeatureConfig() if cfg.model_kind == "magnitude" else CPLX_FEATURES
    model_cfg = ModelConfig()
    radius = features_cfg.context_radius
    cache = BoundedAudioCache(max_bytes=cfg.audio_cache_mb * 1024 * 1024)

    # Fit or load train-only normalizer
    norm_path = out / "normalizer_train_only.json"
    if norm_path.is_file():
        log(f"[{cfg.model_kind}] Loading cached train-only normalizer from {norm_path}")
        normalizer = _load_normalizer(norm_path)
    else:
        log(f"[{cfg.model_kind}] Fitting streaming train-only normalizer on {len(train_entries)} recordings...")
        normalizer = fit_streaming_normalizer(
            train_entries, cfg.model_kind, features_cfg, cache, peak_limit=cfg.peak_limit, log=log
        )
        _save_normalizer(norm_path, normalizer)

    # Verify zero overlap between train fit IDs and val IDs
    val_id_set = {str(e["case_id"]) for e in val_entries}
    if set(normalizer.fit_case_ids) & val_id_set:
        raise ValueError("Train/validation overlap detected in normalizer fit_case_ids!")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np_rng = np.random.Generator(np.random.PCG64(cfg.seed))

    try:
        if cfg.model_kind == "magnitude":
            model: torch.nn.Module = TinyMaskMLP(features_cfg, model_cfg)
        else:
            model = ComplexMaskMLP()
        param_count = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

        log(
            f"[{cfg.model_kind}] Starting training: params={param_count}, train={len(train_entries)}, "
            f"val={len(val_entries)}, epochs={cfg.epochs}, batch={cfg.batch_size}, "
            f"threads={cfg.num_threads}, chunk={cfg.chunk_recordings}, lr={cfg.learning_rate}"
        )

        common_provenance: dict[str, Any] = {
            "model_kind": cfg.model_kind,
            "train_manifest": str(cfg.train_manifest),
            "train_manifest_sha256": file_sha256(cfg.train_manifest),
            "val_manifest": str(cfg.val_manifest),
            "val_manifest_sha256": file_sha256(cfg.val_manifest),
            "training_config": cfg.to_dict(),
            "selection_metric": "mean_validation_waveform_snr_improvement_db",
            "test_usage": "none",
            "parameter_count": param_count,
            "n_train_recordings": len(train_entries),
            "n_val_recordings": len(val_entries),
        }

        history: list[dict[str, Any]] = []
        best_imp = -float("inf")
        best_epoch = None
        best_ckpt_path: Path | None = None
        best_val_result: dict[str, Any] | None = None
        stale = 0
        stop_reason = "max_epochs"
        overall_t0 = time.monotonic()

        if not cfg.skip_epoch0_val:
            log(f"[{cfg.model_kind}] Evaluating Epoch 0 baseline on validation ({len(val_entries)})...")
            val0 = evaluate_validation_full(
                model, cfg.model_kind, val_entries, normalizer, features_cfg, cache,
                batch_size=cfg.batch_size, peak_limit=cfg.peak_limit, log=log,
            )
            log(
                f"[{cfg.model_kind}] Epoch 0: val_loss={val0['validation_loss']:.6f}, "
                f"val_in_snr={val0['validation_mean_input_snr']:.3f} dB, "
                f"val_out_snr={val0['validation_mean_output_snr']:.3f} dB, "
                f"val_dSNR={val0['validation_mean_snr_improvement']:.3f} dB "
                f"({val0['validation_time_seconds']:.1f}s)"
            )
            history.append({
                "epoch": 0,
                "training_loss": "",
                "validation_loss": val0["validation_loss"],
                "validation_mean_input_snr": val0["validation_mean_input_snr"],
                "validation_mean_output_snr": val0["validation_mean_output_snr"],
                "validation_mean_snr_improvement": val0["validation_mean_snr_improvement"],
                "training_time": 0.0,
                "validation_time": val0["validation_time_seconds"],
                "learning_rate": cfg.learning_rate,
                "peak_rss_mb": round(peak_rss_mb(), 1),
                "checkpoint_path": "",
            })
            _write_history_csv(out / "training_history.csv", history)

        for epoch in range(1, cfg.epochs + 1):
            t_train0 = time.monotonic()
            model.train()
            rec_order = np_rng.permutation(len(train_entries))
            loss_sum = 0.0
            frame_count = 0
            prep_seconds = 0.0
            step_seconds = 0.0

            for chunk_start in range(0, len(rec_order), cfg.chunk_recordings):
                chunk_indices = rec_order[chunk_start : chunk_start + cfg.chunk_recordings]
                t_p0 = time.monotonic()
                feats_list: list[np.ndarray] = []
                if cfg.model_kind == "magnitude":
                    targets_list: list[np.ndarray] = []
                else:
                    nr_list: list[np.ndarray] = []
                    ni_list: list[np.ndarray] = []
                    cr_list: list[np.ndarray] = []
                    ci_list: list[np.ndarray] = []

                for r_idx in chunk_indices:
                    entry = train_entries[int(r_idx)]
                    mixed = reconstruct_mixture(entry, cache, peak_limit=cfg.peak_limit)
                    noisy_stft = stft(mixed.noisy, features_cfg.stft)
                    clean_stft = stft(mixed.clean, features_cfg.stft)
                    if cfg.model_kind == "magnitude":
                        noise_stft = stft(mixed.noise, features_cfg.stft)
                        feats_list.append(normalizer.apply(log_magnitude(noisy_stft, features_cfg)))
                        targets_list.append(ideal_ratio_mask(clean_stft, noise_stft))
                    else:
                        feats_list.append(normalizer.apply(complex_features(noisy_stft)))
                        nt = noisy_stft.spectrum.T.astype(np.complex64)
                        ct = clean_stft.spectrum.T.astype(np.complex64)
                        nr_list.append(nt.real)
                        ni_list.append(nt.imag)
                        cr_list.append(ct.real)
                        ci_list.append(ct.imag)

                # Build stacked arrays for fast vectorized frame gather within chunk
                feat_arr = np.stack(feats_list, axis=0)  # (C, T, F)
                n_c, t_len, f_dim = feat_arr.shape
                total_chunk_frames = n_c * t_len
                if cfg.model_kind == "magnitude":
                    tgt_arr = np.stack(targets_list, axis=0)
                    del targets_list
                else:
                    nr_arr = np.stack(nr_list, axis=0)
                    ni_arr = np.stack(ni_list, axis=0)
                    cr_arr = np.stack(cr_list, axis=0)
                    ci_arr = np.stack(ci_list, axis=0)
                    del nr_list, ni_list, cr_list, ci_list
                del feats_list
                prep_seconds += time.monotonic() - t_p0

                t_s0 = time.monotonic()
                perm = np_rng.permutation(total_chunk_frames)
                offsets = np.arange(-radius, radius + 1)
                for b_start in range(0, total_chunk_frames, cfg.batch_size):
                    b_ids = perm[b_start : b_start + cfg.batch_size]
                    rec_b = b_ids // t_len
                    frm_b = b_ids % t_len
                    idx_t = np.clip(frm_b[:, None] + offsets[None, :], 0, t_len - 1)
                    win = feat_arr[rec_b[:, None], idx_t, :].reshape(len(b_ids), -1)

                    optimizer.zero_grad(set_to_none=True)
                    x_t = torch.from_numpy(win)
                    pred = model(x_t)
                    if cfg.model_kind == "magnitude":
                        y_t = torch.from_numpy(tgt_arr[rec_b, frm_b])
                        loss = F.mse_loss(pred, y_t)
                    else:
                        loss = complex_spectrum_mse(
                            pred,
                            torch.from_numpy(nr_arr[rec_b, frm_b]),
                            torch.from_numpy(ni_arr[rec_b, frm_b]),
                            torch.from_numpy(cr_arr[rec_b, frm_b]),
                            torch.from_numpy(ci_arr[rec_b, frm_b]),
                        )
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite training loss at epoch {epoch}")
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(b_ids)
                    frame_count += len(b_ids)
                step_seconds += time.monotonic() - t_s0

                del feat_arr
                if cfg.model_kind == "magnitude":
                    del tgt_arr
                else:
                    del nr_arr, ni_arr, cr_arr, ci_arr

            train_time = time.monotonic() - t_train0
            train_loss = loss_sum / frame_count

            log(
                f"[{cfg.model_kind}] Epoch {epoch} train done in {train_time:.1f}s "
                f"(prep={prep_seconds:.1f}s, step={step_seconds:.1f}s, loss={train_loss:.6f}, "
                f"rss={peak_rss_mb():.0f}MB). Running full validation..."
            )

            val_res = evaluate_validation_full(
                model, cfg.model_kind, val_entries, normalizer, features_cfg, cache,
                batch_size=cfg.batch_size, peak_limit=cfg.peak_limit, log=log,
            )
            val_imp = val_res["validation_mean_snr_improvement"]
            improved = (val_res["n_failures"] == 0) and (val_imp > best_imp)
            saved_path_str = ""

            if improved:
                best_imp = val_imp
                best_epoch = epoch
                best_val_result = val_res
                stale = 0
                epoch_ckpt = ckpt_dir / f"checkpoint-epoch-{epoch:03d}"
                if epoch_ckpt.exists():
                    raise FileExistsError(f"Checkpoint already exists: {epoch_ckpt}")
                prov = {
                    **common_provenance,
                    "epoch": epoch,
                    "training_loss": train_loss,
                    "validation_loss": val_res["validation_loss"],
                    "validation_mean_input_snr": val_res["validation_mean_input_snr"],
                    "validation_mean_output_snr": val_res["validation_mean_output_snr"],
                    "validation_mean_snr_improvement": val_imp,
                }
                if cfg.model_kind == "magnitude":
                    save_mag_checkpoint(epoch_ckpt, model, features_cfg, model_cfg, normalizer, provenance=prov)
                else:
                    save_cplx_checkpoint(epoch_ckpt, model, normalizer, provenance=prov)
                best_ckpt_path = epoch_ckpt
                saved_path_str = str(epoch_ckpt)
            else:
                stale += 1

            log(
                f"[{cfg.model_kind}] Epoch {epoch}: train_loss={train_loss:.6f}, "
                f"val_loss={val_res['validation_loss']:.6f}, "
                f"val_dSNR={val_imp:.3f} dB (best={best_imp:.3f} @ ep {best_epoch}), "
                f"val_time={val_res['validation_time_seconds']:.1f}s, "
                f"stale={stale}/{cfg.patience}"
            )
            history.append({
                "epoch": epoch,
                "training_loss": train_loss,
                "validation_loss": val_res["validation_loss"],
                "validation_mean_input_snr": val_res["validation_mean_input_snr"],
                "validation_mean_output_snr": val_res["validation_mean_output_snr"],
                "validation_mean_snr_improvement": val_imp,
                "training_time": train_time,
                "validation_time": val_res["validation_time_seconds"],
                "learning_rate": cfg.learning_rate,
                "peak_rss_mb": round(peak_rss_mb(), 1),
                "checkpoint_path": saved_path_str,
            })
            _write_history_csv(out / "training_history.csv", history)

            if stale >= cfg.patience:
                stop_reason = "early_stopping"
                log(f"[{cfg.model_kind}] Early stopping triggered at epoch {epoch}.")
                break

        if best_ckpt_path is None or best_val_result is None:
            raise RuntimeError(f"[{cfg.model_kind}] No valid checkpoint selected.")

        # Copy best checkpoint into output_dir/best_checkpoint (without touching epoch checkpoint)
        import shutil
        best_dir = out / "best_checkpoint"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        shutil.copytree(best_ckpt_path, best_dir)

        # Verify strict reload via production loader
        if cfg.model_kind == "magnitude":
            _, _, _, loaded_meta = load_mag_checkpoint(best_dir)
        else:
            _, _, loaded_meta = load_cplx_checkpoint(best_dir)

        total_elapsed = time.monotonic() - overall_t0
        results = {
            "model_kind": cfg.model_kind,
            "status": "completed",
            "stop_reason": stop_reason,
            "completed_epochs": sum(1 for h in history if h["epoch"] >= 1),
            "best_epoch": best_epoch,
            "best_checkpoint_path": str(best_dir.resolve()),
            "best_epoch_checkpoint_path": str(best_ckpt_path.resolve()),
            "weights_sha256": loaded_meta["weights_sha256"],
            "parameter_count": param_count,
            "best_validation": best_val_result,
            "total_wall_seconds": total_elapsed,
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "config": cfg.to_dict(),
            "audio_cache_hits": cache.hits,
            "audio_cache_misses": cache.misses,
            "converged_note": (
                "Reached max_epochs while still improving on last epoch"
                if stop_reason == "max_epochs" and best_epoch == cfg.epochs
                else "Stopped by early stopping or peaked before max_epochs"
            ),
        }
        write_json(out / "validation_results.json", results)
        return results
    finally:
        torch.set_num_threads(prev_threads)
