#!/usr/bin/env python3
"""Profile CPU training throughput and peak RAM on a 1,000-mixture train subset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from speech_enhancement.data.pipeline import read_jsonl
from speech_enhancement.expanded.mixing import BoundedAudioCache, reconstruct_mixture
from speech_enhancement.expanded.training import peak_rss_mb
from speech_enhancement.ml.config import FeatureConfig, ModelConfig
from speech_enhancement.ml.features import FeatureNormalizer, ideal_ratio_mask, log_magnitude
from speech_enhancement.ml.model import TinyMaskMLP
from speech_enhancement.ml_complex.config import FEATURES as CPLX_FEATURES, FEATURE_WIDTH as CPLX_WIDTH
from speech_enhancement.ml_complex.features import complex_features
from speech_enhancement.ml_complex.losses import complex_spectrum_mse
from speech_enhancement.ml_complex.model import ComplexMaskMLP
from speech_enhancement.transforms.stft import stft


def profile_combo(
    model_kind: str,
    entries: list[dict],
    batch_size: int,
    num_threads: int,
    chunk_recordings: int = 250,
) -> dict:
    cache = BoundedAudioCache(max_bytes=256 * 1024 * 1024)
    fcfg = FeatureConfig() if model_kind == "magnitude" else CPLX_FEATURES
    radius = fcfg.context_radius
    offsets = np.arange(-radius, radius + 1)

    prev = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    torch.manual_seed(0)
    rng = np.random.Generator(np.random.PCG64(0))
    try:
        model = TinyMaskMLP(fcfg, ModelConfig()) if model_kind == "magnitude" else ComplexMaskMLP()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        width = fcfg.n_bins if model_kind == "magnitude" else CPLX_WIDTH
        norm = FeatureNormalizer(np.zeros(width, np.float32), np.ones(width, np.float32), ("prof",), 1)

        t_total0 = time.monotonic()
        prep_s = 0.0
        step_s = 0.0
        frames = 0
        batches = 0

        for start in range(0, len(entries), chunk_recordings):
            chunk = entries[start : start + chunk_recordings]
            tp0 = time.monotonic()
            feats = []
            tgts, nrs, nis, crs, cis = [], [], [], [], []
            for e in chunk:
                mx = reconstruct_mixture(e, cache)
                ns = stft(mx.noisy, fcfg.stft)
                cs = stft(mx.clean, fcfg.stft)
                if model_kind == "magnitude":
                    vs = stft(mx.noise, fcfg.stft)
                    feats.append(norm.apply(log_magnitude(ns, fcfg)))
                    tgts.append(ideal_ratio_mask(cs, vs))
                else:
                    feats.append(norm.apply(complex_features(ns)))
                    nt = ns.spectrum.T.astype(np.complex64)
                    ct = cs.spectrum.T.astype(np.complex64)
                    nrs.append(nt.real); nis.append(nt.imag)
                    crs.append(ct.real); cis.append(ct.imag)
            f_arr = np.stack(feats, axis=0)
            nc, t_len, _ = f_arr.shape
            n_cf = nc * t_len
            if model_kind == "magnitude":
                y_arr = np.stack(tgts, axis=0)
            else:
                nr_a, ni_a = np.stack(nrs, 0), np.stack(nis, 0)
                cr_a, ci_a = np.stack(crs, 0), np.stack(cis, 0)
            prep_s += time.monotonic() - tp0

            ts0 = time.monotonic()
            perm = rng.permutation(n_cf)
            for bs in range(0, n_cf, batch_size):
                bids = perm[bs : bs + batch_size]
                rb = bids // t_len
                fb = bids % t_len
                it = np.clip(fb[:, None] + offsets[None, :], 0, t_len - 1)
                win = f_arr[rb[:, None], it, :].reshape(len(bids), -1)
                opt.zero_grad(set_to_none=True)
                p = model(torch.from_numpy(win))
                if model_kind == "magnitude":
                    loss = F.mse_loss(p, torch.from_numpy(y_arr[rb, fb]))
                else:
                    loss = complex_spectrum_mse(
                        p,
                        torch.from_numpy(nr_a[rb, fb]),
                        torch.from_numpy(ni_a[rb, fb]),
                        torch.from_numpy(cr_a[rb, fb]),
                        torch.from_numpy(ci_a[rb, fb]),
                    )
                loss.backward()
                opt.step()
                frames += len(bids)
                batches += 1
            step_s += time.monotonic() - ts0

        total_s = time.monotonic() - t_total0
        est_epoch_s = total_s * (18000 / len(entries))
        return {
            "model_kind": model_kind,
            "n_mixtures": len(entries),
            "batch_size": batch_size,
            "num_threads": num_threads,
            "chunk_recordings": chunk_recordings,
            "prep_seconds": round(prep_s, 3),
            "train_step_seconds": round(step_s, 3),
            "total_seconds": round(total_s, 3),
            "prep_throughput_fps": round(frames / prep_s, 1),
            "train_throughput_fps": round(frames / step_s, 1),
            "ms_per_batch": round(1000.0 * step_s / batches, 3),
            "est_epoch_seconds_18k": round(est_epoch_s, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "cache_mb": round(cache.current_bytes / (1024 * 1024), 1),
        }
    finally:
        torch.set_num_threads(prev)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("data/ms_snsd_expanded_v1/manifests/train_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/expanded_training_v1/profiling"))
    parser.add_argument("--n-subset", type=int, default=1000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_train = read_jsonl(args.train_manifest)
    # Representative stride subset across all 18k train entries (never uses test!)
    step = max(1, len(all_train) // args.n_subset)
    subset = all_train[::step][: args.n_subset]
    assert all(e["split"] == "train" for e in subset)

    rows = []
    for kind in ("magnitude", "complex"):
        for threads in (4, 8, 12):
            for bs in (256, 512, 1024):
                r = profile_combo(kind, subset, bs, threads)
                rows.append(r)
                print(
                    f"[{kind:9s}] threads={threads:2d} bs={bs:4d} | "
                    f"prep={r['prep_seconds']:.2f}s step={r['train_step_seconds']:.2f}s | "
                    f"step_fps={r['train_throughput_fps']:9.1f} | est_ep={r['est_epoch_seconds_18k']:5.1f}s | "
                    f"rss={r['peak_rss_mb']:.0f}MB"
                )

    csv_path = args.output_dir / "profiling_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Training Profiling Report (1,000-mixture train subset)",
        "",
        "| Model | Threads | Batch | Prep (s) | Step (s) | Step fps | ms/batch | Est. Epoch (18k, s) | Peak RSS (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_kind']} | {r['num_threads']} | {r['batch_size']} | "
            f"{r['prep_seconds']} | {r['train_step_seconds']} | {r['train_throughput_fps']} | "
            f"{r['ms_per_batch']} | {r['est_epoch_seconds_18k']} | {r['peak_rss_mb']} |"
        )
    (args.output_dir / "profiling_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
