"""Deterministic on-the-fly mixing from frozen manifests with bounded LRU cache."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np

from ..audio import load_wav
from ..core.contracts import AudioBuffer
from ..data.mixing import MixedAudio, mix_at_snr


class BoundedAudioCache:
    """LRU cache for decoded float32 source WAVs bounded by total sample count."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive.")
        self.max_bytes = max_bytes
        self._bytes = 0
        self._items: OrderedDict[str, AudioBuffer] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, path: str, sample_rate: int) -> AudioBuffer:
        key = f"{sample_rate}:{path}"
        buf = self._items.get(key)
        if buf is not None:
            self.hits += 1
            self._items.move_to_end(key)
            return buf
        self.misses += 1
        buf = load_wav(path, target_sample_rate=sample_rate)
        nbytes = int(buf.samples.nbytes)
        if nbytes <= self.max_bytes:
            while self._bytes + nbytes > self.max_bytes and self._items:
                _, evicted = self._items.popitem(last=False)
                self._bytes -= int(evicted.samples.nbytes)
            self._items[key] = buf
            self._bytes += nbytes
        return buf

    @property
    def current_bytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0


def reconstruct_mixture(
    entry: dict[str, Any],
    cache: BoundedAudioCache | None = None,
    *,
    peak_limit: float = 0.95,
    verify_metadata: bool = False,
) -> MixedAudio:
    """Reconstruct exact (clean, noise, noisy) float32 AudioBuffers from a manifest entry.

    Strictly forbids 'test' split entries during on-the-fly training/validation.
    """
    split = entry.get("split")
    if split not in {"train", "validation"}:
        raise ValueError(f"On-the-fly mixing only permits train/validation splits, got {split!r}")
    sr = int(entry["sample_rate"])
    n_samples = int(entry["n_samples"])

    def _fetch(path: str) -> AudioBuffer:
        if cache is not None:
            return cache.get(path, sr)
        return load_wav(path, target_sample_rate=sr)

    parts: list[np.ndarray] = []
    for seg in entry["clean_source_segments"]:
        buf = _fetch(str(seg["absolute_path"]))
        parts.append(buf.samples[int(seg["start_sample"]) : int(seg["end_sample"])])
    clean_samples = np.concatenate(parts).astype(np.float32) if len(parts) > 1 else parts[0].copy().astype(np.float32)
    if clean_samples.shape[0] != n_samples:
        raise ValueError(f"Clean clip length mismatch for {entry['case_id']}: {clean_samples.shape[0]} != {n_samples}")

    noise_buf = _fetch(str(entry["noise_source_absolute_path"]))
    n_start = int(entry["noise_start_sample"])
    n_end = int(entry["noise_end_sample"])
    noise_samples = noise_buf.samples[n_start:n_end]
    if noise_samples.shape[0] != n_samples:
        raise ValueError(f"Noise crop length mismatch for {entry['case_id']}: {noise_samples.shape[0]} != {n_samples}")

    mixed = mix_at_snr(
        AudioBuffer(clean_samples, sr),
        AudioBuffer(noise_samples.copy().astype(np.float32), sr),
        float(entry["requested_snr_db"]),
        peak_limit=peak_limit,
    )
    if verify_metadata:
        if abs(mixed.noise_scale - float(entry["noise_scale"])) > 1e-12:
            raise ValueError(f"noise_scale mismatch for {entry['case_id']}")
        if abs(mixed.common_gain - float(entry["common_gain"])) > 1e-12:
            raise ValueError(f"common_gain mismatch for {entry['case_id']}")
        if abs(mixed.measured_snr_db - float(entry["component_snr_db"])) > 1e-9:
            raise ValueError(f"component_snr_db mismatch for {entry['case_id']}")
    return mixed
