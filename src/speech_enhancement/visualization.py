"""Matplotlib views of waveforms and STFT magnitudes; never normalize the audio."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from .core.contracts import AudioBuffer, validate_audio_buffer
from .transforms.stft import STFTResult


def plot_waveform(
    audio: AudioBuffer, *, comparison: AudioBuffer | None = None,
    comparison_label: str = "Comparison",
) -> Figure:
    """Plot audio, optionally overlay a comparison and show comparison-input."""
    validate_audio_buffer(audio)
    if comparison is not None:
        validate_audio_buffer(comparison)
        if (comparison.sample_rate, comparison.n_samples) != (audio.sample_rate, audio.n_samples):
            raise ValueError("Comparison must have the same sample rate and length.")
    rows = 1 if comparison is None else 2
    figure, axes = plt.subplots(rows, 1, squeeze=False, constrained_layout=True, figsize=(10, 3 * rows))
    time = np.arange(audio.n_samples) / audio.sample_rate
    axis = axes[0, 0]
    marker = "o" if audio.n_samples == 1 else None
    axis.plot(time, audio.samples, label="Input", color="0.35", linewidth=0.8, marker=marker)
    axis.set(title="Waveform", ylabel="Amplitude")
    if comparison is not None:
        axis.plot(time, comparison.samples, label=comparison_label, color="tab:orange", linewidth=0.5, alpha=0.75, marker=marker)
        # Hiệu ở float64 để quan sát sai số, không thay đổi hai waveforms.
        difference = comparison.samples.astype(np.float64) - audio.samples.astype(np.float64)
        axes[1, 0].plot(time, difference, color="tab:blue", linewidth=0.7)
        axes[1, 0].set(title=f"{comparison_label} - input", ylabel="Amplitude error")
    axis.legend(loc="upper right")
    for item in axes[:, 0]:
        item.set(xlabel="Time (s)", xlim=(0, audio.duration_seconds))
        item.grid(alpha=0.2)
    return figure


def plot_spectrogram(
    result: STFTResult,
    *,
    reference: float = 1.0,
    floor_db: float = -100.0,
    ceiling_db: float = 0.0,
) -> Figure:
    """Plot 20*log10(|STFT|/reference), not a calibrated PSD or dBFS."""
    if not isinstance(result, STFTResult):
        raise TypeError("result must be an STFTResult.")
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("reference must be positive and finite.")
    if not np.isfinite([floor_db, ceiling_db]).all() or floor_db >= ceiling_db:
        raise ValueError("Require finite floor_db < ceiling_db.")
    if not np.isfinite(result.spectrum).all():
        raise ValueError("spectrum must be finite.")
    magnitude = np.abs(result.spectrum)
    # log(0) không xác định. tiny chỉ phục vụ phép log và floor chỉ phục vụ
    # hiển thị; không cộng epsilon hoặc áp gain vào waveform/spectrum đầu vào.
    db = 20 * (
        np.log10(np.maximum(magnitude, np.finfo(np.float64).tiny))
        - np.log10(reference)
    )
    db = np.maximum(db, floor_db)
    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    mesh = axis.pcolormesh(
        result.times, result.frequencies, db,
        shading="auto", cmap="magma", vmin=floor_db, vmax=ceiling_db,
    )
    axis.set(
        title="STFT magnitude spectrogram",
        xlabel="Time (s)", ylabel="Frequency (Hz)",
        xlim=(0, result.original_length / result.config.sample_rate),
        ylim=(0, result.config.sample_rate / 2),
    )
    figure.colorbar(
        mesh, ax=axis,
        label=f"STFT magnitude (dB re {reference:g})",
        extend="max" if np.any(db > ceiling_db) else "neither",
    )
    return figure
