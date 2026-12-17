"""Waveform adapter cho tiny learned mask; PyTorch được import khi tạo instance."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.contracts import AudioBuffer, EnhancementResult, validate_audio_buffer
from ..transforms.stft import STFTResult, istft, stft
from ..ml.config import positive_int
from ..ml.features import context_windows, log_magnitude


def reconstruct_masked(result: STFTResult, mask: np.ndarray) -> AudioBuffer:
    """Mask shape (T,F); multiplication giữ phase của noisy spectrum."""
    if (mask.shape != result.spectrum.T.shape or not np.isfinite(mask).all()
            or np.any((mask < 0) | (mask > 1))):
        raise ValueError("Mask must be finite (T,F) and lie in [0,1].")
    return istft(result, spectrum=result.spectrum * mask.T)


class NeuralSpectralMaskDenoiser:
    method_id = "neural_spectral_masking"

    def __init__(self, checkpoint: str | Path, *, frame_batch_size: int = 512) -> None:
        positive_int(frame_batch_size, "frame_batch_size")
        try:
            from ..ml.checkpoint import load_checkpoint
        except ModuleNotFoundError as error:
            if error.name == "torch":
                raise ImportError("Neural method requires the optional ML environment; see docs/m6_neural_masking.md.") from error
            raise
        self.checkpoint = Path(checkpoint).resolve()
        self.model, self.features, self.normalizer, self.metadata = load_checkpoint(self.checkpoint)
        self.frame_batch_size = frame_batch_size

    def enhance(self, audio: AudioBuffer, *, noise_reference: AudioBuffer | None = None) -> EnhancementResult:
        validate_audio_buffer(audio)
        if noise_reference is not None:
            raise ValueError("Neural masking does not use noise_reference; provide only noisy audio.")
        if audio.sample_rate != self.features.stft.sample_rate:
            raise ValueError("Audio/checkpoint sample rates must match; resample explicitly.")
        if not np.any(audio.samples):
            enhanced = AudioBuffer(audio.samples.copy(), audio.sample_rate)
            n_frames = 0
        else:
            import torch
            result = stft(audio, self.features.stft)
            values = self.normalizer.apply(log_magnitude(result, self.features))
            mask = np.empty_like(values)
            self.model.eval()
            with torch.inference_mode():
                for start in range(0, len(values), self.frame_batch_size):
                    end = min(start + self.frame_batch_size, len(values))
                    windows = context_windows(values, np.arange(start, end), self.features.context_radius)
                    mask[start:end] = self.model(torch.from_numpy(windows)).cpu().numpy()
            enhanced = reconstruct_masked(result, mask)
            n_frames = len(values)
        return EnhancementResult(enhanced, self.method_id, {
            "checkpoint_weights_sha256": self.metadata["weights_sha256"],
            "checkpoint_schema": self.metadata["schema"], "features": self.features.to_dict(),
            "model": self.metadata["model"], "frame_batch_size": self.frame_batch_size,
            "processed_frames": n_frames, "silence_bypass": not np.any(audio.samples),
            "target_definition": self.metadata["conventions"]["target"],
            "warnings": ["Pilot-trained mask; speech quality and generalization not benchmarked."],
        })
