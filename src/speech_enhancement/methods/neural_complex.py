"""Waveform adapter for the complex-mask baseline, with lazy optional ML imports."""

from pathlib import Path

import numpy as np

from ..core.contracts import AudioBuffer, EnhancementResult, validate_audio_buffer
from ..ml.config import positive_int
from ..ml.features import context_windows
from ..ml_complex.config import FEATURES, METHOD_ID
from ..ml_complex.features import complex_features
from ..transforms.stft import istft, stft


class ComplexNeuralSpectralMaskDenoiser:
    method_id = METHOD_ID

    def __init__(self, checkpoint: str | Path, *, frame_batch_size: int = 512) -> None:
        positive_int(frame_batch_size, "frame_batch_size")
        try:
            from ..ml_complex.checkpoint import load_checkpoint
        except ModuleNotFoundError as error:
            if error.name == "torch":
                raise ImportError("Complex masking requires the optional ML environment.") from error
            raise
        self.checkpoint = Path(checkpoint).resolve()
        self.model, self.normalizer, self.metadata = load_checkpoint(self.checkpoint)
        self.features = FEATURES
        self.frame_batch_size = frame_batch_size

    def enhance(self, audio: AudioBuffer, *, noise_reference: AudioBuffer | None = None) -> EnhancementResult:
        validate_audio_buffer(audio)
        if noise_reference is not None:
            raise ValueError("Complex masking uses only noisy audio; omit noise_reference.")
        if audio.sample_rate != self.features.stft.sample_rate:
            raise ValueError("Audio/checkpoint sample rates must match; resample explicitly.")
        silent = not np.any(audio.samples)
        if silent:
            enhanced = AudioBuffer(audio.samples.copy(), audio.sample_rate)
            n_frames = 0
        else:
            import torch

            from ..ml_complex.losses import masked_spectrum

            result = stft(audio, self.features.stft)
            original = result.spectrum.T.astype(np.complex64)
            features = self.normalizer.apply(complex_features(result))
            n_frames = len(features)
            estimated = np.empty_like(original)
            self.model.eval()
            with torch.inference_mode():
                for start in range(0, n_frames, self.frame_batch_size):
                    end = min(start + self.frame_batch_size, n_frames)
                    windows = context_windows(features, np.arange(start, end), self.features.context_radius)
                    noisy = original[start:end]
                    spectrum = masked_spectrum(
                        self.model(torch.from_numpy(windows)),
                        torch.from_numpy(noisy.real), torch.from_numpy(noisy.imag),
                    )
                    estimated[start:end] = spectrum.numpy()
            enhanced = istft(result, spectrum=estimated.T)
        return EnhancementResult(enhanced, self.method_id, {
            "checkpoint_weights_sha256": self.metadata["weights_sha256"],
            "checkpoint_schema": self.metadata["schema"],
            "features": self.metadata["features"],
            "model": self.metadata["model"],
            "frame_batch_size": self.frame_batch_size,
            "processed_frames": n_frames,
            "silence_bypass": silent,
        })
