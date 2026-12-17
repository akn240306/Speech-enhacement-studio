"""M1 demo: WAV/synthetic input -> STFT -> iSTFT -> new WAV and PNG figures."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import tempfile

import matplotlib

# Demo lưu ảnh để chạy được cả trên máy không mở desktop.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.transforms.stft import STFTConfig, istft, stft
from speech_enhancement.visualization import plot_spectrogram, plot_waveform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional WAV input; otherwise create a synthetic signal.")
    parser.add_argument("--output-dir", type=Path, help="New output directory; must not already exist.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--duration", type=float, default=2.0, help="Synthetic duration in seconds.")
    parser.add_argument("--seed", type=int, default=0, help="Synthetic noise seed.")
    args = parser.parse_args()
    config = STFTConfig(sample_rate=args.sample_rate)

    if args.input is None:
        if not np.isfinite(args.duration) or args.duration <= 0:
            parser.error("--duration must be positive and finite.")
        n_samples = max(1, round(args.duration * args.sample_rate))
        time = np.arange(n_samples, dtype=np.float64) / args.sample_rate
        rng = np.random.default_rng(args.seed)
        # Hai tones luôn dưới Nyquist, kể cả khi đổi sample rate.
        frequencies = (0.03 * args.sample_rate, 0.12 * args.sample_rate)
        envelope = np.sin(np.pi * time / args.duration) ** 2
        samples = envelope * (
            0.45 * np.sin(2 * np.pi * frequencies[0] * time)
            + 0.15 * np.sin(2 * np.pi * frequencies[1] * time)
        ) + 0.02 * rng.standard_normal(n_samples)
        audio = AudioBuffer(samples.astype(np.float32), args.sample_rate)
        source = {"kind": "synthetic_tones_plus_noise", "seed": args.seed,
                  "requested_duration_seconds": args.duration,
                  "tone_frequencies_hz": list(frequencies)}
    else:
        original = sf.info(args.input)
        audio = load_wav(args.input, target_sample_rate=args.sample_rate)
        source = {
            "kind": "wav",
            "path": str(args.input.resolve()),
            "original_sample_rate": original.samplerate,
            "original_channels": original.channels,
            "original_n_samples_per_channel": original.frames,
            "original_subtype": original.subtype,
            "mono_policy": "mean",
        }

    transformed = stft(audio, config)
    reconstructed = istft(transformed)
    error = reconstructed.samples.astype(np.float64) - audio.samples.astype(np.float64)
    report = {
        "source": source,
        "sample_rate": audio.sample_rate,
        "n_samples": audio.n_samples,
        "duration_seconds": audio.duration_seconds,
        "stft_config": config.to_dict(),
        "spectrum_shape": list(transformed.spectrum.shape),
        "original_length": transformed.original_length,
        "analysis_length": transformed.analysis_length,
        "fully_observed_frames": int(transformed.valid_frame_mask.sum()),
        "max_abs_reconstruction_error_float32": float(np.max(np.abs(error))),
        "rms_reconstruction_error_float32": float(np.sqrt(np.mean(error ** 2))),
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in
                     ["speech-enhancement-studio", "numpy", "scipy", "soundfile", "matplotlib"]},
    }
    if args.output_dir is None:
        parent = Path("artifacts/m1")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    else:
        output = args.output_dir
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--output-dir already exists; choose a new directory.")

    save_wav(output / "reconstructed.wav", reconstructed)
    waveform = plot_waveform(audio, comparison=reconstructed, comparison_label="STFT/iSTFT")
    spectrogram = plot_spectrogram(transformed)
    waveform.savefig(output / "waveform.png", dpi=150)
    spectrogram.savefig(output / "spectrogram.png", dpi=150)
    plt.close(waveform)
    plt.close(spectrogram)
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output_dir": str(output.resolve()), **report}, indent=2))


if __name__ == "__main__":
    main()
