"""M2: waveform -> noise estimate -> Spectral Subtraction -> new WAV/plots.

Không tính SNR trong demo: Evaluation Framework thuộc phần việc thành viên 2.
Synthetic input là tone bursts + noise, không phải bản ghi speech thực tế.
"""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig, SpectralSubtractionDenoiser,
)
from speech_enhancement.noise.estimation import NoiseEstimationConfig
from speech_enhancement.transforms.stft import STFTConfig, stft
from speech_enhancement.visualization import plot_spectrogram, plot_waveform


def load_observation(path: Path, sample_rate: int) -> tuple[AudioBuffer, dict[str, object]]:
    """Keep the original file information alongside explicit preprocessing."""
    original = sf.info(path)
    return load_wav(path, target_sample_rate=sample_rate), {
        "kind": "wav", "path": str(path.resolve()),
        "original_sample_rate": original.samplerate,
        "original_channels": original.channels,
        "original_n_samples_per_channel": original.frames,
        "original_subtype": original.subtype, "mono_policy": "mean",
        "target_sample_rate": sample_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="WAV input; omit to generate synthetic tone bursts.")
    parser.add_argument("--noise-mode", choices=["automatic", "manual"], default="automatic")
    parser.add_argument("--noise-reference", type=Path, help="Observed noise-only WAV for manual mode.")
    parser.add_argument("--output-dir", type=Path, help="New directory only; existing outputs are refused.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.02, help="Floor fraction of noisy POWER.")
    parser.add_argument("--temporal-smoothing", type=float, default=0.0,
                        help="EMA coefficient for amplitude gain in [0, 1); 0 disables smoothing.")
    parser.add_argument("--low-energy-fraction", type=float, default=0.2)
    parser.add_argument("--min-valid-frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.noise_mode == "automatic" and args.noise_reference is not None:
        parser.error("--noise-reference requires --noise-mode manual.")
    if args.noise_mode == "manual" and args.input is not None and args.noise_reference is None:
        parser.error("Manual mode on a real input requires --noise-reference.")
    # Không ghép profile tự tạo với file thật: không biết amplitude/noise conditions.
    if args.input is None and args.noise_reference is not None:
        parser.error("An observed WAV profile must be paired with an --input WAV.")

    try:
        config = SpectralSubtractionConfig(
            stft=STFTConfig(sample_rate=args.sample_rate),
            noise=NoiseEstimationConfig(args.low_energy_fraction, args.min_valid_frames),
            alpha=args.alpha, beta=args.beta,
            temporal_smoothing=args.temporal_smoothing,
        )
        profile = None
        profile_source = None
        if args.input is None:
            streams = np.random.SeedSequence(args.seed).spawn(2)
            input_rng, profile_rng = (np.random.default_rng(stream) for stream in streams)
            time = np.arange(2 * args.sample_rate) / args.sample_rate
            active = (time >= 0.5) & (time < 1.5)
            # Các khoảng nghỉ đầu/cuối giúp minh họa giả định automatic mode.
            tones = active * (
                0.3 * np.sin(2 * np.pi * 0.03125 * args.sample_rate * time)
                + 0.1 * np.sin(2 * np.pi * 0.09375 * args.sample_rate * time)
            )
            noisy = AudioBuffer(
                (tones + 0.05 * input_rng.standard_normal(time.size)).astype(np.float32),
                args.sample_rate,
            )
            source = {
                "kind": "synthetic_tone_bursts_plus_noise_not_speech", "seed": args.seed,
                "random_stream": 0, "noise_std": 0.05,
                "active_interval_seconds": [0.5, 1.5],
                "tone_frequencies_hz": [0.03125 * args.sample_rate, 0.09375 * args.sample_rate],
            }
            if args.noise_mode == "manual":
                # Quan sát độc lập, cùng noise distribution/amplitude. Không dùng
                # lại chính mảng noise đã cộng vào noisy như một oracle estimate.
                profile = AudioBuffer(
                    (0.05 * profile_rng.standard_normal(args.sample_rate)).astype(np.float32),
                    args.sample_rate,
                )
                profile_source = {
                    "kind": "independent_synthetic_noise_observation", "seed": args.seed,
                    "random_stream": 1, "noise_std": 0.05, "duration_seconds": 1.0,
                }
        else:
            noisy, source = load_observation(args.input, args.sample_rate)
            if args.noise_reference is not None:
                profile, profile_source = load_observation(args.noise_reference, args.sample_rate)

        result = SpectralSubtractionDenoiser(config).enhance(noisy, noise_reference=profile)
    except (ValueError, TypeError, OSError, sf.LibsndfileError) as error:
        parser.error(str(error))

    report = {
        "source": source, "noise_reference": profile_source,
        "sample_rate": noisy.sample_rate, "n_samples": noisy.n_samples,
        "duration_seconds": noisy.duration_seconds,
        "method_id": result.method_id, "diagnostics": result.diagnostics,
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in
                     ["speech-enhancement-studio", "numpy", "scipy", "soundfile", "matplotlib"]},
    }
    if args.output_dir is None:
        parent = Path("artifacts/m2")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{args.noise_mode}-", dir=parent))
    else:
        output = args.output_dir
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--output-dir already exists; choose a new directory.")

    save_wav(output / "noisy.wav", noisy)
    save_wav(output / "enhanced.wav", result.audio)
    if profile is not None:
        save_wav(output / "noise_reference.wav", profile)
    waveform = plot_waveform(noisy, comparison=result.audio, comparison_label="Enhanced")
    # Enhanced - noisy không phải error so với clean reference.
    waveform.axes[1].set_ylabel("Amplitude difference")
    waveform.savefig(output / "waveform.png", dpi=150)
    plt.close(waveform)
    for label, audio in (("noisy", noisy), ("enhanced", result.audio)):
        figure = plot_spectrogram(stft(audio, config.stft))
        figure.axes[0].set_title(f"{label.capitalize()} STFT magnitude ({args.noise_mode})")
        figure.savefig(output / f"spectrogram_{label}.png", dpi=150)
        plt.close(figure)
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output_dir": str(output.resolve()), **report}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
