"""M3: compare two DSP strategies on shared observations, without evaluation metrics.

Demo gọi cùng enhance() cho cả hai algorithms. Không thay benchmark runner,
không tính SNR/timing và không đưa clean reference vào inference.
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
from speech_enhancement.core.contracts import AudioBuffer, Denoiser
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig, SpectralSubtractionDenoiser,
)
from speech_enhancement.methods.wiener import DEFAULT_GAIN_FLOOR, WienerConfig, WienerDenoiser
from speech_enhancement.noise.estimation import NoiseEstimationConfig
from speech_enhancement.transforms.stft import STFTConfig, stft
from speech_enhancement.visualization import plot_spectrogram, plot_waveform


def load_observation(path: Path, sample_rate: int) -> tuple[AudioBuffer, dict[str, object]]:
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
    parser.add_argument("--input", type=Path, help="WAV input; otherwise generate synthetic tone bursts.")
    parser.add_argument("--noise-mode", choices=["automatic", "manual"], default="automatic")
    parser.add_argument("--noise-reference", type=Path, help="Observed noise-only WAV for manual mode.")
    parser.add_argument("--output-dir", type=Path, help="New output directory; never overwrite an old run.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--gain-floor", type=float, default=DEFAULT_GAIN_FLOOR,
                        help="Common amplitude floor; subtraction uses beta=gain_floor**2, alpha=1.")
    parser.add_argument("--subtraction-temporal-smoothing", type=float, default=0.0,
                        help="Spectral Subtraction EMA coefficient in [0, 1).")
    parser.add_argument("--wiener-temporal-smoothing", type=float, default=0.0,
                        help="Wiener EMA coefficient in [0, 1).")
    parser.add_argument("--low-energy-fraction", type=float, default=0.2)
    parser.add_argument("--min-valid-frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.noise_mode == "automatic" and args.noise_reference is not None:
        parser.error("--noise-reference requires --noise-mode manual.")
    if args.noise_mode == "manual" and args.input is not None and args.noise_reference is None:
        parser.error("Manual mode on a real input requires --noise-reference.")
    if args.input is None and args.noise_reference is not None:
        parser.error("An observed WAV profile must be paired with an --input WAV.")

    try:
        transform_config = STFTConfig(sample_rate=args.sample_rate)
        noise_config = NoiseEstimationConfig(args.low_energy_fraction, args.min_valid_frames)
        wiener_config = WienerConfig(stft=transform_config, noise=noise_config,
                                     gain_floor=args.gain_floor,
                                     temporal_smoothing=args.wiener_temporal_smoothing)
        subtraction_config = SpectralSubtractionConfig(
            stft=transform_config, noise=noise_config,
            alpha=1.0, beta=wiener_config.gain_floor ** 2,
            temporal_smoothing=args.subtraction_temporal_smoothing,
        )
        # Đây là composition: tạo instances thật ở bên ngoài vòng gọi chung.
        # Không cần registry hoặc base class ép mọi algorithm dùng STFT.
        methods: dict[str, Denoiser] = {
            "spectral_subtraction": SpectralSubtractionDenoiser(subtraction_config),
            "wiener": WienerDenoiser(wiener_config),
        }
        configurations = {
            "spectral_subtraction": subtraction_config.to_dict(),
            "wiener": wiener_config.to_dict(),
        }
        profile = None
        profile_source = None
        if args.input is None:
            streams = np.random.SeedSequence(args.seed).spawn(2)
            input_rng, profile_rng = (np.random.default_rng(stream) for stream in streams)
            time = np.arange(2 * args.sample_rate) / args.sample_rate
            active = (time >= 0.5) & (time < 1.5)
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
                # Observation riêng, không truyền component noise đã cộng vào noisy.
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

        # Cùng object input/profile cho cả hai methods. Không có clean reference,
        # không normalize riêng, không căn chỉnh output theo thuật toán.
        results = {
            method_id: method.enhance(noisy, noise_reference=profile)
            for method_id, method in methods.items()
        }
    except (ValueError, TypeError, OSError, sf.LibsndfileError) as error:
        parser.error(str(error))

    report = {
        "comparison_kind": "shared_input_smoke_demo_not_quality_benchmark",
        "evaluation_framework_status": "available_shared_metrics",
        "source": source, "noise_reference": profile_source,
        "sample_rate": noisy.sample_rate, "n_samples": noisy.n_samples,
        "duration_seconds": noisy.duration_seconds,
        "common_amplitude_gain_floor": wiener_config.gain_floor,
        "methods": {
            method_id: {
                "method_id": result.method_id,
                "configuration": configurations[method_id], "diagnostics": result.diagnostics,
            } for method_id, result in results.items()
        },
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in
                     ["speech-enhancement-studio", "numpy", "scipy", "soundfile", "matplotlib"]},
    }
    if args.output_dir is None:
        parent = Path("artifacts/m3")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{args.noise_mode}-", dir=parent))
    else:
        output = args.output_dir
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--output-dir already exists; choose a new directory.")

    observations = {"noisy": noisy, **{key: value.audio for key, value in results.items()}}
    for label, audio in observations.items():
        save_wav(output / f"{label}.wav", audio)
        figure = plot_spectrogram(stft(audio, transform_config))
        figure.axes[0].set_title(f"{label.replace('_', ' ').title()} ({args.noise_mode})")
        figure.savefig(output / f"spectrogram_{label}.png", dpi=150)
        plt.close(figure)
    if profile is not None:
        save_wav(output / "noise_reference.wav", profile)

    figure = plot_waveform(noisy)
    axis = figure.axes[0]
    time = np.arange(noisy.n_samples) / noisy.sample_rate
    for method_id, result in results.items():
        axis.plot(time, result.audio.samples, linewidth=0.5, alpha=0.7,
                  label=method_id.replace('_', ' ').title())
    axis.set_title(f"Shared-input DSP comparison ({args.noise_mode})")
    axis.legend(loc="upper right")
    figure.savefig(output / "waveform.png", dpi=150)
    plt.close(figure)
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "output_dir": str(output.resolve()), "noise_mode": args.noise_mode,
        "sample_rate": noisy.sample_rate, "n_samples": noisy.n_samples,
        "method_ids": list(results), "evaluation_framework_status": "available_shared_metrics",
    }, indent=2))


if __name__ == "__main__":
    main()
