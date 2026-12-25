"""Denoise a WAV using a complex-mask checkpoint and shared audio preprocessing."""

import argparse
from pathlib import Path

from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.data.archive import file_sha256
from speech_enhancement.data.pipeline import write_json
from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
from speech_enhancement.ml.config import positive_int


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-batch-size", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    try:
        import torch

        positive_int(args.num_threads, "num_threads")
        summary_path = args.output.with_suffix(".json")
        if args.output.suffix.lower() != ".wav":
            raise ValueError("Output path must end in .wav.")
        if args.output.exists() or summary_path.exists():
            raise FileExistsError("Output WAV or JSON already exists; choose a new path.")
        torch.set_num_threads(args.num_threads)
        denoiser = ComplexNeuralSpectralMaskDenoiser(args.checkpoint, frame_batch_size=args.frame_batch_size)
        before = file_sha256(args.input)
        audio = load_wav(args.input, target_sample_rate=denoiser.features.stft.sample_rate)
        result = denoiser.enhance(audio)
        if file_sha256(args.input) != before:
            raise ValueError("Input file changed during inference.")
        save_wav(args.output, result.audio)
        write_json(summary_path, {
            "method_id": result.method_id, "input_sha256": before,
            "sample_rate": result.audio.sample_rate, "n_samples": result.audio.n_samples,
            "output_sha256": file_sha256(args.output), "diagnostics": result.diagnostics,
            "speech_quality_evaluated": False,
        })
        print(f"Enhanced WAV: {args.output.resolve()}")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
