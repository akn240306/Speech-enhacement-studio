"""Deterministic CPU training with validation-only checkpoint selection."""

from collections.abc import Callable
from importlib import metadata
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.archive import file_sha256
from ..data.pipeline import write_json, write_jsonl
from ..ml.config import ModelConfig, TrainingConfig
from ..ml.dataset import dataset_provenance
from ..ml.training import training_runtime
from .checkpoint import load_checkpoint, save_checkpoint
from .config import FEATURES, N_BINS
from .dataset import ComplexFrameDataset, load_frame_records
from .features import fit_normalizer
from .losses import complex_spectrum_mse, spectrum_squared_error
from .model import ComplexMaskMLP


def evaluate_spectrum_mse(model: ComplexMaskMLP, dataset: ComplexFrameDataset, batch_size: int) -> float:
    """Mean over time/frequency bins in each recording, then mean over recordings."""
    model.eval()
    recording_losses = []
    with torch.inference_mode():
        for index, record in enumerate(dataset.records):
            n_frames = len(record.features)
            total = 0.0
            for start in range(0, n_frames, batch_size):
                centers = np.arange(start, min(start + batch_size, n_frames))
                features, *spectra = dataset.batch(index, centers)
                errors = spectrum_squared_error(model(features), *spectra)
                total += float(errors.sum(dtype=torch.float64))
            recording_losses.append(total / (n_frames * N_BINS))
    return math.fsum(recording_losses) / len(recording_losses)


def train(
    dataset_root: Path, output: Path, config: TrainingConfig = TrainingConfig(), *,
    log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    if config.features != FEATURES or config.model != ModelConfig():
        raise ValueError("Complex baseline requires the fixed STFT, features and 128/128 hidden layers.")
    if output.exists():
        raise FileExistsError("Training output already exists; choose a new directory.")
    provenance = dataset_provenance(dataset_root)
    output.mkdir(parents=True, exist_ok=False)
    try:
        train_records = load_frame_records(dataset_root, "train", log=log)
        validation_records = load_frame_records(dataset_root, "validation", log=log)
        normalizer = fit_normalizer(train_records)
        training = ComplexFrameDataset(train_records, normalizer)
        validation = ComplexFrameDataset(validation_records, normalizer)
        package = Path(__file__).resolve().parents[1]
        implementation = [
            *sorted((package / "ml_complex").glob("*.py")),
            *(package / name for name in ("ml/config.py", "ml/features.py", "ml/dataset.py", "ml/training.py",
                                          "methods/neural_complex.py", "transforms/stft.py", "audio.py",
                                          "core/contracts.py")),
        ]
        lock_path = package.parents[1] / "requirements-ml-linux-64.txt"
        run_provenance = {
            "dataset": provenance,
            "training_config": config.to_dict(),
            "training_case_ids": list(normalizer.fit_case_ids),
            "validation_case_ids": [record.case_id for record in validation_records],
            "test_usage": "no test waveform features, loss, tuning, or model selection",
            "implementation_sha256": {str(path.relative_to(package)): file_sha256(path) for path in implementation},
            "ml_lock_sha256": file_sha256(lock_path) if lock_path.is_file() else None,
            "versions": {name: metadata.version(name) for name in ("torch", "numpy", "scipy", "soundfile")},
            "python": platform.python_version(), "device": "cpu",
            "num_threads": config.num_threads, "deterministic_algorithms": True,
        }
        with training_runtime(config):
            model = ComplexMaskMLP()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            generator = torch.Generator().manual_seed(config.seed)
            loader = DataLoader(training, batch_size=config.batch_size, shuffle=True, generator=generator)
            start_time = clock()
            history = []
            best_loss = float("inf")
            best_directory = None
            best_epoch = None
            stale_epochs = 0
            stop_reason = "max_epochs"
            for epoch in range(config.epochs + 1):
                if epoch:
                    online_total = 0.0
                    seen_frames = 0
                    model.train()
                    for features, *spectra in loader:
                        if clock() - start_time >= config.max_seconds:
                            break
                        optimizer.zero_grad(set_to_none=True)
                        loss = complex_spectrum_mse(model(features), *spectra)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite complex training loss.")
                        loss.backward()
                        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise ValueError("Missing or nonfinite complex training gradients.")
                        optimizer.step()
                        online_total += float(loss.detach()) * len(features)
                        seen_frames += len(features)
                    if seen_frames != len(training):
                        stop_reason = "time_budget"
                        break
                train_loss = evaluate_spectrum_mse(model, training, config.batch_size)
                validation_loss = evaluate_spectrum_mse(model, validation, config.batch_size)
                history.append({
                    "epoch": epoch, "train_complex_spectrum_mse": train_loss,
                    "validation_complex_spectrum_mse": validation_loss,
                    "online_train_complex_spectrum_mse": online_total / seen_frames if epoch else None,
                })
                log(f"Epoch {epoch}: train={train_loss:.8g}, validation={validation_loss:.8g}")
                if epoch == 0:
                    continue
                if validation_loss < best_loss:
                    best_epoch, best_loss, stale_epochs = epoch, validation_loss, 0
                    best_directory = output / f"checkpoint-epoch-{epoch:03d}"
                    save_checkpoint(best_directory, model, normalizer, provenance={
                        **run_provenance, "epoch": epoch, "validation_complex_spectrum_mse": validation_loss,
                    })
                else:
                    stale_epochs += 1
                    if stale_epochs >= config.patience:
                        stop_reason = "early_stopping"
                        break
            if best_directory is None:
                raise TimeoutError("Training budget ended before a complete trained epoch.")
            selected_model, selected_normalizer, saved = load_checkpoint(best_directory)
            reloaded = evaluate_spectrum_mse(selected_model, ComplexFrameDataset(
                validation_records, selected_normalizer,
            ), config.batch_size)
            if not math.isclose(reloaded, best_loss, rel_tol=0, abs_tol=1e-10):
                raise ValueError("Reloaded complex checkpoint does not preserve validation loss.")
            report = {
                "schema": "complex-mask-training-v1", "status": "completed",
                "config": config.to_dict(), "provenance": run_provenance, "history": history,
                "best_epoch": best_epoch, "best_validation_complex_spectrum_mse": best_loss,
                "selected_checkpoint": best_directory.name,
                "checkpoint_weights_sha256": saved["weights_sha256"],
                "reloaded_validation_complex_spectrum_mse": reloaded,
                "completed_epochs": len(history) - 1, "stop_reason": stop_reason,
                "training_wall_seconds_including_validation_checkpointing": clock() - start_time,
                "wall_time_excludes": "WAV validation/STFT/normalization preparation before model initialization",
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "frame_counts": {"train": len(training), "validation": len(validation)},
                "speech_quality_evaluated": False,
            }
        if dataset_provenance(dataset_root) != provenance:
            raise ValueError("Dataset manifests changed during training.")
        write_jsonl(output / "history.jsonl", history)
        write_json(output / "run.json", report)
        return report
    except Exception as error:
        write_json(output / "failure.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
        })
        raise
