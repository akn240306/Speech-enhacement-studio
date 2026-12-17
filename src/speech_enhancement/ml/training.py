"""CPU pilot training: train-only statistics, validation selection, no test scores."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from importlib import metadata
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from ..data.archive import file_sha256
from ..data.pipeline import write_json, write_jsonl
from .checkpoint import load_checkpoint, save_checkpoint
from .config import TrainingConfig
from .dataset import FrameDataset, dataset_provenance, load_frame_records
from .features import FeatureNormalizer, FrameRecord, context_windows
from .model import TinyMaskMLP


@contextmanager
def training_runtime(config: TrainingConfig):
    """Thiết lập RNG/threads cho training, trả lại trạng thái caller khi xong.

    Torch khởi tạo weights và shuffle DataLoader là các RNG được dùng. Feature
    extraction không dùng random NumPy/Python nên không đổi global RNG đó.
    """
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_num_threads(config.num_threads)
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(config.seed)
            yield
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)


def evaluate_mask_mse(
    model: TinyMaskMLP, records: Sequence[FrameRecord], normalizer: FeatureNormalizer,
    config: TrainingConfig,
) -> float:
    """Mean MSE per recording rồi mean recordings; không phải speech-quality metric."""
    if not records:
        raise ValueError("Cannot evaluate an empty recording list.")
    model.eval()
    recording_losses = []
    with torch.inference_mode():
        for record in records:
            normalized = normalizer.apply(record.features)
            squared_error = 0.0
            for start in range(0, len(normalized), config.batch_size):
                end = min(start + config.batch_size, len(normalized))
                windows = context_windows(normalized, np.arange(start, end), config.features.context_radius)
                predicted = model(torch.from_numpy(windows))
                target = torch.from_numpy(record.targets[start:end].copy())
                squared_error += float(torch.sum((predicted - target) ** 2, dtype=torch.float64))
            recording_losses.append(squared_error / record.targets.size)
    value = float(np.mean(recording_losses))
    if not math.isfinite(value):
        raise ValueError("Nonfinite mask loss during evaluation.")
    return value


def train(
    dataset_root: Path, output: Path, config: TrainingConfig, *,
    log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    """Run from fresh initialization; each improving checkpoint has a new path.

    Không load optimizer state từ smoke/pilot trước. Khi hết budget giữa epoch,
    bỏ model đang cập nhật dở và giữ checkpoint của epoch hoàn chỉnh tốt nhất.
    """
    if output.exists():
        raise FileExistsError("Training output already exists; choose a new directory.")
    provenance = dataset_provenance(dataset_root)
    output.mkdir(parents=True, exist_ok=False)
    try:
        training = load_frame_records(dataset_root, "train", config.features, log=log)
        validation = load_frame_records(dataset_root, "validation", config.features, log=log)
        if {r.case_id for r in training} & {r.case_id for r in validation}:
            raise ValueError("Train/validation IDs overlap.")
        normalizer = FeatureNormalizer.fit(training, config.features)
        dataset = FrameDataset(training, normalizer, config.features)
        # Kiểm tra normalization provenance cả ở phía validation.
        FrameDataset(validation, normalizer, config.features)
        package = Path(__file__).resolve().parents[1]
        implementation = {str(p.relative_to(package)): file_sha256(p)
                          for p in sorted((package / "ml").glob("*.py"))}
        for name in ("methods/neural.py", "transforms/stft.py", "audio.py", "core/contracts.py"):
            implementation[name] = file_sha256(package / name)
        ml_lock = package.parents[1] / "requirements-ml-linux-64.txt"
        common_provenance = {
            "dataset": provenance, "training_config": config.to_dict(),
            "training_case_ids": [r.case_id for r in training],
            "validation_case_ids": [r.case_id for r in validation],
            "test_usage": "no test waveform features, loss, tuning, or model selection",
            "implementation_sha256": implementation,
            "ml_lock_sha256": file_sha256(ml_lock) if ml_lock.is_file() else None,
            "versions": {name: metadata.version(name) for name in
                         ("speech-enhancement-studio", "torch", "numpy", "scipy", "soundfile")},
            "python": platform.python_version(), "device": "cpu",
            "num_threads": config.num_threads, "deterministic_algorithms": True,
        }
        with training_runtime(config):
            model = TinyMaskMLP(config.features, config.model)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            generator = torch.Generator().manual_seed(config.seed)
            loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                                generator=generator, num_workers=0, drop_last=False)
            start_time = clock()
            baseline_train = evaluate_mask_mse(model, training, normalizer, config)
            baseline_validation = evaluate_mask_mse(model, validation, normalizer, config)
            history = [{"epoch": 0, "train_mask_mse": baseline_train,
                        "validation_mask_mse": baseline_validation, "online_train_mask_mse": None}]
            log(f"Epoch 0: train={baseline_train:.6f}, validation={baseline_validation:.6f}")
            best_loss = float("inf")
            best_epoch = None
            best_directory = None
            stale = 0
            stop_reason = "max_epochs"
            for epoch in range(1, config.epochs + 1):
                if clock() - start_time >= config.max_seconds:
                    stop_reason = "time_budget"
                    break
                model.train()
                online_sum = 0.0
                visited = 0
                partial_epoch = False
                for features, target in loader:
                    if clock() - start_time >= config.max_seconds:
                        partial_epoch = True
                        stop_reason = "time_budget"
                        break
                    optimizer.zero_grad(set_to_none=True)
                    predicted = model(features)
                    loss = functional.mse_loss(predicted, target)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss.")
                    # loss -> gradient -> optimizer: backward chưa tự thay weights.
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise ValueError("Missing or nonfinite gradients.")
                    optimizer.step()
                    online_sum += float(loss.detach()) * len(features)
                    visited += len(features)
                if partial_epoch:
                    break
                train_loss = evaluate_mask_mse(model, training, normalizer, config)
                validation_loss = evaluate_mask_mse(model, validation, normalizer, config)
                history.append({"epoch": epoch, "train_mask_mse": train_loss,
                                "validation_mask_mse": validation_loss,
                                "online_train_mask_mse": online_sum / visited})
                log(f"Epoch {epoch}: train={train_loss:.6f}, validation={validation_loss:.6f}")
                if validation_loss < best_loss:
                    best_loss, best_epoch, stale = validation_loss, epoch, 0
                    best_directory = output / f"checkpoint-epoch-{epoch:03d}"
                    save_checkpoint(best_directory, model, config.features, config.model, normalizer,
                                    provenance={**common_provenance, "epoch": epoch,
                                                "validation_mask_mse": validation_loss})
                else:
                    stale += 1
                if stale >= config.patience:
                    stop_reason = "early_stopping"
                    break
            if best_directory is None:
                raise TimeoutError("Training budget ended before a complete trained epoch; no selected checkpoint.")
            selected_model, _, selected_normalizer, saved = load_checkpoint(best_directory)
            reloaded_loss = evaluate_mask_mse(selected_model, validation, selected_normalizer, config)
            if not math.isclose(reloaded_loss, best_loss, rel_tol=0, abs_tol=1e-10):
                raise ValueError("Reloaded checkpoint does not preserve validation loss.")
            elapsed = clock() - start_time
            report = {
                "schema": "m6-training-v1", "status": "completed", "config": config.to_dict(),
                "provenance": common_provenance, "history": history,
                "best_epoch": best_epoch, "best_validation_mask_mse": best_loss,
                "selected_checkpoint": best_directory.name,
                "checkpoint_weights_sha256": saved["weights_sha256"],
                "reloaded_validation_mask_mse": reloaded_loss,
                "completed_epochs": len(history) - 1, "stop_reason": stop_reason,
                "training_wall_seconds_including_validation_checkpointing": elapsed,
                "wall_time_excludes": "WAV validation/STFT/normalization preparation before model initialization",
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "frame_counts": {"train": len(dataset), "validation": sum(len(r.features) for r in validation)},
                "evaluation_framework_status": "pending_member_2", "speech_quality_evaluated": False,
            }
        # Kiểm tra manifests không đổi trong lúc train; không đụng WAV của test set.
        if dataset_provenance(dataset_root) != provenance:
            raise ValueError("Dataset manifests changed during training.")
        write_jsonl(output / "history.jsonl", history)
        write_json(output / "run.json", report)
        return report
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise
