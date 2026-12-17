"""Immutable inference checkpoints: state_dict + JSON conventions/provenance."""

from __future__ import annotations

from pathlib import Path
import json

import torch

from ..data.archive import file_sha256
from ..data.pipeline import write_json
from .config import FeatureConfig, ModelConfig
from .features import FeatureNormalizer
from .model import TinyMaskMLP


CHECKPOINT_SCHEMA = "neural-spectral-mask-v1"
CONVENTIONS = {
    "features": "natural_log_max_magnitude_floor",
    "context_order": "oldest_to_newest_then_frequency",
    "context_boundary": "replicate_within_recording",
    "frames": "all_shared_STFT_frames_including_zero_boundary_padding",
    "target": "sqrt(clean_power/(clean_power+noise_power)); both_zero=0",
    "loss": "unweighted_mask_MSE",
    "normalization_fit_split": "train",
    "hidden_activation": "relu", "output_activation": "sigmoid",
    "reconstruction": "predicted_amplitude_mask_times_noisy_complex_STFT",
}


def save_checkpoint(
    directory: Path, model: TinyMaskMLP, features: FeatureConfig, model_config: ModelConfig,
    normalizer: FeatureNormalizer, *, provenance: dict[str, object]
) -> None:
    """Create a NEW checkpoint; do not overwrite an earlier selected model."""
    if normalizer.mean.size != features.n_bins:
        raise ValueError("Normalizer/model frequency bins mismatch.")
    directory.mkdir(parents=True, exist_ok=False)
    # Chỉ lưu weights/tensors, không pickle cả Python model object.
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Cannot checkpoint nonfinite weights.")
    with (directory / "weights.pt").open("xb") as stream:
        torch.save(state, stream)
    write_json(directory / "metadata.json", {
        "schema": CHECKPOINT_SCHEMA, "weights_sha256": file_sha256(directory / "weights.pt"),
        "features": features.to_dict(), "model": {"hidden_sizes": list(model_config.hidden_sizes)},
        "normalizer": normalizer.to_dict(), "conventions": CONVENTIONS,
        "provenance": provenance, "purpose": "inference; optimizer/resume state not stored",
    })


def load_checkpoint(directory: Path) -> tuple[TinyMaskMLP, FeatureConfig, FeatureNormalizer, dict[str, object]]:
    saved = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if saved.get("schema") != CHECKPOINT_SCHEMA or saved.get("conventions") != CONVENTIONS:
        raise ValueError("Unsupported checkpoint schema/conventions.")
    features = FeatureConfig.from_dict(saved["features"])
    model_config = ModelConfig(**saved["model"])
    normalizer = FeatureNormalizer.from_dict(saved["normalizer"])
    if normalizer.mean.size != features.n_bins:
        raise ValueError("Checkpoint normalization dimension mismatch.")
    weights = directory / "weights.pt"
    if file_sha256(weights) != saved["weights_sha256"]:
        raise ValueError("Checkpoint weights hash mismatch.")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or not state or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.float32
        or not torch.isfinite(value).all() for value in state.values()
    )):
        raise ValueError("Checkpoint must contain finite float32 state_dict tensors.")
    # Khởi tạo model để load không được làm thay đổi RNG của caller.
    with torch.random.fork_rng(devices=[]):
        model = TinyMaskMLP(features, model_config)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, features, normalizer, saved
