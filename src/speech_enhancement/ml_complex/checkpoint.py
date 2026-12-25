"""Inference-only checkpoints with explicit, independently versioned conventions."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from ..data.archive import file_sha256
from ..ml.features import FeatureNormalizer
from .config import FEATURE_ORDER, FEATURE_WIDTH, FEATURES, HIDDEN_SIZES, INPUT_WIDTH, OUTPUT_WIDTH
from .model import ComplexMaskMLP

CHECKPOINT_SCHEMA = "complex-neural-spectral-mask-v1"
ARCHITECTURE = {
    "layer_sizes": [INPUT_WIDTH, *HIDDEN_SIZES, OUTPUT_WIDTH],
    "hidden_activation": "relu",
    "output_activation": "linear",
    "dtype": "float32",
}
CONVENTIONS = {
    "feature_order": list(FEATURE_ORDER),
    "log_magnitude": "natural_log(max(abs(noisy), log_floor))",
    "context_order": "oldest_to_newest_then_feature",
    "context_boundary": "replicate_within_recording",
    "frames": "all_shared_STFT_frames_including_zero_boundary_padding",
    "normalization_fit_split": "train",
    "mask_order": ["real", "imaginary"],
    "reconstruction": "complex_mask_times_original_noisy_STFT",
    "real_endpoints": "project_estimated_DC_and_Nyquist_to_real",
    "loss": "mean(abs(estimated_clean_complex_STFT - clean_complex_STFT)^2)",
    "selection": "mean_of_per_recording_validation_complex_spectrum_MSE",
}


def _validate_normalizer(normalizer: FeatureNormalizer) -> None:
    if (normalizer.mean.size != FEATURE_WIDTH or np.any(normalizer.std < np.float32(FEATURES.std_floor))
            or type(normalizer.n_frames) is not int
            or any(not isinstance(case_id, str) or not case_id for case_id in normalizer.fit_case_ids)):
        raise ValueError("Invalid checkpoint complex normalization statistics.")


def _validate_weights(state: object) -> None:
    if not isinstance(state, dict) or not state or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.float32
        or value.layout != torch.strided or not torch.isfinite(value).all()
        for value in state.values()
    ):
        raise ValueError("Complex checkpoint requires finite float32 state_dict tensors.")


def save_checkpoint(
    directory: Path, model: ComplexMaskMLP, normalizer: FeatureNormalizer, *,
    provenance: dict[str, object],
) -> None:
    _validate_normalizer(normalizer)
    if not isinstance(model, ComplexMaskMLP):
        raise TypeError("Expected a complex-mask model.")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    _validate_weights(state)
    metadata = {
        "schema": CHECKPOINT_SCHEMA,
        "features": FEATURES.to_dict(),
        "model": ARCHITECTURE,
        "normalizer": normalizer.to_dict(),
        "conventions": CONVENTIONS,
        "provenance": provenance,
        "purpose": "inference; optimizer/resume state not stored",
    }
    json.dumps(metadata, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    weights = directory / "weights.pt"
    with weights.open("xb") as stream:
        torch.save(state, stream)
    metadata["weights_sha256"] = file_sha256(weights)
    with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_checkpoint(directory: Path) -> tuple[ComplexMaskMLP, FeatureNormalizer, dict[str, object]]:
    saved = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Expected a complex-mask checkpoint; IRM checkpoints use a separate schema.")
    if (saved.get("features") != FEATURES.to_dict() or saved.get("model") != ARCHITECTURE
            or saved.get("conventions") != CONVENTIONS or not isinstance(saved.get("provenance"), dict)):
        raise ValueError("Unsupported complex checkpoint configuration or conventions.")
    try:
        normalizer = FeatureNormalizer.from_dict(saved["normalizer"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid checkpoint complex normalization statistics.") from error
    _validate_normalizer(normalizer)
    # Verify the same bytes passed to the deserializer, even if the file changes.
    weights = (directory / "weights.pt").read_bytes()
    if sha256(weights).hexdigest() != saved.get("weights_sha256"):
        raise ValueError("Checkpoint weights hash mismatch.")
    try:
        state = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError("Cannot read complex checkpoint weights.") from error
    _validate_weights(state)
    with torch.random.fork_rng(devices=[]):
        model = ComplexMaskMLP()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, normalizer, saved
