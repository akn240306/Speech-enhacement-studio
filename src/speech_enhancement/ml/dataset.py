"""M5 paired WAV -> frame records -> lazy context Dataset/DataLoader input."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..audio import load_wav
from ..data.archive import file_sha256
from ..data.pipeline import read_jsonl
from ..data.splits import audit_sources
from ..transforms.stft import stft
from .config import FeatureConfig
from .features import FeatureNormalizer, FrameRecord, context_windows, ideal_ratio_mask, log_magnitude


def dataset_provenance(root: Path) -> dict[str, object]:
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "verified" or run.get("schema_version") != "m5-v1":
        raise ValueError("Training requires a verified M5 dataset.")
    audit_sources(read_jsonl(root / "sources.jsonl"))
    rows = read_jsonl(root / "mixtures.jsonl")
    ids = [row["case_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs in mixture manifest.")
    return {
        "dataset_id": run["dataset_id"], "archive_sha256": run["archive_sha256"],
        "manifest_sha256": {name: file_sha256(root / name) for name in
                            ("run.json", "sources.jsonl", "mixtures.jsonl", "split_audit.json")},
        "terms": run["terms"], "upstream_test_usage": run["upstream_test_usage"],
        "split_identity_limitations": run["verification"]["split_audit"],
    }


def _case_path(root: Path, value: str) -> Path:
    if Path(value).is_absolute() or ".." in Path(value).parts or "\\" in value:
        raise ValueError("Unsafe case path.")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Case path escapes dataset root.")
    return path


def load_frame_records(
    root: Path, split: str, config: FeatureConfig, *, log: Callable[[str], None] | None = None
) -> list[FrameRecord]:
    """Chỉ mở paired WAV thuộc split được yêu cầu; không extract features test.

    Hash-check cả clean/noise/noisy và xác nhận quan hệ additive trước khi tạo
    target. Không resample ngầm để che dataset/config mismatch.
    """
    if split not in {"train", "validation"}:
        raise ValueError("M6 feature loading is restricted to train/validation.")
    dataset_provenance(root)
    sources = {r["source_id"]: r for r in read_jsonl(root / "sources.jsonl")}
    rows = [r for r in read_jsonl(root / "mixtures.jsonl") if r["split"] == split]
    if not rows:
        raise ValueError(f"No {split} cases available.")
    records = []
    for index, row in enumerate(rows):
        audio = {}
        for role in ("clean", "noise", "noisy"):
            path = _case_path(root, row[f"{role}_path"])
            if file_sha256(path) != row[f"{role}_sha256"]:
                raise ValueError(f"Paired WAV hash mismatch: {row['case_id']}/{role}")
            audio[role] = load_wav(path, target_sample_rate=None)
            if (audio[role].sample_rate != config.stft.sample_rate
                    or audio[role].n_samples != row["n_samples"]):
                raise ValueError("Paired waveform rate/length mismatch.")
        for role in ("clean", "noise"):
            source = sources[row[f"{role}_source_id"]]
            if source["role"] != role or source["split"] != split:
                raise ValueError("Case references a source from another split/role.")
        if not np.array_equal(audio["noisy"].samples, audio["clean"].samples + audio["noise"].samples):
            raise ValueError("Paired data violates noisy = clean + scaled_noise.")
        transforms = {role: stft(value, config.stft) for role, value in audio.items()}
        records.append(FrameRecord(
            row["case_id"], split, log_magnitude(transforms["noisy"], config),
            ideal_ratio_mask(transforms["clean"], transforms["noise"]),
        ))
        if log is not None and ((index + 1) % 50 == 0 or index + 1 == len(rows)):
            log(f"Features {split}: {index + 1}/{len(rows)} recordings")
    return records


class FrameDataset(Dataset):
    """Cache (T,F) arrays; tạo vector context khi lấy mẫu, không cache (T,5F)."""

    def __init__(self, records: Sequence[FrameRecord], normalizer: FeatureNormalizer, config: FeatureConfig):
        if not records or len({r.split for r in records}) != 1:
            raise ValueError("A frame dataset must contain one nonempty split.")
        if len({r.case_id for r in records}) != len(records):
            raise ValueError("Duplicate recording IDs.")
        if records[0].split == "train" and set(normalizer.fit_case_ids) != {r.case_id for r in records}:
            raise ValueError("Training normalizer provenance mismatch.")
        if records[0].split == "validation" and set(normalizer.fit_case_ids) & {r.case_id for r in records}:
            raise ValueError("Validation IDs appear in normalization fitting.")
        self.records = tuple(records)
        self.config = config
        self.normalized = tuple(normalizer.apply(r.features) for r in records)
        self.ends = np.cumsum([r.features.shape[0] for r in records]).tolist()

    def __len__(self) -> int:
        return self.ends[-1]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError("Frame index out of bounds.")
        recording = bisect_right(self.ends, index)
        local = index - (self.ends[recording - 1] if recording else 0)
        features = context_windows(self.normalized[recording], np.array([local]), self.config.context_radius)[0]
        # from_numpy trên readonly target gây warning/undefined writes; copy hàng nhỏ.
        target = self.records[recording].targets[local].copy()
        return torch.from_numpy(features), torch.from_numpy(target)
