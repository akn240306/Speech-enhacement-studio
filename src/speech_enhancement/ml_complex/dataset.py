"""Verified M5 pairs and recording-local context for the complex-mask model."""

from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..ml.dataset import iter_paired_waveforms
from ..ml.features import FeatureNormalizer, context_windows
from ..transforms.stft import stft
from .config import FEATURE_WIDTH, FEATURES
from .features import ComplexFrameRecord, complex_features


def load_frame_records(root: Path, split: str, *, log=None) -> list[ComplexFrameRecord]:
    records = []
    for case_id, audio in iter_paired_waveforms(root, split, FEATURES.stft.sample_rate, log=log):
        noisy = stft(audio["noisy"], FEATURES.stft)
        clean = stft(audio["clean"], FEATURES.stft)
        records.append(ComplexFrameRecord(
            case_id, split, complex_features(noisy),
            noisy.spectrum.T.astype(np.complex64), clean.spectrum.T.astype(np.complex64),
        ))
    return records


class ComplexFrameDataset(Dataset):
    """Cache original spectra and normalized frames. Build contexts on demand."""

    def __init__(self, records: Sequence[ComplexFrameRecord], normalizer: FeatureNormalizer) -> None:
        if not records or len({record.split for record in records}) != 1:
            raise ValueError("A frame dataset must contain one nonempty split.")
        ids = {record.case_id for record in records}
        if len(ids) != len(records):
            raise ValueError("Duplicate recording IDs.")
        fitted = set(normalizer.fit_case_ids)
        if records[0].split == "train" and fitted != ids:
            raise ValueError("Training normalizer provenance mismatch.")
        if records[0].split == "validation" and fitted & ids:
            raise ValueError("Validation IDs appear in normalization fitting.")
        if normalizer.mean.size != FEATURE_WIDTH:
            raise ValueError("Expected a complex feature normalizer.")
        self.records = tuple(records)
        self.normalized = tuple(normalizer.apply(record.features) for record in records)
        self.ends = np.cumsum([len(record.features) for record in records]).tolist()

    def __len__(self) -> int:
        return self.ends[-1]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError("Frame index out of bounds.")
        recording = bisect_right(self.ends, index)
        local = index - (self.ends[recording - 1] if recording else 0)
        return tuple(values[0] for values in self.batch(recording, np.array([local])))

    def batch(self, recording: int, centers: np.ndarray) -> tuple[torch.Tensor, ...]:
        record = self.records[recording]
        windows = context_windows(self.normalized[recording], centers, FEATURES.context_radius)
        noisy, clean = record.noisy[centers], record.clean[centers]
        return tuple(torch.from_numpy(array) for array in (windows, noisy.real, noisy.imag, clean.real, clean.imag))
