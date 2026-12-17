"""Chia theo nhóm trước khi cắt đoạn; audit không phụ thuộc denoising methods."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import hashlib
import math


SPLITS = ("train", "validation", "test")


def stable_key(seed: int, namespace: str, value: str) -> str:
    """Hash có namespace: thay thứ tự duyệt file không làm đổi lựa chọn."""
    return hashlib.sha256(f"{seed}:{namespace}:{value}".encode()).hexdigest()


def assign_groups(
    groups: Iterable[str], *, seed: int, namespace: str,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, str]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (len(ratios) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float))
            or not math.isfinite(x) or x <= 0 for x in ratios)
            or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9)):
        raise ValueError("Three positive split ratios must sum to 1.")
    unique = set(groups)
    if any(not isinstance(g, str) or not g for g in unique):
        raise ValueError("Group IDs must be nonempty strings.")
    if len(unique) < 3:
        raise ValueError("At least three independent groups are required.")
    ordered = sorted(unique, key=lambda g: stable_key(seed, namespace, g))
    # Largest remainder, rồi bảo đảm tập nhỏ không bị rỗng do làm tròn.
    exact = [len(ordered) * ratio for ratio in ratios]
    counts = [math.floor(n) for n in exact]
    remainder_order = sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in remainder_order[:len(ordered) - sum(counts)]:
        counts[i] += 1
    for i in range(3):
        if counts[i] == 0:
            donor = max(range(3), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] = 1
    assignment = {}
    position = 0
    for split, count in zip(SPLITS, counts, strict=True):
        for group in ordered[position:position + count]:
            assignment[group] = split
        position += count
    return assignment


def audit_sources(records: list[Mapping[str, object]]) -> dict[str, object]:
    """Reject shared group/path/byte hash/decoded hash across partitions.

    Không suy luận rằng hashes khác nhau chứng minh hai file khác người nói
    hoặc khác recording gốc. Những giới hạn provenance phải ghi trong report.
    """
    if not records:
        raise ValueError("Source manifest is empty.")
    seen_ids: set[str] = set()
    owners: dict[tuple[str, str], str] = {}
    counts: Counter[str] = Counter()
    for row in records:
        source_id, split, role = str(row["source_id"]), str(row["split"]), str(row["role"])
        if split not in SPLITS or role not in {"clean", "noise"}:
            raise ValueError("Invalid source role or split.")
        if not source_id or source_id in seen_ids:
            raise ValueError("Duplicate or empty source_id.")
        seen_ids.add(source_id)
        counts[f"{split}/{role}"] += 1
        keys = [(f"{role}/group", str(row["group_id"]))]
        keys += [(field, str(row[field])) for field in
                 ("archive_member", "path", "sha256", "audio_sha256")]
        for key in keys:
            if not key[1]:
                raise ValueError("Audit identifiers must not be empty.")
            if key in owners and owners[key] != split:
                raise ValueError(f"Split leakage detected for {key[0]}: {key[1]}")
            owners[key] = split
    if any(counts[f"{split}/{role}"] == 0 for split in SPLITS for role in ("clean", "noise")):
        raise ValueError("Every split needs clean and noise sources.")
    return {
        "passed": True, "source_counts": dict(sorted(counts.items())),
        "checks": ["group_disjoint", "member_disjoint", "path_disjoint",
                   "byte_hash_disjoint", "decoded_mono_hash_disjoint"],
        "speaker_identity_verified": False,
        "original_noise_recording_identity_verified": False,
        "claim": "Custom filename-group/recording-file-disjoint pilot; not an official benchmark split.",
    }
