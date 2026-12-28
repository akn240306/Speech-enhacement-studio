"""Expanded MS-SNSD dataset inventory, splitting, manifests, and test WAV builder.

Reads MS-SNSD-master strictly read-only. Never runs any denoiser on test data.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import soundfile as sf

from ..audio import load_wav, save_wav
from ..core.contracts import AudioBuffer
from ..data.archive import audio_sha256, file_sha256
from ..data.mixing import component_snr_db, mix_at_snr
from ..data.pipeline import read_jsonl, write_json, write_jsonl
from ..data.splits import stable_key


TARGET_SAMPLE_RATE = 16000
CLIP_SECONDS = 4.0
CLIP_SAMPLES = 64000
SNR_LEVELS: tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
PEAK_LIMIT = 0.95
SEED = 0

TRAIN_SPEAKER_COUNT = 46
VAL_SPEAKER_COUNT = 12
TRAIN_CLEAN_CLIPS = 6000
VAL_CLEAN_CLIPS = 300
TEST_CLEAN_CLIPS = 100

NOISE_TRAIN_VAL_SPLIT: dict[str, tuple[int, int]] = {
    "AirConditioner": (8, 2),
    "AirportAnnouncements": (9, 2),
    "Babble": (10, 2),
    "CopyMachine": (7, 2),
    "Munching": (7, 2),
    "NeighborSpeaking": (11, 3),
    "ShuttingDoor": (8, 2),
    "SqueakyChair": (9, 2),
    "Typing": (8, 2),
    "VacuumCleaner": (7, 2),
    "WasherDryer": (5, 2),
}

SINGLE_FILE_TRAIN_CATEGORIES: tuple[str, ...] = (
    "Bus",
    "Cafe",
    "CafeTeria",
    "Car",
    "Field",
    "Hallway",
    "Kitchen",
    "LivingRoom",
    "Metro",
    "Office",
    "Park",
    "Restaurant",
    "Square",
    "Station",
    "Traffic",
    "Washing",
)


def normalize_noise_category(stem: str) -> str:
    """Extract and normalize noise category from filename stem."""
    raw = re.sub(r"_\d+$", "", stem)
    key = raw.casefold()
    if key in {"airportannouncement", "airportannouncements"}:
        return "AirportAnnouncements"
    if key in {"neighbor", "neighborspeaking"}:
        return "NeighborSpeaking"
    return raw


def parse_clean_speaker_group(stem: str) -> str:
    """Extract filename speaker prefix from clean_train stem (identity unverified)."""
    match = re.fullmatch(r"(p\d+)_\d+", stem)
    if match:
        return match.group(1)
    return f"recording:{stem}"


@dataclass(frozen=True)
class ExpandedDatasetConfig:
    source_root: Path
    output_root: Path
    seed: int = SEED
    sample_rate: int = TARGET_SAMPLE_RATE
    clip_samples: int = CLIP_SAMPLES
    snr_levels: tuple[float, ...] = SNR_LEVELS
    peak_limit: float = PEAK_LIMIT
    train_speaker_count: int = TRAIN_SPEAKER_COUNT
    val_speaker_count: int = VAL_SPEAKER_COUNT
    train_clean_clips: int = TRAIN_CLEAN_CLIPS
    val_clean_clips: int = VAL_CLEAN_CLIPS
    test_clean_clips: int = TEST_CLEAN_CLIPS
    train_mixes_per_clean: int = 3
    val_pairs_per_category: int = 30


def _read_and_audit_wav(path: Path, target_sr: int) -> tuple[AudioBuffer, dict[str, Any]]:
    info = sf.info(str(path))
    if info.format not in {"WAV", "WAVEX", "RF64"}:
        raise ValueError(f"Not a WAV file: {path}")
    audio = load_wav(path, target_sample_rate=target_sr)
    if not np.isfinite(audio.samples).all():
        raise ValueError(f"Nonfinite audio samples in {path}")
    energy = float(np.sum(np.square(audio.samples.astype(np.float64))))
    return audio, {
        "original_sample_rate": int(info.samplerate),
        "original_channels": int(info.channels),
        "original_frames": int(info.frames),
        "original_subtype": str(info.subtype),
        "sample_rate": audio.sample_rate,
        "n_samples": audio.n_samples,
        "duration_seconds": audio.duration_seconds,
        "file_size_bytes": path.stat().st_size,
        "file_sha256": file_sha256(path),
        "audio_sha256": audio_sha256(audio),
        "zero_energy": energy == 0.0,
        "peak_abs": float(np.max(np.abs(audio.samples))),
    }


def inventory_sources(config: ExpandedDatasetConfig) -> list[dict[str, Any]]:
    """Scan all 4 MS-SNSD directories and compute integrity metadata."""
    folders = ("clean_train", "clean_test", "noise_train", "noise_test")
    rows: list[dict[str, Any]] = []
    for folder in folders:
        folder_path = config.source_root / folder
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Missing MS-SNSD folder: {folder_path}")
        wavs = sorted(p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        role = "clean" if folder.startswith("clean") else "noise"
        upstream_split = "train" if folder.endswith("train") else "test"
        for wav_path in wavs:
            _, meta = _read_and_audit_wav(wav_path, config.sample_rate)
            stem = wav_path.stem
            if folder == "clean_train":
                group_id = parse_clean_speaker_group(stem)
                raw_category = group_id
                norm_category = group_id
            elif folder == "clean_test":
                group_id = f"upstream-test:{stem}"
                raw_category = "clnsp"
                norm_category = "clnsp"
            else:
                raw_category = re.sub(r"_\d+$", "", stem)
                norm_category = normalize_noise_category(stem)
                group_id = norm_category
            source_id = f"{folder}:{stem}"
            rows.append({
                "source_id": source_id,
                "folder": folder,
                "role": role,
                "upstream_split": upstream_split,
                "filename": wav_path.name,
                "relative_path": f"{folder}/{wav_path.name}",
                "absolute_path": str(wav_path.resolve()),
                "group_id": group_id,
                "raw_category": raw_category,
                "category": norm_category,
                **meta,
            })
    return rows


def audit_inventory_duplicates(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    """Check exact byte and decoded-waveform duplicates within and across splits."""
    by_file_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_audio_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    zero_energy: list[str] = []
    for row in inventory:
        by_file_hash[row["file_sha256"]].append(row)
        by_audio_hash[row["audio_sha256"]].append(row)
        if row["zero_energy"]:
            zero_energy.append(row["source_id"])

    file_dups = [
        [r["source_id"] for r in group]
        for group in by_file_hash.values()
        if len(group) > 1
    ]
    audio_dups = [
        [r["source_id"] for r in group]
        for group in by_audio_hash.values()
        if len(group) > 1
    ]
    cross_upstream_audio_dups = [
        [r["source_id"] for r in group]
        for group in by_audio_hash.values()
        if len({r["upstream_split"] for r in group}) > 1
    ]
    return {
        "total_files": len(inventory),
        "counts_by_folder": dict(Counter(r["folder"] for r in inventory)),
        "zero_energy_files": zero_energy,
        "exact_file_duplicate_groups": file_dups,
        "exact_audio_duplicate_groups": audio_dups,
        "cross_upstream_split_audio_duplicates": cross_upstream_audio_dups,
        "notes": [
            "Different SHA-256 hashes do not prove independent recording sessions.",
            "Speaker identity is derived from clean_train filename prefix only; unverified.",
            "clean_test filenames (clnsp*.wav) contain no speaker ID metadata.",
            "AirportAnnouncement normalized to AirportAnnouncements; Neighbor normalized to NeighborSpeaking.",
            "Cafe/CafeTeria and WasherDryer/Washing are intentionally kept separate.",
        ],
    }


def split_sources(
    inventory: list[dict[str, Any]],
    config: ExpandedDatasetConfig,
) -> dict[str, str]:
    """Assign each source_id to 'train', 'validation', or 'test'."""
    assignment: dict[str, str] = {}

    # 1. Clean train speakers -> 46 train / 12 validation
    clean_train_speakers = sorted({
        r["group_id"] for r in inventory if r["folder"] == "clean_train"
    })
    expected_speakers = config.train_speaker_count + config.val_speaker_count
    if len(clean_train_speakers) != expected_speakers:
        raise ValueError(
            f"Expected {expected_speakers} clean_train speaker groups, got {len(clean_train_speakers)}"
        )
    shuffled_speakers = sorted(
        clean_train_speakers,
        key=lambda spk: stable_key(config.seed, "clean-speaker-split", spk),
    )
    val_speakers = set(shuffled_speakers[: config.val_speaker_count])
    train_speakers = set(shuffled_speakers[config.val_speaker_count :])
    assert not (val_speakers & train_speakers)
    for r in inventory:
        if r["folder"] == "clean_train":
            assignment[r["source_id"]] = "validation" if r["group_id"] in val_speakers else "train"
        elif r["folder"] == "clean_test":
            assignment[r["source_id"]] = "test"

    # 2. Noise train -> 105 train (27 cats) / 23 validation (11 cats)
    noise_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in inventory:
        if r["folder"] == "noise_train":
            noise_by_cat[r["category"]].append(r)
        elif r["folder"] == "noise_test":
            assignment[r["source_id"]] = "test"

    for cat, items in sorted(noise_by_cat.items()):
        ordered = sorted(items, key=lambda r: stable_key(config.seed, f"noise-split:{cat}", r["source_id"]))
        if cat in NOISE_TRAIN_VAL_SPLIT:
            n_train, n_val = NOISE_TRAIN_VAL_SPLIT[cat]
            if len(ordered) != n_train + n_val:
                raise ValueError(
                    f"Noise category {cat}: expected {n_train + n_val} files in noise_train, got {len(ordered)}"
                )
            for item in ordered[:n_val]:
                assignment[item["source_id"]] = "validation"
            for item in ordered[n_val:]:
                assignment[item["source_id"]] = "train"
        elif cat in SINGLE_FILE_TRAIN_CATEGORIES:
            if len(ordered) != 1:
                raise ValueError(f"Single-file noise category {cat} has {len(ordered)} files")
            assignment[ordered[0]["source_id"]] = "train"
        else:
            raise ValueError(f"Unexpected noise_train category: {cat}")

    return assignment


def _build_speaker_clips(
    split: str,
    speaker_sources: dict[str, list[dict[str, Any]]],
    target_total: int,
    config: ExpandedDatasetConfig,
) -> list[dict[str, Any]]:
    """Construct exact-length non-overlapping 4s clean clips per speaker group.

    Utterances shorter than 4s are concatenated strictly within the same speaker
    group (no artificial silence, no waveform repetition, no cross-speaker mixing).
    """
    speakers = sorted(speaker_sources.keys())
    n_spk = len(speakers)
    base, rem = divmod(target_total, n_spk)
    # Assign extra +1 clip deterministically by stable key
    spk_order = sorted(speakers, key=lambda s: stable_key(config.seed, f"extra-clip:{split}", s))
    quotas = {s: base for s in speakers}
    for s in spk_order[:rem]:
        quotas[s] += 1

    clips: list[dict[str, Any]] = []
    clip_idx = 0
    clip_len = config.clip_samples

    for spk in speakers:
        quota = quotas[spk]
        items = sorted(
            speaker_sources[spk],
            key=lambda r: stable_key(config.seed, f"clean-utt-order:{split}:{spk}", r["source_id"]),
        )
        # Stream utterances into a sample buffer, emitting non-overlapping clip_len segments
        segments_queue: list[dict[str, Any]] = []
        available = 0
        item_cursor = 0
        made = 0
        while made < quota:
            while available < clip_len:
                if item_cursor >= len(items):
                    raise ValueError(
                        f"Speaker {spk} ({split}) exhausted before reaching quota {quota} (made {made})"
                    )
                src = items[item_cursor]
                item_cursor += 1
                n_s = int(src["n_samples"])
                if n_s <= 0 or src["zero_energy"]:
                    continue
                segments_queue.append({
                    "source_id": src["source_id"],
                    "relative_path": src["relative_path"],
                    "absolute_path": src["absolute_path"],
                    "file_sha256": src["file_sha256"],
                    "start_sample": 0,
                    "end_sample": n_s,
                    "order": 0,
                })
                available += n_s

            # Consume exactly clip_len samples from the front of segments_queue
            need = clip_len
            clip_segments: list[dict[str, Any]] = []
            order = 0
            while need > 0:
                head = segments_queue[0]
                head_len = head["end_sample"] - head["start_sample"]
                take = min(head_len, need)
                clip_segments.append({
                    "source_id": head["source_id"],
                    "relative_path": head["relative_path"],
                    "absolute_path": head["absolute_path"],
                    "file_sha256": head["file_sha256"],
                    "start_sample": head["start_sample"],
                    "end_sample": head["start_sample"] + take,
                    "order": order,
                })
                order += 1
                need -= take
                available -= take
                if take == head_len:
                    segments_queue.pop(0)
                else:
                    head["start_sample"] += take

            # Record boundary join count (discontinuity provenance)
            clips.append({
                "clean_clip_id": f"{split}-clean-{clip_idx:05d}",
                "split": split,
                "speaker_group": spk,
                "speaker_group_status": "filename_prefix_only_unverified",
                "n_samples": clip_len,
                "sample_rate": config.sample_rate,
                "n_segments": len(clip_segments),
                "segments": clip_segments,
                "concat_policy": "exact_same_speaker_concat_no_silence_no_repeat",
            })
            clip_idx += 1
            made += 1

    return clips


def _build_test_clean_clips(
    test_sources: list[dict[str, Any]],
    config: ExpandedDatasetConfig,
) -> list[dict[str, Any]]:
    """Select 100 distinct files from clean_test without replacement, 1 valid 4s crop each."""
    eligible = [r for r in test_sources if not r["zero_energy"] and int(r["n_samples"]) >= config.clip_samples]
    ordered = sorted(eligible, key=lambda r: stable_key(config.seed, "test-clean-select", r["source_id"]))
    if len(ordered) < config.test_clean_clips:
        raise ValueError(f"Not enough eligible clean_test files: {len(ordered)} < {config.test_clean_clips}")
    selected = ordered[: config.test_clean_clips]
    clips: list[dict[str, Any]] = []
    for idx, src in enumerate(selected):
        max_start = int(src["n_samples"]) - config.clip_samples
        case_seed = int(stable_key(config.seed, "test-clean-offset", src["source_id"])[:16], 16)
        rng = np.random.Generator(np.random.PCG64(case_seed))
        start = int(rng.integers(max_start + 1)) if max_start > 0 else 0
        clips.append({
            "clean_clip_id": f"test-clean-{idx:05d}",
            "split": "test",
            "speaker_group": "unknown_clean_test",
            "speaker_group_status": "no_speaker_id_in_clean_test_filenames",
            "n_samples": config.clip_samples,
            "sample_rate": config.sample_rate,
            "n_segments": 1,
            "segments": [{
                "source_id": src["source_id"],
                "relative_path": src["relative_path"],
                "absolute_path": src["absolute_path"],
                "file_sha256": src["file_sha256"],
                "start_sample": start,
                "end_sample": start + config.clip_samples,
                "order": 0,
            }],
            "concat_policy": "single_file_crop_no_replacement",
        })
    return clips


def reconstruct_clean_clip(clip: dict[str, Any], source_cache: dict[str, AudioBuffer] | None = None) -> AudioBuffer:
    """Reconstruct a clean clip float32 AudioBuffer strictly from its manifest segments."""
    parts: list[np.ndarray] = []
    sr = int(clip["sample_rate"])
    for seg in clip["segments"]:
        path = seg["absolute_path"]
        if source_cache is not None and path in source_cache:
            buf = source_cache[path]
        else:
            buf = load_wav(path, target_sample_rate=sr)
            if source_cache is not None:
                source_cache[path] = buf
        parts.append(buf.samples[int(seg["start_sample"]) : int(seg["end_sample"])])
    samples = np.concatenate(parts).astype(np.float32) if len(parts) > 1 else parts[0].copy().astype(np.float32)
    if samples.shape[0] != int(clip["n_samples"]):
        raise ValueError(f"Clip {clip['clean_clip_id']} length mismatch: {samples.shape[0]} != {clip['n_samples']}")
    return AudioBuffer(samples, sr)


def _sample_valid_noise_crop(
    noise_audio: AudioBuffer,
    clip_samples: int,
    rng: np.random.Generator,
    max_attempts: int = 32,
) -> tuple[int, AudioBuffer]:
    max_start = noise_audio.n_samples - clip_samples
    if max_start < 0:
        raise ValueError(f"Noise file shorter than {clip_samples} samples: {noise_audio.n_samples}")
    for _ in range(max_attempts):
        start = int(rng.integers(max_start + 1)) if max_start > 0 else 0
        seg = noise_audio.samples[start : start + clip_samples]
        if float(np.sum(np.square(seg.astype(np.float64)))) > 0.0:
            return start, AudioBuffer(seg, noise_audio.sample_rate)
    # Fallback scan for any nonzero window
    for start in range(0, max_start + 1, clip_samples // 4):
        seg = noise_audio.samples[start : start + clip_samples]
        if float(np.sum(np.square(seg.astype(np.float64)))) > 0.0:
            return start, AudioBuffer(seg, noise_audio.sample_rate)
    raise ValueError("Unable to find nonzero noise crop.")


def _build_train_manifest(
    train_clips: list[dict[str, Any]],
    train_noises: list[dict[str, Any]],
    config: ExpandedDatasetConfig,
    audio_cache: dict[str, AudioBuffer],
) -> list[dict[str, Any]]:
    """Balanced Sampling: 6,000 clean × 3 = 18,000 mixtures across 27 cats × 6 SNRs.

    Each (cat, snr) cell gets 111 or 112 mixtures.
    Every SNR gets exactly 3,000 mixtures.
    Every category gets 666 or 667 mixtures.
    Each clean clip gets exactly 3 distinct (category, snr) conditions.
    """
    cats = sorted({r["category"] for r in train_noises})
    snrs = list(config.snr_levels)
    if len(cats) != 27 or len(snrs) != 6:
        raise ValueError(f"Expected 27 train noise categories and 6 SNRs, got {len(cats)} and {len(snrs)}")
    n_clips = len(train_clips)
    total_mixes = n_clips * config.train_mixes_per_clean
    assert total_mixes == 18000

    # Build exact cell quotas: 27*6 = 162 cells. 18000 = 162*111 + 18.
    # Give +1 to 3 cells per SNR (18 total) so every SNR sums to exactly 3000,
    # and spread the +1 across 18 distinct categories so every category is 666 or 667.
    cell_quotas: dict[tuple[str, float], int] = {(c, s): 111 for c in cats for s in snrs}
    rng = np.random.Generator(np.random.PCG64(int(stable_key(config.seed, "train-cell-quotas", "all")[:16], 16)))
    cat_perm = [cats[i] for i in rng.permutation(len(cats))]
    for s_idx, s in enumerate(snrs):
        for k in range(3):
            c = cat_perm[(s_idx * 3 + k) % len(cats)]
            cell_quotas[(c, s)] += 1

    # Verify quotas
    for s in snrs:
        assert sum(cell_quotas[(c, s)] for c in cats) == 3000
    for c in cats:
        assert sum(cell_quotas[(c, s)] for s in snrs) in {666, 667}
    assert sum(cell_quotas.values()) == total_mixes

    # Expand condition slots and assign to 6,000 clean clips × 3, trying to keep
    # 3 distinct categories AND 3 distinct SNRs per clean clip.
    conditions: list[tuple[str, float]] = []
    for (c, s), q in sorted(cell_quotas.items()):
        conditions.extend([(c, s)] * q)
    rng_cond = np.random.Generator(np.random.PCG64(int(stable_key(config.seed, "train-assign-conds", "all")[:16], 16)))
    order = rng_cond.permutation(len(conditions))
    conditions = [conditions[i] for i in order]

    # Round-robin greedy assignment with distinct (category, snr) and distinct category per clip
    clip_assigned: list[list[tuple[str, float]]] = [[] for _ in range(n_clips)]
    clip_cats: list[set[str]] = [set() for _ in range(n_clips)]
    clip_snrs: list[set[float]] = [set() for _ in range(n_clips)]
    leftover: list[tuple[str, float]] = []

    cursor = 0
    for c, s in conditions:
        placed = False
        # First pass: prefer slot where clip has < 3, new cat, new snr
        for step in range(n_clips):
            idx = (cursor + step) % n_clips
            if len(clip_assigned[idx]) < 3 and c not in clip_cats[idx] and s not in clip_snrs[idx]:
                clip_assigned[idx].append((c, s))
                clip_cats[idx].add(c)
                clip_snrs[idx].add(s)
                cursor = (idx + 1) % n_clips
                placed = True
                break
        if not placed:
            leftover.append((c, s))

    # Second pass: prefer distinct category
    leftover2: list[tuple[str, float]] = []
    for c, s in leftover:
        placed = False
        for step in range(n_clips):
            idx = (cursor + step) % n_clips
            if len(clip_assigned[idx]) < 3 and c not in clip_cats[idx]:
                clip_assigned[idx].append((c, s))
                clip_cats[idx].add(c)
                clip_snrs[idx].add(s)
                cursor = (idx + 1) % n_clips
                placed = True
                break
        if not placed:
            leftover2.append((c, s))

    # Final pass: any open slot
    for c, s in leftover2:
        placed = False
        for idx in range(n_clips):
            if len(clip_assigned[idx]) < 3:
                clip_assigned[idx].append((c, s))
                clip_cats[idx].add(c)
                clip_snrs[idx].add(s)
                placed = True
                break
        if not placed:
            raise RuntimeError("Failed to place condition into clean clip slot")

    # Organize noise sources per category and rotate evenly
    noises_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_noises:
        noises_by_cat[r["category"]].append(r)
    for c in noises_by_cat:
        noises_by_cat[c].sort(key=lambda r: stable_key(config.seed, f"train-noise-rot:{c}", r["source_id"]))
    cat_rot: Counter[str] = Counter()

    manifest: list[dict[str, Any]] = []
    case_idx = 0
    for clip_idx, clip in enumerate(train_clips):
        clean_buf = reconstruct_clean_clip(clip, audio_cache)
        for cond_idx, (cat, snr_db) in enumerate(clip_assigned[clip_idx]):
            cat_list = noises_by_cat[cat]
            noise_src = cat_list[cat_rot[cat] % len(cat_list)]
            cat_rot[cat] += 1
            npath = noise_src["absolute_path"]
            if npath not in audio_cache:
                audio_cache[npath] = load_wav(npath, target_sample_rate=config.sample_rate)
            noise_audio = audio_cache[npath]
            case_id = f"train-{case_idx:06d}"
            case_seed = int(stable_key(config.seed, "train-case", case_id)[:16], 16)
            case_rng = np.random.Generator(np.random.PCG64(case_seed))
            noise_start, noise_buf = _sample_valid_noise_crop(noise_audio, config.clip_samples, case_rng)
            mixed = mix_at_snr(clean_buf, noise_buf, float(snr_db), peak_limit=config.peak_limit)
            manifest.append({
                "case_id": case_id,
                "split": "train",
                "seed": case_seed,
                "clean_clip_id": clip["clean_clip_id"],
                "speaker_group": clip["speaker_group"],
                "clean_source_segments": clip["segments"],
                "noise_category": cat,
                "noise_source_id": noise_src["source_id"],
                "noise_source_path": noise_src["relative_path"],
                "noise_source_absolute_path": npath,
                "noise_start_sample": noise_start,
                "noise_end_sample": noise_start + config.clip_samples,
                "requested_snr_db": float(snr_db),
                "component_snr_db": mixed.measured_snr_db,
                "noise_scale": mixed.noise_scale,
                "common_gain": mixed.common_gain,
                "sample_rate": config.sample_rate,
                "n_samples": config.clip_samples,
                "source_hashes": {
                    "clean_segments": [s["file_sha256"] for s in clip["segments"]],
                    "noise": noise_src["file_sha256"],
                },
            })
            case_idx += 1
    return manifest


def _build_validation_manifest(
    val_clips: list[dict[str, Any]],
    val_noises: list[dict[str, Any]],
    config: ExpandedDatasetConfig,
    audio_cache: dict[str, AudioBuffer],
) -> list[dict[str, Any]]:
    """11 categories × 30 clean-noise pairs × 6 SNRs = 1,980 mixtures.

    Uses all 300 clean clips (30 reused once in another category) and all 23 noise sources.
    """
    cats = sorted({r["category"] for r in val_noises})
    if len(cats) != 11:
        raise ValueError(f"Expected 11 validation noise categories, got {len(cats)}")
    noises_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_noises:
        noises_by_cat[r["category"]].append(r)
    for c in noises_by_cat:
        noises_by_cat[c].sort(key=lambda r: stable_key(config.seed, f"val-noise-rot:{c}", r["source_id"]))

    ordered_clips = sorted(val_clips, key=lambda c: stable_key(config.seed, "val-clip-order", c["clean_clip_id"]))
    n_clips = len(ordered_clips)
    assert n_clips == 300

    # 330 total base pairs: first 300 cover all 300 clean clips; next 30 reuse 30 distinct clips
    pair_clip_indices = list(range(n_clips))
    extra_pool = sorted(range(n_clips), key=lambda i: stable_key(config.seed, "val-clip-extra", str(i)))[:30]
    pair_clip_indices.extend(extra_pool)
    assert len(pair_clip_indices) == 11 * config.val_pairs_per_category

    manifest: list[dict[str, Any]] = []
    case_idx = 0
    for cat_idx, cat in enumerate(cats):
        cat_noises = noises_by_cat[cat]
        cat_pair_clips = pair_clip_indices[cat_idx * config.val_pairs_per_category : (cat_idx + 1) * config.val_pairs_per_category]
        for local_idx, c_idx in enumerate(cat_pair_clips):
            clip = ordered_clips[c_idx]
            clean_buf = reconstruct_clean_clip(clip, audio_cache)
            noise_src = cat_noises[local_idx % len(cat_noises)]
            npath = noise_src["absolute_path"]
            if npath not in audio_cache:
                audio_cache[npath] = load_wav(npath, target_sample_rate=config.sample_rate)
            noise_audio = audio_cache[npath]
            pair_seed = int(stable_key(config.seed, "val-pair", f"{cat}:{local_idx}:{clip['clean_clip_id']}")[:16], 16)
            pair_rng = np.random.Generator(np.random.PCG64(pair_seed))
            noise_start, noise_buf = _sample_valid_noise_crop(noise_audio, config.clip_samples, pair_rng)
            # Same clean & noise crop across all 6 SNRs
            for snr_db in config.snr_levels:
                case_id = f"validation-{case_idx:06d}"
                mixed = mix_at_snr(clean_buf, noise_buf, float(snr_db), peak_limit=config.peak_limit)
                manifest.append({
                    "case_id": case_id,
                    "split": "validation",
                    "pair_id": f"val-pair-{cat}-{local_idx:02d}",
                    "seed": pair_seed,
                    "clean_clip_id": clip["clean_clip_id"],
                    "speaker_group": clip["speaker_group"],
                    "clean_source_segments": clip["segments"],
                    "noise_category": cat,
                    "noise_source_id": noise_src["source_id"],
                    "noise_source_path": noise_src["relative_path"],
                    "noise_source_absolute_path": npath,
                    "noise_start_sample": noise_start,
                    "noise_end_sample": noise_start + config.clip_samples,
                    "requested_snr_db": float(snr_db),
                    "component_snr_db": mixed.measured_snr_db,
                    "noise_scale": mixed.noise_scale,
                    "common_gain": mixed.common_gain,
                    "sample_rate": config.sample_rate,
                    "n_samples": config.clip_samples,
                    "source_hashes": {
                        "clean_segments": [s["file_sha256"] for s in clip["segments"]],
                        "noise": noise_src["file_sha256"],
                    },
                })
                case_idx += 1
    return manifest


def _build_and_write_test_dataset(
    test_clips: list[dict[str, Any]],
    test_noises: list[dict[str, Any]],
    config: ExpandedDatasetConfig,
    audio_cache: dict[str, AudioBuffer],
) -> list[dict[str, Any]]:
    """Pre-generate 100 × 9 × 6 = 5,400 fixed FLOAT32 test WAV mixtures.

    NO denoiser is ever called here.
    """
    test_dir = config.output_root / "test"
    for sub in ("clean", "noise", "noisy"):
        (test_dir / sub).mkdir(parents=True, exist_ok=False)

    cats = sorted({r["category"] for r in test_noises})
    if len(cats) != 9:
        raise ValueError(f"Expected 9 test noise categories, got {len(cats)}")
    noises_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in test_noises:
        noises_by_cat[r["category"]].append(r)
    for c in noises_by_cat:
        noises_by_cat[c].sort(key=lambda r: stable_key(config.seed, f"test-noise-rot:{c}", r["source_id"]))

    cat_rot: Counter[str] = Counter()
    manifest: list[dict[str, Any]] = []
    case_idx = 0

    for clip in test_clips:
        clean_buf = reconstruct_clean_clip(clip, audio_cache)
        for cat in cats:
            cat_noises = noises_by_cat[cat]
            noise_src = cat_noises[cat_rot[cat] % len(cat_noises)]
            cat_rot[cat] += 1
            npath = noise_src["absolute_path"]
            if npath not in audio_cache:
                audio_cache[npath] = load_wav(npath, target_sample_rate=config.sample_rate)
            noise_audio = audio_cache[npath]
            pair_seed = int(stable_key(config.seed, "test-pair", f"{clip['clean_clip_id']}:{cat}")[:16], 16)
            pair_rng = np.random.Generator(np.random.PCG64(pair_seed))
            noise_start, noise_buf = _sample_valid_noise_crop(noise_audio, config.clip_samples, pair_rng)

            for snr_db in config.snr_levels:
                case_id = f"test-{case_idx:06d}"
                mixed = mix_at_snr(clean_buf, noise_buf, float(snr_db), peak_limit=config.peak_limit)
                rel_clean = f"test/clean/{case_id}_clean.wav"
                rel_noise = f"test/noise/{case_id}_noise.wav"
                rel_noisy = f"test/noisy/{case_id}_noisy.wav"
                save_wav(config.output_root / rel_clean, mixed.clean)
                save_wav(config.output_root / rel_noise, mixed.noise)
                save_wav(config.output_root / rel_noisy, mixed.noisy)
                manifest.append({
                    "case_id": case_id,
                    "split": "test",
                    "pair_id": f"test-pair-{clip['clean_clip_id']}-{cat}",
                    "seed": pair_seed,
                    "clean_clip_id": clip["clean_clip_id"],
                    "speaker_group": clip["speaker_group"],
                    "clean_source_segments": clip["segments"],
                    "noise_category": cat,
                    "noise_source_id": noise_src["source_id"],
                    "noise_source_path": noise_src["relative_path"],
                    "noise_start_sample": noise_start,
                    "noise_end_sample": noise_start + config.clip_samples,
                    "requested_snr_db": float(snr_db),
                    "component_snr_db": mixed.measured_snr_db,
                    "noise_scale": mixed.noise_scale,
                    "common_gain": mixed.common_gain,
                    "sample_rate": config.sample_rate,
                    "n_samples": config.clip_samples,
                    "clean_path": rel_clean,
                    "noise_path": rel_noise,
                    "noisy_path": rel_noisy,
                    "source_hashes": {
                        "clean_segments": [s["file_sha256"] for s in clip["segments"]],
                        "noise": noise_src["file_sha256"],
                    },
                })
                case_idx += 1
    return manifest


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_expanded_dataset(config: ExpandedDatasetConfig, *, log=print) -> dict[str, Any]:
    """Full end-to-end expanded MS-SNSD dataset builder."""
    if config.output_root.exists():
        raise FileExistsError(f"Output directory already exists: {config.output_root}")
    manifests_dir = config.output_root / "manifests"
    stats_dir = config.output_root / "statistics"
    manifests_dir.mkdir(parents=True, exist_ok=False)
    stats_dir.mkdir(parents=True, exist_ok=False)

    log("Step 1/6: Scanning & auditing MS-SNSD source inventory...")
    inventory = inventory_sources(config)
    dup_audit = audit_inventory_duplicates(inventory)
    if dup_audit["zero_energy_files"]:
        log(f"  WARNING: found {len(dup_audit['zero_energy_files'])} zero-energy files")
    if dup_audit["cross_upstream_split_audio_duplicates"]:
        log(f"  WARNING: cross-upstream-split audio duplicates: {dup_audit['cross_upstream_split_audio_duplicates']}")

    log("Step 2/6: Splitting sources (speaker-prefix-disjoint clean; exact-count noise)...")
    assignment = split_sources(inventory, config)
    for row in inventory:
        row["assigned_split"] = assignment[row["source_id"]]
    write_jsonl(manifests_dir / "source_inventory.jsonl", inventory)

    # Split boundary assertions
    train_spk = {r["group_id"] for r in inventory if r["role"] == "clean" and r["assigned_split"] == "train"}
    val_spk = {r["group_id"] for r in inventory if r["role"] == "clean" and r["assigned_split"] == "validation"}
    assert not (train_spk & val_spk), "Clean speaker overlap!"
    train_noise_ids = {r["source_id"] for r in inventory if r["role"] == "noise" and r["assigned_split"] == "train"}
    val_noise_ids = {r["source_id"] for r in inventory if r["role"] == "noise" and r["assigned_split"] == "validation"}
    test_noise_ids = {r["source_id"] for r in inventory if r["role"] == "noise" and r["assigned_split"] == "test"}
    assert not (train_noise_ids & val_noise_ids)
    assert not (train_noise_ids & test_noise_ids)
    assert not (val_noise_ids & test_noise_ids)

    log("Step 3/6: Constructing clean clips (6,000 train / 300 val / 100 test)...")
    train_spk_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_spk_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_clean_sources: list[dict[str, Any]] = []
    for r in inventory:
        if r["role"] == "clean":
            if r["assigned_split"] == "train":
                train_spk_sources[r["group_id"]].append(r)
            elif r["assigned_split"] == "validation":
                val_spk_sources[r["group_id"]].append(r)
            else:
                test_clean_sources.append(r)

    train_clips = _build_speaker_clips("train", train_spk_sources, config.train_clean_clips, config)
    val_clips = _build_speaker_clips("validation", val_spk_sources, config.val_clean_clips, config)
    test_clips = _build_test_clean_clips(test_clean_sources, config)
    all_clips = train_clips + val_clips + test_clips
    write_jsonl(manifests_dir / "clean_clips.jsonl", all_clips)

    train_noises = [r for r in inventory if r["role"] == "noise" and r["assigned_split"] == "train"]
    val_noises = [r for r in inventory if r["role"] == "noise" and r["assigned_split"] == "validation"]
    test_noises = [r for r in inventory if r["role"] == "noise" and r["assigned_split"] == "test"]

    audio_cache: dict[str, AudioBuffer] = {}

    log("Step 4/6: Building train manifest (18,000 on-the-fly mixtures)...")
    train_manifest = _build_train_manifest(train_clips, train_noises, config, audio_cache)
    write_jsonl(manifests_dir / "train_manifest.jsonl", train_manifest)
    audio_cache.clear()

    log("Step 5/6: Building validation manifest (1,980 on-the-fly mixtures)...")
    val_manifest = _build_validation_manifest(val_clips, val_noises, config, audio_cache)
    write_jsonl(manifests_dir / "validation_manifest.jsonl", val_manifest)
    audio_cache.clear()

    log("Step 6/6: Pre-generating fixed test dataset (5,400 FLOAT32 WAV triplets)...")
    test_manifest = _build_and_write_test_dataset(test_clips, test_noises, config, audio_cache)
    write_jsonl(manifests_dir / "test_manifest.jsonl", test_manifest)
    audio_cache.clear()

    # Split audit JSON
    split_audit = {
        "duplicate_audit": dup_audit,
        "clean_train_speakers": sorted(train_spk),
        "clean_val_speakers": sorted(val_spk),
        "speaker_overlap_count": len(train_spk & val_spk),
        "noise_train_count": len(train_noise_ids),
        "noise_val_count": len(val_noise_ids),
        "noise_test_count": len(test_noise_ids),
        "noise_overlap_train_val": len(train_noise_ids & val_noise_ids),
        "noise_overlap_train_test": len(train_noise_ids & test_noise_ids),
        "noise_overlap_val_test": len(val_noise_ids & test_noise_ids),
        "upstream_test_used_in_train_or_val": False,
        "train_clean_sources_used": len({s["source_id"] for c in train_clips for s in c["segments"]}),
        "val_clean_sources_used": len({s["source_id"] for c in val_clips for s in c["segments"]}),
        "test_clean_sources_used": len({s["source_id"] for c in test_clips for s in c["segments"]}),
        "train_noise_sources_used": len({m["noise_source_id"] for m in train_manifest}),
        "val_noise_sources_used": len({m["noise_source_id"] for m in val_manifest}),
        "test_noise_sources_used": len({m["noise_source_id"] for m in test_manifest}),
        "train_clean_clips_used": len({m["clean_clip_id"] for m in train_manifest}),
        "val_clean_clips_used": len({m["clean_clip_id"] for m in val_manifest}),
        "test_clean_clips_used": len({m["clean_clip_id"] for m in test_manifest}),
    }
    write_json(manifests_dir / "split_audit.json", split_audit)

    # Statistics CSVs & summary JSON
    summary = _write_statistics(inventory, all_clips, train_manifest, val_manifest, test_manifest, split_audit, stats_dir, config)
    log("Done building expanded MS-SNSD dataset.")
    return summary


def _write_statistics(
    inventory: list[dict[str, Any]],
    all_clips: list[dict[str, Any]],
    train_manifest: list[dict[str, Any]],
    val_manifest: list[dict[str, Any]],
    test_manifest: list[dict[str, Any]],
    split_audit: dict[str, Any],
    stats_dir: Path,
    config: ExpandedDatasetConfig,
) -> dict[str, Any]:
    all_mixes = train_manifest + val_manifest + test_manifest

    # 1. Speaker distribution
    spk_rows: list[dict[str, Any]] = []
    spk_clip_counts = Counter((c["split"], c["speaker_group"]) for c in all_clips)
    spk_mix_counts = Counter((m["split"], m["speaker_group"]) for m in all_mixes)
    spk_src_counts = Counter((r["assigned_split"], r["group_id"]) for r in inventory if r["role"] == "clean")
    spk_src_dur: dict[tuple[str, str], float] = defaultdict(float)
    for r in inventory:
        if r["role"] == "clean":
            spk_src_dur[(r["assigned_split"], r["group_id"])] += float(r["duration_seconds"])
    for (sp, grp) in sorted(spk_src_counts.keys()):
        spk_rows.append({
            "split": sp,
            "speaker_group": grp,
            "source_files": spk_src_counts[(sp, grp)],
            "source_duration_seconds": round(spk_src_dur[(sp, grp)], 2),
            "clean_clips": spk_clip_counts[(sp, grp)],
            "mixtures": spk_mix_counts[(sp, grp)],
        })
    _write_csv(
        stats_dir / "speaker_distribution.csv",
        ["split", "speaker_group", "source_files", "source_duration_seconds", "clean_clips", "mixtures"],
        spk_rows,
    )

    # 2. Noise distribution
    noise_src_counts = Counter((r["assigned_split"], r["category"]) for r in inventory if r["role"] == "noise")
    noise_src_dur: dict[tuple[str, str], float] = defaultdict(float)
    for r in inventory:
        if r["role"] == "noise":
            noise_src_dur[(r["assigned_split"], r["category"])] += float(r["duration_seconds"])
    noise_mix_counts = Counter((m["split"], m["noise_category"]) for m in all_mixes)
    noise_rows = [
        {
            "split": sp,
            "noise_category": cat,
            "source_files": noise_src_counts[(sp, cat)],
            "source_duration_seconds": round(noise_src_dur[(sp, cat)], 2),
            "mixtures": noise_mix_counts[(sp, cat)],
        }
        for (sp, cat) in sorted(noise_src_counts.keys())
    ]
    _write_csv(
        stats_dir / "noise_distribution.csv",
        ["split", "noise_category", "source_files", "source_duration_seconds", "mixtures"],
        noise_rows,
    )

    # 3. SNR distribution
    snr_counts = Counter((m["split"], m["requested_snr_db"]) for m in all_mixes)
    snr_rows = [
        {"split": sp, "snr_db": snr, "mixtures": snr_counts[(sp, snr)]}
        for sp in ("train", "validation", "test")
        for snr in config.snr_levels
    ]
    _write_csv(stats_dir / "snr_distribution.csv", ["split", "snr_db", "mixtures"], snr_rows)

    # 4. Noise x SNR distribution
    ns_counts = Counter((m["split"], m["noise_category"], m["requested_snr_db"]) for m in all_mixes)
    ns_rows = [
        {"split": sp, "noise_category": cat, "snr_db": snr, "mixtures": ns_counts[(sp, cat, snr)]}
        for (sp, cat) in sorted(noise_src_counts.keys())
        for snr in config.snr_levels
    ]
    _write_csv(
        stats_dir / "noise_snr_distribution.csv",
        ["split", "noise_category", "snr_db", "mixtures"],
        ns_rows,
    )

    # 5. Summary JSON
    test_bytes = sum(
        p.stat().st_size for p in (config.output_root / "test").rglob("*.wav")
    )
    summary = {
        "schema": "ms-snsd-expanded-v1",
        "seed": config.seed,
        "sample_rate": config.sample_rate,
        "clip_samples": config.clip_samples,
        "clip_seconds": config.clip_samples / config.sample_rate,
        "snr_levels": list(config.snr_levels),
        "peak_limit": config.peak_limit,
        "splits": {
            "train": {
                "clean_clips": sum(1 for c in all_clips if c["split"] == "train"),
                "clean_speakers": split_audit["clean_train_speakers"].__len__(),
                "noise_sources": split_audit["noise_train_count"],
                "noise_categories": len({m["noise_category"] for m in train_manifest}),
                "mixtures": len(train_manifest),
                "mixture_hours": round(len(train_manifest) * (config.clip_samples / config.sample_rate) / 3600.0, 4),
                "storage": "on_the_fly_manifest",
            },
            "validation": {
                "clean_clips": sum(1 for c in all_clips if c["split"] == "validation"),
                "clean_speakers": split_audit["clean_val_speakers"].__len__(),
                "noise_sources": split_audit["noise_val_count"],
                "noise_categories": len({m["noise_category"] for m in val_manifest}),
                "mixtures": len(val_manifest),
                "mixture_hours": round(len(val_manifest) * (config.clip_samples / config.sample_rate) / 3600.0, 4),
                "storage": "on_the_fly_manifest",
            },
            "test": {
                "clean_clips": sum(1 for c in all_clips if c["split"] == "test"),
                "clean_speakers": "unknown_clean_test",
                "noise_sources": split_audit["noise_test_count"],
                "noise_categories": len({m["noise_category"] for m in test_manifest}),
                "mixtures": len(test_manifest),
                "mixture_hours": round(len(test_manifest) * (config.clip_samples / config.sample_rate) / 3600.0, 4),
                "storage": "pre_generated_float32_wav",
                "wav_disk_bytes": test_bytes,
                "wav_disk_gb": round(test_bytes / (1024**3), 4),
            },
        },
        "total_mixtures": len(all_mixes),
        "split_audit": split_audit,
        "manifest_hashes": {
            name: file_sha256(config.output_root / "manifests" / name)
            for name in (
                "source_inventory.jsonl",
                "clean_clips.jsonl",
                "train_manifest.jsonl",
                "validation_manifest.jsonl",
                "test_manifest.jsonl",
                "split_audit.json",
            )
        },
    }
    write_json(stats_dir / "dataset_summary.json", summary)
    return summary
