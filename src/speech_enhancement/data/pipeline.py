"""M5 local ZIP -> raw subset -> frozen splits -> paired FLOAT WAV + manifests."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path, PurePosixPath
import platform
import re
import zipfile

import numpy as np
import soundfile as sf

from ..audio import load_wav, save_wav
from ..core.contracts import AudioBuffer, validate_sample_rate
from .archive import audio_sha256, file_sha256, inspect_archive, read_member
from .mixing import component_snr_db, mix_at_snr
from .splits import SPLITS, assign_groups, audit_sources, stable_key


@dataclass(frozen=True)
class DatasetConfig:
    seed: int = 0
    sample_rate: int = 16000
    clip_seconds: float = 4.0
    clean_seconds: float = 24.0
    noise_files_per_split: int = 2
    mixtures_per_split: tuple[int, int, int] = (12, 3, 3)
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
    snr_db: tuple[float, ...] = (0.0, 5.0, 10.0)
    peak_limit: float = 0.95
    max_source_bytes: int = 200 * 1024 * 1024

    def __post_init__(self) -> None:
        validate_sample_rate(self.sample_rate)
        for name in ("seed", "noise_files_per_split", "max_source_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} has an invalid integer value.")
        for name in ("clip_seconds", "clean_seconds", "peak_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.peak_limit >= 1:
            raise ValueError("peak_limit must be below 1.")
        if self.clip_seconds * self.sample_rate != int(self.clip_seconds * self.sample_rate):
            raise ValueError("clip_seconds must correspond to a whole number of samples.")
        if len(self.mixtures_per_split) != 3 or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in self.mixtures_per_split
        ):
            raise ValueError("mixtures_per_split needs three positive integers.")
        if not self.snr_db or any(isinstance(n, bool) or not isinstance(n, (int, float))
                or not math.isfinite(n) or not -40 <= n <= 40 for n in self.snr_db):
            raise ValueError("snr_db needs finite values in [-40, 40].")
        if len(set(self.snr_db)) != len(self.snr_db):
            raise ValueError("Duplicate SNR levels are not allowed.")
        # Dùng chung validation ratios với hàm split, không có công thức khác ở CLI.
        assign_groups(("a", "b", "c"), seed=self.seed, namespace="validate", ratios=self.split_ratios)

    @classmethod
    def from_json(cls, path: Path) -> DatasetConfig:
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Dataset config must be a JSON object.")
        for key in ("mixtures_per_split", "split_ratios", "snr_db"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Manifest rows must be JSON objects.")
    return rows


def _relative_file(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError("Unsafe manifest path.")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes the dataset directory.")
    return result


def prepare_dataset(archive_path: Path, output: Path, config: DatasetConfig) -> dict[str, object]:
    """Create a NEW dataset directory. Raw archive is opened read-only.

    Lỗi sau khi đã ghi giữ lại thư mục chưa hoàn thành để điều tra, không xóa
    dữ liệu hoặc xuất run.json thành công giả. Không có download/network code.
    """
    if output.exists():
        raise FileExistsError("Output directory already exists; choose a new directory.")
    archive_path = archive_path.resolve()
    archive_hash = file_sha256(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members, evidence = inspect_archive(archive)
        assignments = {
            role: assign_groups(
                (m.group_id for m in members if m.folder == f"{role}_train"),
                seed=config.seed, namespace=f"{role}-groups", ratios=config.split_ratios,
            ) for role in ("clean", "noise")
        }
        output.mkdir(parents=True, exist_ok=False)
        raw = output / "raw"
        raw.mkdir()
        for name, payload in evidence.items():
            with (raw / name).open("xb") as stream:
                stream.write(payload)
        inventory = [asdict(m) for m in members]
        write_jsonl(output / "archive_members.jsonl", inventory)
        archive_comment = archive.comment.decode("utf-8", errors="replace")
        revision = archive_comment if re.fullmatch(r"[0-9a-f]{40}", archive_comment) else None
        records: list[dict[str, object]] = []
        buffers: dict[str, AudioBuffer] = {}
        exclusions: Counter[str] = Counter()
        content_seen: set[str] = set()
        byte_seen: set[str] = set()
        total_bytes = 0
        clip_samples = int(config.clip_seconds * config.sample_rate)
        clean_seconds: Counter[str] = Counter()
        for role in ("noise", "clean"):
            candidates = sorted(
                (m for m in members if m.folder == f"{role}_train"),
                key=lambda m: stable_key(config.seed, f"select-{role}", m.name),
            )
            for split_index, split in enumerate(SPLITS):
                selected = 0
                target = config.clean_seconds * config.split_ratios[split_index]
                # Với noise: chọn khác category trước để pilot có hơn một môi trường.
                chosen_groups: set[str] = set()
                for member in candidates:
                    if assignments[role][member.group_id] != split:
                        continue
                    if role == "noise" and member.group_id in chosen_groups:
                        continue
                    if member.size_bytes > config.max_source_bytes - total_bytes:
                        exclusions["source_byte_budget"] += 1
                        continue
                    payload, audio, original = read_member(archive, member, config.sample_rate)
                    if audio.n_samples < clip_samples:
                        exclusions[f"{role}_shorter_than_clip"] += 1
                        continue
                    if not np.any(audio.samples):
                        exclusions[f"{role}_digital_silence"] += 1
                        continue
                    payload_hash = hashlib.sha256(payload).hexdigest()
                    decoded_hash = audio_sha256(audio)
                    if payload_hash in byte_seen or decoded_hash in content_seen:
                        exclusions["duplicate_bytes_or_decoded_audio"] += 1
                        continue
                    relative = f"raw/{member.folder}/{PurePosixPath(member.name).name}"
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as stream:
                        stream.write(payload)
                    source_id = f"{role}:{PurePosixPath(member.name).stem}"
                    row = {
                        "source_id": source_id, "role": role, "split": split,
                        "group_id": member.group_id, "archive_member": member.name,
                        "path": relative, "sha256": payload_hash, "audio_sha256": decoded_hash,
                        "source_bytes": len(payload), "archive_crc32": member.crc32,
                        "sample_rate": audio.sample_rate, "n_samples": audio.n_samples,
                        "duration_seconds": audio.duration_seconds, **original,
                        "speaker_id": None,
                        "filename_speaker_group": member.group_id if role == "clean" else None,
                        "speaker_id_status": "filename_group_only_identity_unverified" if role == "clean" else "not_applicable",
                        "provenance": {
                            "dataset": "MS-SNSD", "archive_sha256": archive_hash,
                            "url": f"https://github.com/microsoft/MS-SNSD/blob/{revision or 'master'}/{'/'.join(member.name.split('/')[1:])}",
                            "terms_evidence": "raw/README.md#dataset-licenses",
                            "file_level_original_source_mapping": "not_supplied_in_archive",
                            "license": "upstream_data_terms_by_source; not MIT code license",
                        },
                    }
                    records.append(row)
                    buffers[source_id] = audio
                    byte_seen.add(payload_hash)
                    content_seen.add(decoded_hash)
                    total_bytes += len(payload)
                    selected += 1
                    chosen_groups.add(member.group_id)
                    if role == "clean":
                        clean_seconds[split] += audio.duration_seconds
                    if ((role == "noise" and selected >= config.noise_files_per_split)
                            or (role == "clean" and clean_seconds[split] >= target)):
                        break
                if ((role == "noise" and selected < config.noise_files_per_split)
                        or (role == "clean" and clean_seconds[split] < target)):
                    raise ValueError(f"Insufficient eligible {role} sources for {split}; inspect archive/budget/config.")
        audit = audit_sources(records)
        write_jsonl(output / "sources.jsonl", records)
        write_json(output / "split_audit.json", audit)
        rows: list[dict[str, object]] = []
        pool_sizes = {}
        for split_index, split in enumerate(SPLITS):
            # Nonoverlapping clean crops được tạo SAU khi đã cố định source split.
            pool = [(str(r["source_id"]), start) for r in records
                    if r["role"] == "clean" and r["split"] == split
                    for start in range(0, buffers[str(r["source_id"])].n_samples - clip_samples + 1, clip_samples)
                    if np.any(buffers[str(r["source_id"])].samples[start:start + clip_samples])]
            pool.sort(key=lambda pair: stable_key(config.seed, f"crops-{split}", f"{pair[0]}:{pair[1]}"))
            if not pool:
                raise ValueError(f"No nonzero clean crops for {split}.")
            pool_sizes[split] = len(pool)
            noises = sorted(str(r["source_id"]) for r in records if r["role"] == "noise" and r["split"] == split)
            for index in range(config.mixtures_per_split[split_index]):
                case_id = f"{split}-{index:06d}"
                case_seed = int(stable_key(config.seed, "case", case_id)[:16], 16)
                # RNG riêng cho từng case: không phụ thuộc trạng thái random toàn cục.
                rng = np.random.Generator(np.random.PCG64(case_seed))
                clean_id, clean_start = pool[index % len(pool)]
                noise_id = noises[int(rng.integers(len(noises)))]
                noise_audio = buffers[noise_id]
                noise_start = int(rng.integers(noise_audio.n_samples - clip_samples + 1))
                clean = AudioBuffer(buffers[clean_id].samples[clean_start:clean_start + clip_samples], config.sample_rate)
                noise = AudioBuffer(noise_audio.samples[noise_start:noise_start + clip_samples], config.sample_rate)
                snr = config.snr_db[index % len(config.snr_db)]
                mixed = mix_at_snr(clean, noise, snr, peak_limit=config.peak_limit)
                row = {
                    "case_id": case_id, "split": split, "seed": case_seed,
                    "clean_source_id": clean_id, "noise_source_id": noise_id,
                    "clean_start_sample": clean_start, "noise_start_sample": noise_start,
                    "clean_crop_reuse_index": index // len(pool),
                    "sample_rate": config.sample_rate, "n_samples": clip_samples,
                    "requested_snr_db": snr, "component_snr_db": mixed.measured_snr_db,
                    "noise_scale": mixed.noise_scale, "common_gain": mixed.common_gain,
                }
                for label in ("clean", "noise", "noisy"):
                    relative = f"pairs/{split}/{case_id}_{label}.wav"
                    save_wav(output / relative, getattr(mixed, label))
                    row[f"{label}_path"] = relative
                    row[f"{label}_sha256"] = file_sha256(output / relative)
                rows.append(row)
        write_jsonl(output / "mixtures.jsonl", rows)
        report = {
            "schema_version": "m5-v1", "status": "prepared_pending_verification",
            "config": asdict(config), "archive_sha256": archive_hash,
            "archive_name": archive_path.name, "archive_size_bytes": archive_path.stat().st_size,
            "archive_comment": archive_comment, "revision_status": "ZIP comment; not independently authenticated",
            "inventory_counts": dict(Counter(m.folder for m in members)),
            "selected_source_bytes": total_bytes, "selected_clean_seconds": dict(clean_seconds),
            "selection_exclusions": dict(exclusions), "unique_nonoverlapping_clean_crops": pool_sizes,
            "mixture_counts": dict(Counter(str(row["split"]) for row in rows)),
            "upstream_test_usage": "excluded; custom pilot train/validation/test from upstream training only",
            "snr_definition": "whole_clip_mean_square_including_silence_no_VAD_no_demean",
            "preprocessing": {"mono": "mean", "resampling": "shared resample_audio: polyphase Kaiser 5 / zero boundary",
                              "cropping": "Fixed duration, no waveform tiling/padding; incomplete clean tails dropped; crop reuse logged",
                              "gain": "min(1, peak_limit / max_peak_of_clean_scaled_noise_noisy)",
                              "rng": "PCG64 per case; seed derived by SHA256"},
            "terms": {"code": "MIT", "data": "source-specific, see copied raw/README.md",
                      "file_level_mapping": "unavailable; no per-file license assignment or redistribution clearance claimed"},
            "evaluation_framework_status": "pending_member_2",
            "python": platform.python_version(),
            "versions": {name: metadata.version(name) for name in ("speech-enhancement-studio", "numpy", "scipy", "soundfile")},
        }
        package = Path(__file__).resolve().parents[1]
        implementation = {name: file_sha256(package / name) for name in (
            "data/archive.py", "data/splits.py", "data/mixing.py", "data/pipeline.py",
            "audio.py", "core/contracts.py",
        )}
        fingerprint = {"protocol": "m5-v1", "archive_sha256": archive_hash,
                       "config": asdict(config), "implementation_sha256": implementation}
        report["implementation_sha256"] = implementation
        report["dataset_id"] = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    # Đọc lại raw/WAV, kiểm tra cả phép tái tạo từ source, không chỉ tin metadata.
    verification = verify_dataset(output, expected_config=config)
    if file_sha256(archive_path) != archive_hash:
        raise ValueError("Source ZIP changed during preparation.")
    report["status"] = "verified"
    report["verification"] = verification
    write_json(output / "run.json", report)
    return report


def verify_dataset(root: Path, *, expected_config: DatasetConfig | None = None) -> dict[str, object]:
    """Read-only integrity/data checks. Does not evaluate speech enhancement."""
    if expected_config is None:
        values = json.loads((root / "run.json").read_text(encoding="utf-8"))["config"]
        for key in ("mixtures_per_split", "split_ratios", "snr_db"):
            values[key] = tuple(values[key])
        expected_config = DatasetConfig(**values)
    config = expected_config
    records = read_jsonl(root / "sources.jsonl")
    audit = audit_sources(records)
    sources = {}
    for row in records:
        path = _relative_file(root, str(row["path"]))
        if file_sha256(path) != row["sha256"]:
            raise ValueError("Source file hash mismatch.")
        audio = load_wav(path, target_sample_rate=config.sample_rate)
        if audio_sha256(audio) != row["audio_sha256"]:
            raise ValueError("Decoded source hash mismatch.")
        if (row["sample_rate"] != audio.sample_rate or row["n_samples"] != audio.n_samples
                or row["duration_seconds"] != audio.duration_seconds
                or row["source_bytes"] != path.stat().st_size):
            raise ValueError("Source metadata mismatch.")
        sources[str(row["source_id"])] = (row, audio)
    rows = read_jsonl(root / "mixtures.jsonl")
    counts: Counter[str] = Counter()
    ids: set[str] = set()
    max_error = 0.0
    max_residual_error = 0.0
    for row in rows:
        case_id, split = str(row["case_id"]), str(row["split"])
        if case_id in ids or split not in SPLITS:
            raise ValueError("Invalid or duplicated case ID/split.")
        ids.add(case_id)
        counts[split] += 1
        match = re.fullmatch(re.escape(split) + r"-(\d{6})", case_id)
        if match is None or int(match[1]) >= config.mixtures_per_split[SPLITS.index(split)]:
            raise ValueError("Unexpected case ID/index.")
        if (row["seed"] != int(stable_key(config.seed, "case", case_id)[:16], 16)
                or row["requested_snr_db"] != config.snr_db[int(match[1]) % len(config.snr_db)]):
            raise ValueError("Case seed/SNR does not match frozen configuration.")
        selected = {}
        for role in ("clean", "noise"):
            source, audio = sources[str(row[f"{role}_source_id"])]
            if source["split"] != split or source["role"] != role:
                raise ValueError("Mixture references a source in another split/role.")
            start = row[f"{role}_start_sample"]
            length = int(config.sample_rate * config.clip_seconds)
            if isinstance(start, bool) or not isinstance(start, int) or start < 0 or start + length > audio.n_samples:
                raise ValueError("Mixture crop is out of bounds.")
            selected[role] = AudioBuffer(audio.samples[start:start + length], audio.sample_rate)
        if row["sample_rate"] != config.sample_rate or row["n_samples"] != length:
            raise ValueError("Mixture metadata shape/rate mismatch.")
        if row["requested_snr_db"] not in config.snr_db:
            raise ValueError("Unexpected SNR level.")
        regenerated = mix_at_snr(selected["clean"], selected["noise"], row["requested_snr_db"], peak_limit=config.peak_limit)
        loaded = {}
        for role in ("clean", "noise", "noisy"):
            path = _relative_file(root, str(row[f"{role}_path"]))
            if file_sha256(path) != row[f"{role}_sha256"]:
                raise ValueError("Paired WAV hash mismatch.")
            if sf.info(path).subtype != "FLOAT":
                raise ValueError("Paired WAV must use FLOAT storage.")
            audio = load_wav(path, target_sample_rate=None)
            if audio.sample_rate != config.sample_rate or audio.n_samples != length:
                raise ValueError("Paired WAV shape/rate mismatch.")
            if not np.array_equal(audio.samples, getattr(regenerated, role).samples):
                raise ValueError("Paired WAV does not match regeneration from source.")
            if float(np.max(np.abs(audio.samples))) > config.peak_limit + 2e-7:
                raise ValueError("Paired WAV exceeds common headroom limit.")
            loaded[role] = audio
        if (row["noise_scale"] != regenerated.noise_scale or row["common_gain"] != regenerated.common_gain
                or row["component_snr_db"] != regenerated.measured_snr_db):
            raise ValueError("Mixing metadata mismatch.")
        error = abs(component_snr_db(loaded["clean"], loaded["noise"]) - row["requested_snr_db"])
        # Đo thêm residual thực sau float32 addition + WAV readback.
        residual = AudioBuffer(loaded["noisy"].samples - loaded["clean"].samples, config.sample_rate)
        residual_error = abs(component_snr_db(loaded["clean"], residual) - row["requested_snr_db"])
        max_error, max_residual_error = max(max_error, error), max(max_residual_error, residual_error)
        if error > 1e-4 or residual_error > 1e-3:
            raise ValueError("Exported SNR is outside tolerance.")
    if [counts[s] for s in SPLITS] != list(config.mixtures_per_split):
        raise ValueError("Mixture counts do not match configuration.")
    return {"passed": True, "cases_checked": len(rows), "split_audit": audit,
            "max_component_snr_error_db": max_error, "max_residual_snr_error_db": max_residual_error,
            "source_regeneration": "bitwise equal float32 in this runtime", "speech_quality_evaluated": False}
