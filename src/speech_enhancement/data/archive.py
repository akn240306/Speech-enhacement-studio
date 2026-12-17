"""Đọc ZIP local có giới hạn; không extractall, không chạy code trong archive."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

import numpy as np
import soundfile as sf

from ..audio import resample_audio, to_mono
from ..core.contracts import AudioBuffer


UPSTREAM_FOLDERS = ("clean_train", "clean_test", "noise_train", "noise_test")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audio_sha256(audio: AudioBuffer) -> str:
    # Hash ở mono/target rate còn phát hiện bản sao chỉ khác WAV metadata.
    prefix = f"float32-le:{audio.sample_rate}:{audio.n_samples}:".encode()
    return hashlib.sha256(prefix + audio.samples.astype("<f4").tobytes()).hexdigest()


@dataclass(frozen=True)
class ArchiveMember:
    name: str
    folder: str
    size_bytes: int
    crc32: int
    group_id: str

    @property
    def role(self) -> str:
        return self.folder.split("_")[0]


def inspect_archive(archive: zipfile.ZipFile) -> tuple[list[ArchiveMember], dict[str, bytes]]:
    members = []
    evidence: dict[str, bytes] = {}
    seen: set[str] = set()
    roots: set[str] = set()
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        mode = item.external_attr >> 16
        if (path.is_absolute() or ".." in path.parts or "\\" in item.filename
                or re.match(r"^[A-Za-z]:", item.filename) or stat.S_ISLNK(mode)):
            raise ValueError(f"Unsafe ZIP member: {item.filename}")
        if item.filename in seen:
            raise ValueError(f"Duplicate ZIP member: {item.filename}")
        seen.add(item.filename)
        if item.is_dir():
            continue
        if len(path.parts) == 2 and path.name in {"README.md", "LICENSE"}:
            if item.file_size > 1_048_576:
                raise ValueError("Archive documentation exceeds 1 MiB.")
            evidence[path.name] = archive.read(item)
            roots.add(path.parts[0])
        if (len(path.parts) != 3 or path.parts[1] not in UPSTREAM_FOLDERS
                or path.suffix.lower() != ".wav"):
            continue
        roots.add(path.parts[0])
        folder = path.parts[1]
        if folder == "clean_train":
            match = re.fullmatch(r"(p\d+)_\d+", path.stem)
            # Đây là nhóm TỪ TÊN FILE, không phải bảng xác minh speaker identity.
            group = match[1] if match else f"recording:{path.stem}"
        elif folder == "noise_train":
            group = re.sub(r"_\d+$", "", path.stem).casefold()
            # Hai cách viết này cùng xuất hiện trong ZIP gốc.
            if group == "airportannouncement":
                group = "airportannouncements"
        else:
            group = f"upstream-held-out:{path.stem}"
        members.append(ArchiveMember(item.filename, folder, item.file_size, item.CRC, group))
    if len(roots) != 1 or "README.md" not in evidence or "LICENSE" not in evidence:
        raise ValueError("Expected one MS-SNSD root with README.md and LICENSE.")
    if not any(m.folder == "clean_train" for m in members) or not any(
        m.folder == "noise_train" for m in members
    ):
        raise ValueError("Archive needs clean_train and noise_train WAV files.")
    return sorted(members, key=lambda m: m.name), evidence


def read_member(
    archive: zipfile.ZipFile, member: ArchiveMember, sample_rate: int
) -> tuple[bytes, AudioBuffer, dict[str, object]]:
    payload = archive.read(member.name)  # zipfile kiểm tra CRC khi đọc hết member.
    with sf.SoundFile(io.BytesIO(payload)) as stream:
        if stream.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError(f"Member is not WAV content: {member.name}")
        info = {"original_sample_rate": stream.samplerate, "original_channels": stream.channels,
                "original_frames": stream.frames, "original_subtype": stream.subtype}
        samples = stream.read(dtype="float32", always_2d=True)
    audio = resample_audio(AudioBuffer(to_mono(samples), int(info["original_sample_rate"])), sample_rate)
    return payload, audio, info
