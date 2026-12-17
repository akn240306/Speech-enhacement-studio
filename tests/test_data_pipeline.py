from dataclasses import replace
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import soundfile as sf

from speech_enhancement.data.archive import file_sha256, inspect_archive
from speech_enhancement.data.pipeline import (
    DatasetConfig, prepare_dataset, read_jsonl, verify_dataset,
)


SCRIPT = Path(__file__).resolve().parents[1] / "examples/m5_prepare_dataset.py"


def wav_bytes(index, *, silence=False):
    # Stereo 8k -> mono 16k dùng đúng shared preprocessing, không chỉ test native 16k.
    rng = np.random.default_rng(index)
    samples = rng.normal(0, 0.03, size=1600).astype(np.float32)
    if silence:
        samples[:] = 0
    stereo = np.column_stack((samples, 0.5 * samples))
    buffer = io.BytesIO()
    sf.write(buffer, stereo, 8000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


@pytest.fixture
def local_zip(tmp_path):
    path = tmp_path / "MS-SNSD-master.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.comment = b"a" * 40
        z.writestr("MS-SNSD-master/README.md", "Synthetic test fixture, not real MS-SNSD data.")
        z.writestr("MS-SNSD-master/LICENSE", "Test fixture only")
        for index in range(9):
            z.writestr(f"MS-SNSD-master/clean_train/p{index:03d}_001.wav", wav_bytes(index))
            z.writestr(f"MS-SNSD-master/noise_train/NoiseType{index}_1.wav", wav_bytes(index + 100))
        z.writestr("MS-SNSD-master/clean_test/clnsp0.wav", wav_bytes(200))
        z.writestr("MS-SNSD-master/noise_test/TestType_1.wav", wav_bytes(201))
    return path


@pytest.fixture
def config():
    return DatasetConfig(clip_seconds=0.1, clean_seconds=0.5, noise_files_per_split=1,
                         mixtures_per_split=(6, 3, 3))


def test_real_io_regeneration_repeatability_and_archive_unchanged(tmp_path, local_zip, config):
    archive_before = file_sha256(local_zip)
    first, second = tmp_path / "first", tmp_path / "second"
    report = prepare_dataset(local_zip, first, config)
    prepare_dataset(local_zip, second, config)
    assert report["status"] == "verified" and report["verification"]["cases_checked"] == 12
    assert report["verification"]["max_residual_snr_error_db"] < 1e-3
    assert report["inventory_counts"] == {"clean_train": 9, "clean_test": 1, "noise_train": 9, "noise_test": 1}
    assert file_sha256(local_zip) == archive_before
    assert verify_dataset(first) == report["verification"]
    assert {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()} == {
        p.relative_to(second): p.read_bytes() for p in second.rglob("*") if p.is_file()}
    sources = read_jsonl(first / "sources.jsonl")
    assert all("_train/" in row["archive_member"] for row in sources)
    assert all(row["original_sample_rate"] == 8000 and row["original_channels"] == 2 for row in sources)
    assert all(row["speaker_id"] is None for row in sources)
    cases = read_jsonl(first / "mixtures.jsonl")
    for row in cases:
        assert sf.info(first / row["noisy_path"]).subtype == "FLOAT"
        assert row["n_samples"] == 1600 and row["sample_rate"] == 16000
    assert any(row["clean_crop_reuse_index"] > 0 for row in cases)
    with pytest.raises(FileExistsError):
        prepare_dataset(local_zip, first, config)
    assert file_sha256(local_zip) == archive_before


@pytest.mark.parametrize("what", ["source", "pair", "cross_split", "crop", "metadata", "path_escape", "seed", "snr"])
def test_verifier_detects_corruption_and_protocol_errors(tmp_path, local_zip, config, what):
    output = tmp_path / "dataset"
    prepare_dataset(local_zip, output, config)
    sources = read_jsonl(output / "sources.jsonl")
    rows = read_jsonl(output / "mixtures.jsonl")
    if what == "source":
        with (output / sources[0]["path"]).open("ab") as stream:
            stream.write(b"corruption")
    elif what == "pair":
        (output / rows[0]["noisy_path"]).write_bytes(b"corruption")
    else:
        if what == "cross_split":
            rows[0]["clean_source_id"] = next(r["source_id"] for r in sources if r["role"] == "clean" and r["split"] == "test")
        elif what == "crop":
            rows[0]["clean_start_sample"] = -1
        elif what == "metadata":
            rows[0]["common_gain"] = -10
        elif what == "seed":
            rows[0]["seed"] += 1
        elif what == "snr":
            rows[0]["requested_snr_db"] = 5
        else:
            rows[0]["noisy_path"] = "../outside.wav"
        (output / "mixtures.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        verify_dataset(output)


@pytest.mark.parametrize("name", ["../escape.wav", "/absolute.wav", "C:/absolute.wav", "MS-SNSD-master/../escape.wav", "root\\escape.wav"])
def test_unsafe_zip_names_rejected_without_extracting(tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"x")
    with zipfile.ZipFile(archive) as z, pytest.raises(ValueError, match="Unsafe"):
        inspect_archive(z)


def test_symlink_members_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    info = zipfile.ZipInfo("root/link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(info, "../../target")
    with zipfile.ZipFile(archive) as z, pytest.raises(ValueError, match="Unsafe"):
        inspect_archive(z)


@pytest.mark.parametrize("changes", [
    {"seed": True}, {"clip_seconds": 0}, {"clip_seconds": 1/30000},
    {"clean_seconds": float("nan")}, {"mixtures_per_split": (1, 0, 1)},
    {"noise_files_per_split": 0}, {"max_source_bytes": 0},
    {"snr_db": (5, 5)}, {"snr_db": (float("nan"),)}, {"peak_limit": 1},
])
def test_invalid_config(changes):
    with pytest.raises((ValueError, TypeError)):
        DatasetConfig(**changes)


def test_budget_failure_never_marks_run_successful(tmp_path, local_zip, config):
    output = tmp_path / "incomplete"
    with pytest.raises(ValueError, match="Insufficient"):
        prepare_dataset(local_zip, output, replace(config, max_source_bytes=1))
    assert not (output / "run.json").exists()
    assert file_sha256(local_zip)


def test_duplicate_audio_and_silence_are_excluded_before_splitting_crops(tmp_path, local_zip, config):
    # Different filenames/groups, identical waveform: deduplicate across all splits.
    with zipfile.ZipFile(local_zip, "a") as archive:
        archive.writestr("MS-SNSD-master/clean_train/p999_001.wav", wav_bytes(0))
        archive.writestr("MS-SNSD-master/clean_train/p998_001.wav", wav_bytes(0, silence=True))
    output = tmp_path / "deduplicated"
    report = prepare_dataset(local_zip, output, replace(config, clean_seconds=1.2))
    sources = read_jsonl(output / "sources.jsonl")
    assert len({r["audio_sha256"] for r in sources}) == len(sources)
    assert not any("p998_001.wav" in r["path"] for r in sources)
    # Selection may reach its quota before reading the extra candidate; the invariant
    # above is required regardless of the number of exclusions encountered.
    assert report["verification"]["passed"]


def test_cli_prepare_verify_and_no_overwrite(tmp_path, local_zip, config):
    config_path = tmp_path / "config.json"
    from dataclasses import asdict
    config_path.write_text(json.dumps(asdict(config)))
    output = tmp_path / "cli output"
    command = [sys.executable, "-B", str(SCRIPT), "--archive", str(local_zip),
               "--config", str(config_path), "--output-dir", str(output)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    verify = subprocess.run([sys.executable, "-B", str(SCRIPT), "--verify-only", str(output)],
                            capture_output=True, text=True, timeout=30)
    assert verify.returncode == 0, verify.stderr
    assert json.loads(verify.stdout)["passed"]
    before = (output / "run.json").read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert repeated.returncode != 0 and "already exists" in repeated.stderr
    assert (output / "run.json").read_bytes() == before
