"""Unit and synthetic smoke tests for the expanded MS-SNSD pipeline."""

from __future__ import annotations

from pathlib import Path
import csv
import json
import numpy as np
import pytest

from speech_enhancement.audio import save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.data.archive import file_sha256
from speech_enhancement.data.mixing import mix_at_snr
from speech_enhancement.data.pipeline import read_jsonl, write_json, write_jsonl
from speech_enhancement.expanded.dataset import (
    ExpandedDatasetConfig,
    _build_speaker_clips,
    normalize_noise_category,
    parse_clean_speaker_group,
)
from speech_enhancement.expanded.dsp_tuning import run_dsp_grid_search, verify_dsp_tuning_equivalence
from speech_enhancement.expanded.mixing import BoundedAudioCache, reconstruct_mixture
from speech_enhancement.expanded.reporting import generate_dsp_tuning_plots, write_frozen_benchmark_config
from speech_enhancement.expanded.training import ExpandedTrainConfig, train_expanded_model
from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser
from speech_enhancement.methods.neural_complex import ComplexNeuralSpectralMaskDenoiser
from speech_enhancement.ml.checkpoint import load_checkpoint as load_mag_ckpt
from speech_enhancement.ml_complex.checkpoint import load_checkpoint as load_cplx_ckpt
from speech_enhancement.transforms.stft import STFTConfig


def _make_sine_wav(path: Path, sr: int, n_samples: int, freq: float, amp: float = 0.2) -> tuple[str, int]:
    t = np.arange(n_samples, dtype=np.float64) / sr
    samples = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    save_wav(path, AudioBuffer(samples, sr))
    return file_sha256(path), n_samples


def test_normalize_noise_category() -> None:
    assert normalize_noise_category("AirportAnnouncement_11") == "AirportAnnouncements"
    assert normalize_noise_category("AirportAnnouncements_3") == "AirportAnnouncements"
    assert normalize_noise_category("Neighbor_2") == "NeighborSpeaking"
    assert normalize_noise_category("NeighborSpeaking_14") == "NeighborSpeaking"
    # Must NOT merge distinct categories
    assert normalize_noise_category("Cafe_1") == "Cafe"
    assert normalize_noise_category("CafeTeria_1") == "CafeTeria"
    assert normalize_noise_category("WasherDryer_1") == "WasherDryer"
    assert normalize_noise_category("Washing_1") == "Washing"


def test_parse_clean_speaker_group() -> None:
    assert parse_clean_speaker_group("p234_001") == "p234"
    assert parse_clean_speaker_group("p376_299") == "p376"
    assert parse_clean_speaker_group("clnsp10") == "recording:clnsp10"


def test_speaker_clip_construction_same_speaker_non_overlapping(tmp_path: Path) -> None:
    sr = 16000
    sources = {}
    for spk in ("p100", "p101"):
        items = []
        for i in range(6):
            p = tmp_path / f"{spk}_{i:03d}.wav"
            h, n = _make_sine_wav(p, sr, 24000, 220.0 + i * 20.0)  # 1.5s each -> 9s total
            items.append({
                "source_id": f"clean_train:{spk}_{i:03d}",
                "relative_path": f"clean_train/{spk}_{i:03d}.wav",
                "absolute_path": str(p),
                "file_sha256": h,
                "n_samples": n,
                "zero_energy": False,
            })
        sources[spk] = items

    cfg = ExpandedDatasetConfig(
        source_root=tmp_path,
        output_root=tmp_path / "out",
        sample_rate=sr,
        clip_samples=64000,
    )
    clips = _build_speaker_clips("train", sources, target_total=4, config=cfg)
    assert len(clips) == 4
    for c in clips:
        assert c["n_samples"] == 64000
        # All segments belong strictly to the clip's own speaker group
        assert all(c["speaker_group"] in seg["source_id"] for seg in c["segments"])
        assert sum(seg["end_sample"] - seg["start_sample"] for seg in c["segments"]) == 64000


def test_bounded_audio_cache_and_no_test_mixing(tmp_path: Path) -> None:
    sr = 16000
    p_clean = tmp_path / "clean.wav"
    p_noise = tmp_path / "noise.wav"
    hc, _ = _make_sine_wav(p_clean, sr, 16000, 300.0)
    hn, _ = _make_sine_wav(p_noise, sr, 16000, 1000.0, amp=0.1)

    cache = BoundedAudioCache(max_bytes=16000 * 4)  # holds only 1 file
    cache.get(str(p_clean), sr)
    assert cache.misses == 1
    cache.get(str(p_clean), sr)
    assert cache.hits == 1
    cache.get(str(p_noise), sr)  # evicts clean
    assert cache.current_bytes <= 16000 * 4

    test_entry = {
        "case_id": "test-000000",
        "split": "test",
        "sample_rate": sr,
        "n_samples": 16000,
        "clean_source_segments": [{"absolute_path": str(p_clean), "start_sample": 0, "end_sample": 16000}],
        "noise_source_absolute_path": str(p_noise),
        "noise_start_sample": 0,
        "noise_end_sample": 16000,
        "requested_snr_db": 5.0,
    }
    with pytest.raises(ValueError, match="train/validation"):
        reconstruct_mixture(test_entry, cache)


def _write_synthetic_manifests(tmp_path: Path, n_train: int = 4, n_val: int = 2) -> tuple[Path, Path]:
    sr = 16000
    n_s = 8000  # 0.5s for fast smoke tests
    tr_entries = []
    va_entries = []

    rng = np.random.Generator(np.random.PCG64(42))
    for split, count, out_list in (("train", n_train, tr_entries), ("validation", n_val, va_entries)):
        for i in range(count):
            pc = tmp_path / f"{split}_c_{i}.wav"
            pn = tmp_path / f"{split}_n_{i}.wav"
            c_s = (0.2 * np.sin(2 * np.pi * (200 + 30 * i) * np.arange(n_s) / sr)).astype(np.float32)
            n_s_arr = (0.1 * rng.standard_normal(n_s)).astype(np.float32)
            save_wav(pc, AudioBuffer(c_s, sr))
            save_wav(pn, AudioBuffer(n_s_arr, sr))
            mx = mix_at_snr(AudioBuffer(c_s, sr), AudioBuffer(n_s_arr, sr), 5.0)
            out_list.append({
                "case_id": f"{split}-{i:06d}",
                "split": split,
                "clean_clip_id": f"{split}-clean-{i:05d}",
                "speaker_group": f"p{i}",
                "clean_source_segments": [{
                    "source_id": f"c:{i}",
                    "relative_path": f"{split}_c_{i}.wav",
                    "absolute_path": str(pc),
                    "file_sha256": file_sha256(pc),
                    "start_sample": 0,
                    "end_sample": n_s,
                    "order": 0,
                }],
                "noise_category": "Babble",
                "noise_source_id": f"n:{i}",
                "noise_source_path": f"{split}_n_{i}.wav",
                "noise_source_absolute_path": str(pn),
                "noise_start_sample": 0,
                "noise_end_sample": n_s,
                "requested_snr_db": 5.0,
                "component_snr_db": mx.measured_snr_db,
                "noise_scale": mx.noise_scale,
                "common_gain": mx.common_gain,
                "sample_rate": sr,
                "n_samples": n_s,
            })

    tr_path = tmp_path / "train_manifest.jsonl"
    va_path = tmp_path / "validation_manifest.jsonl"
    write_jsonl(tr_path, tr_entries)
    write_jsonl(va_path, va_entries)
    return tr_path, va_path


@pytest.mark.parametrize("kind", ["magnitude", "complex"])
def test_expanded_training_smoke_and_checkpoint_reload(tmp_path: Path, kind: str) -> None:
    tr_path, va_path = _write_synthetic_manifests(tmp_path)
    out_dir = tmp_path / f"run_{kind}"
    cfg = ExpandedTrainConfig(
        model_kind=kind,
        train_manifest=tr_path,
        val_manifest=va_path,
        output_dir=out_dir,
        seed=0,
        epochs=1,
        batch_size=32,
        num_threads=2,
        chunk_recordings=2,
    )
    res = train_expanded_model(cfg, log=lambda _: None)
    assert res["status"] == "completed"
    assert res["best_epoch"] == 1
    best = Path(res["best_checkpoint_path"])
    assert (best / "weights.pt").is_file()
    assert (best / "metadata.json").is_file()

    # Verify compatibility with production loaders and waveform adapters
    noisy = AudioBuffer(np.zeros(8000, dtype=np.float32), 16000)
    if kind == "magnitude":
        load_mag_ckpt(best)
        denoiser = NeuralSpectralMaskDenoiser(best)
    else:
        load_cplx_ckpt(best)
        denoiser = ComplexNeuralSpectralMaskDenoiser(best)
    enhanced = denoiser.enhance(noisy)
    assert enhanced.audio.n_samples == 8000
    assert np.isfinite(enhanced.audio.samples).all()


def test_dsp_grid_search_equivalence_and_outputs(tmp_path: Path) -> None:
    _, va_path = _write_synthetic_manifests(tmp_path, n_train=2, n_val=2)
    out_dir = tmp_path / "dsp_tuning"
    res = run_dsp_grid_search(va_path, out_dir, log=lambda _: None)
    assert res["n_ss_configs"] == 60
    assert res["n_wiener_configs"] == 15
    assert res["equivalence_max_abs_diff"] <= 1e-6
    assert (out_dir / "spectral_subtraction_grid.csv").is_file()
    assert (out_dir / "wiener_grid.csv").is_file()
    assert (out_dir / "best_spectral_subtraction.json").is_file()
    assert (out_dir / "best_wiener.json").is_file()
    assert (out_dir / "tuning_report.md").is_file()


def test_expanded_ema_optimized_waveform_and_snr_equivalence(tmp_path: Path) -> None:
    _, manifest = _write_synthetic_manifests(tmp_path, n_train=1, n_val=1)
    difference = verify_dsp_tuning_equivalence(
        read_jsonl(manifest), STFTConfig(), BoundedAudioCache(),
        temporal_smoothing_values=(0.0, .3, .5, .7, .9),
    )
    assert difference <= 1e-6


def test_expanded_grid_and_frozen_config_record_ema(tmp_path: Path, monkeypatch) -> None:
    from speech_enhancement.expanded import dsp_tuning

    # Exercise a tiny grid in Cloud. The real validation search is a local task.
    for name, values in (("SS_ALPHAS", (1.5,)), ("SS_BETAS", (.02,)),
                         ("WIENER_FLOORS", (.1,)), ("LOW_ENERGY_FRACTIONS", (.2,))):
        monkeypatch.setattr(dsp_tuning, name, values)
    _, manifest = _write_synthetic_manifests(tmp_path, n_train=1, n_val=1)
    output = tmp_path / "dsp_tuning"
    candidates = (0.0, .7)
    result = run_dsp_grid_search(manifest, output, log=lambda _: None, temporal_smoothing_values=candidates)
    for method in ("spectral_subtraction", "wiener"):
        with (output / f"{method}_grid.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert {float(row["temporal_smoothing"]) for row in rows} == set(candidates)
        assert all(row["n_failures"] == "0" for row in rows)
        assert result[f"best_{method}"]["temporal_smoothing"] in candidates
    generate_dsp_tuning_plots(output)
    assert (output / "dsp_tuning_plots.png").stat().st_size > 0

    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "test_manifest.jsonl").write_text("{}", encoding="utf-8")
    for method in ("magnitude", "complex"):
        directory = tmp_path / method
        directory.mkdir()
        write_json(directory / "validation_results.json", {
            "best_checkpoint_path": str(directory), "weights_sha256": "fixture", "best_epoch": 0,
            "best_validation": {"validation_mean_snr_improvement": 0},
        })
    frozen = write_frozen_benchmark_config(tmp_path / "frozen.json", tmp_path, tmp_path)
    assert frozen["benchmark_executed"] is False
    for method in ("spectral_subtraction", "wiener"):
        expected = json.loads((output / f"best_{method}.json").read_text())["best_config"]["temporal_smoothing"]
        assert frozen["methods"][method]["temporal_smoothing"] == expected
