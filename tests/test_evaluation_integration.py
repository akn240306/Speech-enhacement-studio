import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from speech_enhancement.audio import save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.evaluation.runner import run_benchmark


SCRIPT = Path(__file__).resolve().parents[1] / "examples/evaluate_m5.py"
spec = importlib.util.spec_from_file_location("tutorial_composition", SCRIPT)
composition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(composition)


def fake_dataset(root):
    root.mkdir()
    rng = np.random.default_rng(7)
    time = np.arange(4096) / 16000
    speech = (.1 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    speech[:1024] = 0  # Khoảng nghỉ để automatic estimator có noise-dominant frames.
    noisy = (speech + rng.normal(0, .03, time.size)).astype(np.float32)
    row = {"case_id": "validation-000000", "split": "validation", "requested_snr_db": 5.,
           "n_samples": len(speech), "sample_rate": 16000,
           "noise_source_id": "noise:fake", "clean_source_id": "clean:fake"}
    for role, samples in (("clean", speech), ("noisy", noisy)):
        path = root / f"{role}.wav"
        save_wav(path, AudioBuffer(samples, 16000))
        row[f"{role}_path"] = path.name
        row[f"{role}_sha256"] = composition.file_hash(path)
    # requested_snr_db là metadata giả để test schema/grouping, không claim mixer đạt 5 dB.
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    sources = [{"source_id": row[f"{role}_source_id"], "split": "validation", "group_id": role}
               for role in ("clean", "noise")]
    (root / "sources.jsonl").write_text("\n".join(map(json.dumps, sources)) + "\n", encoding="utf-8")
    for name in ("run.json", "split_audit.json"):
        (root / name).write_text("{}\n", encoding="utf-8")
    return row


def test_synthetic_actual_dsp_runner(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    cases = composition.load_cases(root, "validation", 0)
    methods, configs = composition.build_methods(None)
    rows = run_benchmark(cases, methods, method_configs=configs)
    assert len(rows) == 3 and all(row.status == "ok" for row in rows)
    assert rows[0].snr_improvement_db.value == pytest.approx(0, abs=1e-12)


def test_ema_benchmark_config_and_snapshots(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    legacy = json.loads((SCRIPT.parents[1] / "configs/evaluation_pilot.json").read_text())
    _, defaults = composition.build_methods(None, legacy["method_parameters"])
    values = {"spectral_subtraction": .7, "wiener": .5}
    for method in values:
        assert defaults[method]["temporal_smoothing"] == 0.0
        legacy["method_parameters"][method]["temporal_smoothing"] = values[method]
    restored = json.loads(json.dumps(legacy))["method_parameters"]
    methods, configs = composition.build_methods(None, restored)
    rows = run_benchmark(composition.load_cases(root, "validation", 0), methods, method_configs=configs)
    for row in rows:
        assert row.status == "ok"
        if row.method_id in values:
            assert row.method_config["temporal_smoothing"] == values[row.method_id]
            assert methods[row.method_id].config.temporal_smoothing == values[row.method_id]


def test_loader_rejects_corruption_and_path_escape(tmp_path):
    root = tmp_path / "data"
    row = fake_dataset(root)
    row["noisy_sha256"] = "0" * 64
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash mismatch"):
        composition.load_cases(root, "validation", 0)
    with pytest.raises(ValueError, match="escapes"):
        composition.inside(root, "../outside.wav")


@pytest.mark.parametrize("fault", ["stereo", "rate", "length"])
def test_loader_rejects_native_header_mismatch(tmp_path, fault):
    import soundfile as sf
    root = tmp_path / "data"
    row = fake_dataset(root)
    signal = np.ones((4096, 2) if fault == "stereo" else (4095 if fault == "length" else 4096,),
                     dtype=np.float32)
    sf.write(root / "noisy.wav", signal, 8000 if fault == "rate" else 16000, subtype="FLOAT")
    row["noisy_sha256"] = composition.file_hash(root / "noisy.wav")
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="native mono"):
        composition.load_cases(root, "validation", 0)


def test_metrics_runner_import_without_gui_or_torch():
    script = (
        "import sys; import speech_enhancement.evaluation.metrics; "
        "import speech_enhancement.evaluation.runner; "
        "assert 'torch' not in sys.modules; assert 'PySide6' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True, capture_output=True, text=True)


def test_cli_reports_previews_and_blocks_accidental_test(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    command = [sys.executable, "-B", str(SCRIPT), "--dataset-root", str(root)]
    completed = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    output = Path(completed.stdout.splitlines()[0])
    rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(row["status"] == "ok" for row in rows)
    assert json.loads((output / "run.json").read_text())["status"] == "completed"
    previews = json.loads((output / "previews/index.json").read_text())
    assert previews[0]["missing_methods"] == []
    assert len(list((output / "previews").glob("*-raw.wav"))) == 4
    assert len(list((output / "previews").glob("*.png"))) == 8
    rejected = subprocess.run(command + ["--split", "test"], cwd=tmp_path,
                              text=True, capture_output=True)
    assert rejected.returncode != 0 and "frozen full protocol" in rejected.stderr
    report_script = SCRIPT.with_name("evaluation_report.py")
    report = subprocess.run([sys.executable, "-B", str(report_script), "--run-dir", str(output)],
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    audited = json.loads(report.stdout)
    assert audited["passed"] and audited["n_saved_run0_wavs_checked"] == 3
    assert audited["n_rows_independently_recomputed"] == 3
    assert "1 cases / 3 measured rows" in (output / "report.md").read_text()


@pytest.mark.skipif(not os.environ.get("M8_TUTORIAL_CHECKPOINT"), reason="Optional checkpoint not supplied")
def test_optional_actual_neural_uses_same_runner(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    cases = composition.load_cases(root, "validation", 0)
    methods, configs = composition.build_methods(Path(os.environ["M8_TUTORIAL_CHECKPOINT"]))
    rows = run_benchmark(cases, methods, method_configs=configs, warmup_runs=1, measured_runs=2)
    assert len(rows) == 8 and all(row.status == "ok" for row in rows)
    assert {row.method_id for row in rows} == set(methods)
