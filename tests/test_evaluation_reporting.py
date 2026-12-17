from dataclasses import replace
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.metrics import MetricValue
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark
from speech_enhancement.evaluation.reporting import summarize, write_reports


def sample_rows():
    class Identity:
        def enhance(self, audio, *, noise_reference=None):
            return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "identity")
    a = AudioBuffer(np.array([1, -1], np.float32), 16000)
    b = AudioBuffer(np.array([1.5, -.5], np.float32), 16000)
    cases = [BenchmarkCase(key, b, a) for key in ("a", "b")]
    return run_benchmark(cases, {"identity": Identity()}, method_configs={"identity": {}}, measured_runs=2)


def test_macro_case_first_and_failure_counts():
    rows = sample_rows()
    # Case a có 2 repeats = 0; case b chỉ 1 finite repeat = 10.
    # Mean theo 3 calls sẽ là 3.33; macro theo 2 cases phải là 5.
    rows[2] = replace(rows[2], snr_improvement_db=MetricValue(10., "finite"))
    rows[3] = replace(rows[3], status="error", elapsed_seconds=None,
                      snr_improvement_db=MetricValue(None, "not_computed"))
    result = summarize(rows, ["identity"], 2)
    assert result["all_cases"]["identity"]["snr_improvement_db"]["macro_mean_db"] == 5
    assert result["all_cases"]["identity"]["execution_counts"]["error"] == 1
    assert result["common_complete_case_ids"] == ["a"]


def test_perfect_not_zero_and_exclusive_serialization(tmp_path):
    rows = sample_rows()
    rows[0] = replace(rows[0], output_snr_db=MetricValue(None, "positive_infinity"),
                      snr_improvement_db=MetricValue(None, "nonfinite_operand"))
    write_reports(tmp_path, rows, ["identity"], 2)
    payload = json.loads((tmp_path / "rows.jsonl").read_text().splitlines()[0])
    assert payload["output_snr_db"] == {"value": None, "status": "positive_infinity"}
    with pytest.raises(FileExistsError):
        write_reports(tmp_path, rows, ["identity"], 2)


def test_paired_cases_missing_rows_and_population_spread():
    a = sample_rows()
    b = [replace(row, method_id="other") for row in a]
    b[-1] = replace(b[-1], status="error", elapsed_seconds=None)
    result = summarize(a + b, ["identity", "other"], 2)
    assert result["common_complete_case_ids"] == ["a"]
    missing = summarize(a + b[:-1], ["identity", "other"], 2)
    assert missing["all_cases"]["other"]["n_missing_rows"] == 1
    assert missing["all_cases"]["identity"]["output_snr_db"]["case_population_std_db"] == 0


def test_duplicate_report_rows_rejected_before_writing(tmp_path):
    rows = sample_rows()
    with pytest.raises(ValueError, match="Duplicate"):
        write_reports(tmp_path, rows + [rows[0]], ["identity"], 2)
    assert not list(tmp_path.iterdir())


def test_no_complete_cases_still_produces_honest_charts(tmp_path):
    from speech_enhancement.evaluation.charts import export_charts
    rows = [replace(row, status="error", elapsed_seconds=None) for row in sample_rows()]
    summary = summarize(rows, ["identity"], 2)
    export_charts(tmp_path, rows, ["identity"], summary)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4
    data = json.loads((tmp_path / "figures/data.json").read_text())
    assert data["common_complete_case_ids"] == []
