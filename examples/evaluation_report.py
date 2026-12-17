"""Audit độc lập các WAV run 0 và xuất báo cáo/bộ evidence để thuyết trình.

Không inference lần nữa, không thay scores, không sửa artifacts đã có.
"""

from collections import defaultdict
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import shutil
from statistics import mean

import numpy as np

from speech_enhancement.audio import load_wav
from speech_enhancement.evaluation.reporting import write_json_new
from speech_enhancement.evaluation.runner import waveform_sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def strict_json_line(text):
    def invalid(value):
        raise ValueError(f"Nonstandard JSON number: {value}")
    return json.loads(text, parse_constant=invalid)


def independent_snr(clean, observed):
    """Oracle thứ hai: tổng dot products + log tỷ số, không gọi metric production."""
    reference = clean.samples.astype(np.float64)
    error = observed.samples.astype(np.float64) - reference
    signal_energy, error_energy = float(reference @ reference), float(error @ error)
    if signal_energy == 0:
        return None, "undefined_reference"
    if error_energy == 0:
        return None, "positive_infinity"
    return 10 * math.log10(signal_energy / error_energy), "finite"


def audit_run(directory):
    run, summary = read_json(directory / "run.json"), read_json(directory / "summary.json")
    rows = [strict_json_line(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    outputs = read_json(directory / "outputs.json")
    keys = {(r["case_id"], r["method_id"], r["run_index"]) for r in rows}
    expected = len(run["case_ids"]) * len(run["method_order"]) * run["measured_runs"]
    if len(rows) != expected or len(keys) != expected:
        raise AssertionError("Incomplete or duplicated rows")
    root = Path(run["dataset_root"])
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["case_id"], row["method_id"])].append(row)
    checked, max_difference, unstable = 0, 0., []
    for item in outputs:
        path = directory / item["path"]
        if sha256(path.read_bytes()).hexdigest() != item["file_sha256"]:
            raise AssertionError("Output WAV file hash mismatch")
        output = load_wav(path, target_sample_rate=None)
        if waveform_sha256(output) != item["waveform_sha256"]:
            raise AssertionError("Output WAV decoded samples differ from measured waveform")
        metadata = run["case_metadata"][item["case_id"]]
        for role in ("clean", "noisy"):
            if sha256((root / metadata[f"{role}_path"]).read_bytes()).hexdigest() != metadata[f"{role}_sha256"]:
                raise AssertionError("Source WAV changed before independent audit")
        clean = load_wav(root / metadata["clean_path"], target_sample_rate=None)
        noisy = load_wav(root / metadata["noisy_path"], target_sample_rate=None)
        before, before_status = independent_snr(clean, noisy)
        after, after_status = independent_snr(clean, output)
        metrics = {"input_snr_db": (before, before_status), "output_snr_db": (after, after_status),
                   "snr_improvement_db": ((after - before, "finite")
                                          if before_status == after_status == "finite"
                                          else (None, "nonfinite_operand"))}
        candidates = grouped[(item["case_id"], item["method_id"])]
        if len({row["output_waveform_sha256"] for row in candidates if row["status"] == "ok"}) > 1:
            unstable.append([item["case_id"], item["method_id"]])
        for row in candidates:
            if row["status"] != "ok" or row["output_waveform_sha256"] != item["waveform_sha256"]:
                continue
            for key, (expected_value, expected_status) in metrics.items():
                actual = row[key]
                if actual["status"] != expected_status:
                    raise AssertionError("Metric status mismatch")
                if expected_value is not None:
                    difference = abs(actual["value"] - expected_value)
                    max_difference = max(max_difference, difference)
                    if difference > 1e-9:
                        raise AssertionError("Independent SNR recomputation mismatch")
            checked += 1
    return run, summary, rows, {
        "passed": True, "n_rows": len(rows), "n_unique_keys": len(keys),
        "n_saved_run0_wavs_checked": len(outputs), "n_rows_independently_recomputed": checked,
        "maximum_metric_difference_db": max_difference,
        "cases_with_varying_repeat_output_hashes": unstable,
        "method": "WAV readback + decoded hash + independent float64 dot-product SNR",
        "no_extra_inference": True,
    }


def facts_for_presenter(run, summary, rows):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and row["snr_improvement_db"]["status"] == "finite":
            groups[(row["case_id"], row["method_id"])].append(row["snr_improvement_db"]["value"])
    per_method = {}
    for method in run["method_order"]:
        values = {case_id: mean(groups[(case_id, method)]) for case_id in run["case_ids"]
                  if groups[(case_id, method)]}
        ordered = sorted(values.items(), key=lambda item: item[1])
        per_method[method] = {"n_positive_improvement_cases": sum(v > 1e-9 for v in values.values()),
                              "n_negative_improvement_cases": sum(v < -1e-9 for v in values.values()),
                              "worst_case": list(ordered[0]) if ordered else None,
                              "best_case": list(ordered[-1]) if ordered else None,
                              "per_case_improvement_db": values}
    return {"protocol_prepared_client_date": run.get("protocol_prepared_client_date"),
            "run_id": run.get("run_id"), "split": run["split"],
            "n_cases": len(run["case_ids"]), "n_rows": len(rows), "method_order": run["method_order"],
            "n_clean_source_ids": len({m["clean_source_id"] for m in run["case_metadata"].values()}),
            "n_clean_filename_groups": len({m["clean_group"] for m in run["case_metadata"].values()}),
            "noise_source_ids": sorted({m["noise_source_id"] for m in run["case_metadata"].values()}),
            "noise_labels": sorted({m["noise_type"] for m in run["case_metadata"].values()}),
            "processor": run["processor"], "summary": summary, "case_analysis": per_method,
            "subjective_listening_performed": False,
            "interpretation": "Measured waveform fidelity/CPU cost on this pilot; no MOS/STOI/PESQ or universal quality claim."}


def f(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def report_markdown(run, summary, facts, audit, figure_prefix):
    methods = run["method_order"]
    lines = ["# Evaluation — kết quả đo thực tế", "", "Ngày trình bày dữ liệu: 2026-12-13.", "",
             f"Run: `{facts['run_id']}`; split **{run['split']}**; **{facts['n_cases']} cases / {facts['n_rows']} measured rows**.", "",
             "## 1. Protocol và phạm vi", "",
             "Cùng noisy WAV cho Noisy baseline, Spectral Subtraction, Wiener và Neural; noise_reference=None. "
             f"CPU, native thread request 1/Torch threads 1, {run['warmup_runs']} warm-up và {run['measured_runs']} measured calls/case/method. "
             "Defaults DSP và checkpoint epoch 2 được freeze trước khi đo test, không retune theo kết quả.", "",
             f"Máy đo: **{run['processor']}**, {run['platform']}; Python {run['python'].split()[0]}.", "",
             "SNR là full-recording waveform fidelity: 10 log10(sum(clean²)/sum((clean-output)²)). "
             "Không normalize/gain-match/crop/shift/VAD. Trung bình metrics trong case trước, sau đó macro-average cases. "
             f"Timing: median {run['measured_runs']} calls trong case, rồi trung bình các case medians; không gồm đọc WAV, "
             "load model, copies, metrics hoặc plots. Noisy copy time không phải denoise latency.", "",
             "## 2. Bảng tổng hợp", "",
             "| Method | Input SNR dB | Output SNR dB | Improvement dB | SD Improvement giữa cases | Mean case-median ms | RTF | OK rows |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        item = summary["all_cases"][method]
        timing = item["elapsed_seconds"]["mean_of_case_medians"]
        copy_only = item["timing_kind"] == "copy_only"
        lines.append(f"| {method} | {f(item['input_snr_db']['macro_mean_db'])} | {f(item['output_snr_db']['macro_mean_db'])} | "
                     f"{f(item['snr_improvement_db']['macro_mean_db'])} | {f(item['snr_improvement_db']['case_population_std_db'])} | "
                     f"{'copy-only' if copy_only else f(timing * 1000 if timing is not None else None)} | "
                     f"{'copy-only' if copy_only else f(item['rtf']['mean_of_case_medians'], 5)} | {item['execution_counts'].get('ok', 0)} |")
    lines += ["", f"Common complete cases: **{len(summary['common_complete_case_ids'])}/{facts['n_cases']}**. "
              f"Execution counts: `{run['execution_counts']}`. Missing/nonfinite/failure counts đầy đủ trong summary.json; "
              "bảng này không được dùng để xếp hạng unpaired means khi coverage khác nhau.", "",
              "SD là độ phân tán mô tả của case means trong pilot, không phải confidence interval hoặc chứng cứ significance.", ""]
    candidates = [m for m in methods if summary["all_cases"][m]["timing_kind"] != "copy_only"]
    ranked = sorted(candidates, key=lambda m: summary["all_cases"][m]["snr_improvement_db"]["macro_mean_db"]
                    if summary["all_cases"][m]["snr_improvement_db"]["macro_mean_db"] is not None else -math.inf, reverse=True)
    ranking = (f"Trong phép đo này, thứ tự **mean waveform SNR Improvement** là: {' > '.join(ranked)}. "
               "Đây là thứ tự theo metric/split đã chọn; không đồng nghĩa thứ tự intelligibility hoặc mọi môi trường."
               if len(summary["common_complete_case_ids"]) == facts["n_cases"]
               else "Coverage không đầy đủ: không xếp hạng các unpaired means; đọc common-case tables và failure counts.")
    lines += [ranking, "",
              "## 3. Theo điều kiện nhiễu", ""]
    for group_key, heading in (("by_requested_snr", "Theo requested SNR"), ("by_noise_type", "Theo noise label"),
                                ("by_noise_and_requested_snr", "Theo noise label × requested SNR")):
        lines += [f"### {heading}", "", "| Điều kiện | n common cases | " + " | ".join(candidates) + " |",
                  "|---|---:|" + "---:|" * len(candidates)]
        for label, bucket in summary[group_key].items():
            table = bucket["common_complete_cases"]
            values = " | ".join(f(table[m]["snr_improvement_db"]["macro_mean_db"]) for m in candidates)
            lines.append(f"| `{label}` | {table[methods[0]]['n_cases']} | {values} |")
        lines += ["", "Các số ở bảng trên là **mean SNR Improvement (dB)**.", ""]
    lines += ["## 4. Phân tích từng case", "",
              "| Method | Cases Improvement >0 | Cases Improvement <0 | Worst case / dB | Best case / dB |",
              "|---|---:|---:|---|---|"]
    for method in candidates:
        item = facts["case_analysis"][method]
        worst, best = item["worst_case"], item["best_case"]
        worst_text = f"{worst[0]} / {f(worst[1])}" if worst else "N/A"
        best_text = f"{best[0]} / {f(best[1])}" if best else "N/A"
        lines.append(f"| {method} | {item['n_positive_improvement_cases']} | {item['n_negative_improvement_cases']} | "
                     f"{worst_text} | {best_text} |")
    lines += ["", "Worst/best được chọn **sau khi xem kết quả**, chỉ để phân tích lỗi. "
              "Preview cases được chọn từ metadata trước scores (một case/noise×SNR); không thay case vì output tệ.", "",
              "## 5. Hình và audio", ""]
    for name, caption in (("improvement_cases.png", "Mỗi điểm là một case, hình thoi đen là macro mean; giữ cả điểm âm."),
                          ("output_snr_by_input.png", "Output SNR theo requested input SNR, có Noisy baseline."),
                          ("output_snr_by_noise.png", "Output SNR theo noise label."),
                          ("latency_cases.png", "Mỗi giá trị timing là median các repeats trong một case; bỏ copy baseline.")):
        lines += [f"![{caption}]({figure_prefix}/{name})", "", caption, ""]
    lines += ["Audio run 0 của mọi case/method có trong `waveforms/`, được map bởi `outputs.json`. "
              "`previews/index.json` chứa các cases chọn trước, file stems và common listening gain. "
              "Raw WAV giữ nguyên scaling cho audit; listening copies dùng chung gain trong case, không dùng để tính metric.", "",
              "**Chưa có subjective listening/MOS study.** Không tự kết luận speech dễ hiểu hoặc ít khó chịu hơn chỉ từ SNR/plots.", "",
              "## 6. Audit độc lập", "",
              f"Đã readback **{audit['n_saved_run0_wavs_checked']} WAV outputs**, kiểm file/decoded hashes và tính SNR lại "
              f"bằng dot products float64 cho **{audit['n_rows_independently_recomputed']} rows** có cùng output hash. "
              f"Sai khác lớn nhất: **{audit['maximum_metric_difference_db']:.3g} dB**. Không chạy inference lại để tạo đáp án.", "",
              "## 7. Giới hạn và phát biểu được phép", "",
              f"Custom pilot lấy từ upstream training, không phải official MS-SNSD test. "
              f"{facts['n_cases']} mixtures chỉ dùng {facts['n_clean_source_ids']} clean source IDs, "
              f"{facts['n_clean_filename_groups']} filename groups và {len(facts['noise_source_ids'])} noise source files: {facts['noise_source_ids']}. "
              "Speaker/original-recording identity và per-file license mapping chưa được xác minh đầy đủ. "
              "Crops/cases có thể phụ thuộc cùng nguồn; không xem số mixtures là số người độc lập.", "",
              "Timing đo trên một máy, một fixed method order; còn ảnh hưởng cache/scheduling/power/background load. "
              "Native thread env variables là requests; Torch thread count được đọc lại. "
              "RTF thấp là bằng chứng chi phí offline ở đây, chưa chứng minh streaming real-time.", "",
              "Training mask MSE khác waveform SNR. Đây là ba baselines cụ thể, không đại diện cho toàn bộ DSP hoặc deep learning. "
              "Giữ cả negative Improvements và không retrain/retune để làm bảng test đẹp hơn.", "",
              "## 8. Tái lập", "", "```bash",
              "python -B examples/evaluate_m5.py --config configs/evaluation_pilot.json --final-test",
              "python -B examples/evaluation_report.py --run-dir RESULTS_DIRECTORY",
              "```", "", "Thay RESULTS_DIRECTORY bằng folder mới thực tế được CLI in ra. "
              "Run mới có thể khác timing; chỉ kỳ vọng tái lập numerical outputs trong runtime tương thích. "
              "run.json/facts.json/audit.json và frozen config ghi đủ hashes/versions/protocol.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--publish-docs", action="store_true", help="Save a new project documentation/evidence bundle")
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    run, summary, rows, audit = audit_run(directory)
    run["run_id"] = directory.name
    facts = facts_for_presenter(run, summary, rows)
    write_json_new(directory / "audit.json", audit)
    write_json_new(directory / "facts.json", facts)
    with (directory / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(report_markdown(run, summary, facts, audit, "figures"))
    if args.publish_docs:
        root = Path(__file__).resolve().parents[1]
        assets = root / "docs/assets/evaluation" / directory.name
        evidence = root / "manifests/evaluation_pilot" / directory.name
        assets.mkdir(parents=True, exist_ok=False)
        evidence.mkdir(parents=True, exist_ok=False)
        for path in (directory / "figures").iterdir():
            shutil.copyfile(path, assets / path.name)
        for name in ("run.json", "summary.json", "rows.jsonl", "rows.csv", "outputs.json", "facts.json", "audit.json"):
            shutil.copyfile(directory / name, evidence / name)
        if run["frozen_config"]:
            write_json_new(evidence / "frozen_config.json", run["frozen_config"])
        with (root / "docs/evaluation_results.md").open("x", encoding="utf-8") as stream:
            stream.write(report_markdown(run, summary, facts, audit, f"assets/evaluation/{directory.name}"))
        write_json_new(evidence / "bundle.json", {
            "run_id": directory.name,
            "files_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in evidence.iterdir()},
            "audio_and_weights_included": False,
        })
    print(json.dumps({"run_id": directory.name, **audit}, indent=2))


if __name__ == "__main__":
    main()
