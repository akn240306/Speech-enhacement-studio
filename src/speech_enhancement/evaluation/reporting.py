"""Giữ raw rows; macro theo case, không coi repeats là recordings độc lập."""

from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import json
from pathlib import Path
from statistics import mean, median, pstdev

METRICS = ("input_snr_db", "output_snr_db", "snr_improvement_db")


def write_json_new(path: Path, value) -> None:
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def summarize(rows, method_ids, measured_runs):
    if type(measured_runs) is not int or measured_runs < 1:
        raise ValueError("measured_runs must be a positive integer.")
    if not method_ids or len(method_ids) != len(set(method_ids)):
        raise ValueError("method_ids must be nonempty and unique.")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row.case_id, row.method_id, row.run_index)
        if key in seen or row.method_id not in method_ids or row.run_index not in range(measured_runs):
            raise ValueError("Duplicate/unknown method or invalid run index in report rows.")
        seen.add(key)
        groups[(row.case_id, row.method_id)].append(row)
    case_ids = sorted({row.case_id for row in rows})
    complete = []
    for case_id in case_ids:
        if all(
            len(groups[(case_id, method)]) == measured_runs
            and {r.run_index for r in groups[(case_id, method)]} == set(range(measured_runs))
            and all(r.status == "ok" and all(getattr(r, metric).status == "finite"
                    for metric in METRICS) for r in groups[(case_id, method)])
            for method in method_ids
        ):
            complete.append(case_id)

    def table(selected_ids):
        answer = {}
        for method in method_ids:
            selected = [r for r in rows if r.method_id == method and r.case_id in selected_ids]
            item = {"n_expected_cases": len(selected_ids),
                    "n_cases": len({r.case_id for r in selected}),
                    "n_rows": len(selected),
                    "n_expected_rows": len(selected_ids) * measured_runs,
                    "n_missing_rows": len(selected_ids) * measured_runs - len(selected),
                    "timing_kind": selected[0].method_config.get("timing_kind", "enhance") if selected else None,
                    "execution_counts": dict(Counter(r.status for r in selected))}
            for metric in METRICS:
                per_case = []
                for case_id in selected_ids:
                    finite = [getattr(r, metric).value for r in groups[(case_id, method)]
                              if r.status == "ok" and getattr(r, metric).status == "finite"]
                    if finite:
                        per_case.append(mean(finite))
                item[metric] = {"macro_mean_db": mean(per_case) if per_case else None,
                                "case_population_std_db": pstdev(per_case) if per_case else None,
                                "minimum_case_db": min(per_case) if per_case else None,
                                "maximum_case_db": max(per_case) if per_case else None,
                                "n_finite_cases": len(per_case),
                                "row_status_counts": dict(Counter(getattr(r, metric).status
                                                                  for r in selected))}
            per_case_time, per_case_rtf = [], []
            for case_id in selected_ids:
                valid = [r for r in groups[(case_id, method)]
                         if r.status == "ok" and r.elapsed_seconds is not None]
                if valid:
                    per_case_time.append(median(r.elapsed_seconds for r in valid))
                    per_case_rtf.append(median(r.elapsed_seconds / (r.n_samples / r.sample_rate)
                                               for r in valid))
            item["elapsed_seconds"] = {"mean_of_case_medians": mean(per_case_time) if per_case_time else None,
                                       "minimum_case_median": min(per_case_time) if per_case_time else None,
                                       "maximum_case_median": max(per_case_time) if per_case_time else None,
                                       "n_cases": len(per_case_time)}
            item["rtf"] = {"mean_of_case_medians": mean(per_case_rtf) if per_case_rtf else None}
            answer[method] = item
        return answer

    # Group theo metadata, không dùng measured input SNR float làm khóa nhóm.
    buckets = defaultdict(set)
    for row in rows:
        label = json.dumps({"noise_type": row.case_metadata.get("noise_type"),
                            "requested_snr_db": row.case_metadata.get("requested_snr_db")},
                           sort_keys=True, allow_nan=False)
        buckets[label].add(row.case_id)
    def grouped(keys):
        buckets = defaultdict(set)
        for row in rows:
            label = json.dumps({key: row.case_metadata.get(key) for key in keys},
                               sort_keys=True, allow_nan=False)
            buckets[label].add(row.case_id)
        return {key: {"all_cases": table(sorted(ids)),
                      "common_complete_cases": table(sorted(ids.intersection(complete)))}
                for key, ids in sorted(buckets.items())}

    return {"n_cases": len(case_ids), "n_rows": len(rows),
            "all_cases": table(case_ids), "common_complete_case_ids": complete,
            "n_excluded_from_common": len(case_ids) - len(complete),
            "common_complete_cases": table(complete),
            "by_noise_and_requested_snr": {
                key: {"all_cases": table(sorted(ids)),
                      "common_complete_cases": table(sorted(ids.intersection(complete)))}
                for key, ids in sorted(buckets.items())},
            "by_requested_snr": grouped(("requested_snr_db",)),
            "by_noise_type": grouped(("noise_type",)),
            "aggregation": "mean finite calls within case; macro mean over cases; times median within case then macro mean",
            "uncertainty": "Population SD describes these cases only; no independence/CI claim for crops sharing sources.",
            "note": "Noisy copy time is not denoising latency; do not rank unpaired means."}


def write_reports(output_dir: Path, rows, method_ids, measured_runs):
    # Validate/serialize trước khi mở output để lỗi input không để lại nửa report.
    summary = summarize(rows, method_ids, measured_runs)
    payloads = [asdict(row) for row in rows]
    encoded_rows = [json.dumps(payload, ensure_ascii=False, allow_nan=False) for payload in payloads]
    destinations = [output_dir / name for name in ("rows.jsonl", "rows.csv", "summary.json")]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Report destinations must be new files.")
    with (output_dir / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for encoded in encoded_rows:
            stream.write(encoded + "\n")
    with (output_dir / "rows.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["case_id", "method_id", "run_index", "sample_rate", "n_samples",
                  "status", "error", "elapsed_seconds", "output_waveform_sha256", "method_config", "case_metadata"]
        fields += [f"{name}_{suffix}" for name in METRICS for suffix in ("value", "status")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for payload in payloads:
            flat = {key: payload[key] for key in fields if key in payload}
            for key in ("method_config", "case_metadata"):
                flat[key] = json.dumps(payload[key], ensure_ascii=False, allow_nan=False)
            for metric in METRICS:
                for suffix in ("value", "status"):
                    flat[f"{metric}_{suffix}"] = payload[metric][suffix]
            writer.writerow(flat)
    write_json_new(output_dir / "summary.json", summary)
    return summary
