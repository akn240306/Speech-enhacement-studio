"""Figures dùng case means/medians; không coi repeats là samples độc lập."""

from collections import defaultdict
import json
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reporting import write_json_new


def export_charts(output_dir, rows, method_ids, summary):
    directory = output_dir / "figures"
    directory.mkdir()
    complete = set(summary["common_complete_case_ids"])
    valid = [row for row in rows if row.status == "ok" and row.case_id in complete]
    groups = defaultdict(list)
    for row in valid:
        groups[(row.case_id, row.method_id)].append(row)
    # Tách baseline bằng config capability, không gắn logic đánh giá vào tên method.
    timed_methods = [method for method in method_ids
                     if summary["all_cases"][method]["timing_kind"] != "copy_only"]
    neural_labels = {"neural_spectral_masking": "Neural (IRM)", "neural_complex_masking": "Neural (Complex)"}
    labels = {method: neural_labels.get(method, method.replace("_", " ").title()) for method in method_ids}
    data = {"case_unit": "mean metrics / median elapsed across repeats within a case",
            "common_complete_case_ids": sorted(complete), "improvement": {}, "elapsed_seconds": {}}
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for position, method in enumerate(timed_methods):
        values = [mean(row.snr_improvement_db.value for row in groups[(case_id, method)])
                  for case_id in sorted(complete)]
        data["improvement"][method] = values
        if values:
            # Jitter xác định chỉ để tách điểm, không thay giá trị y.
            offsets = np.linspace(-.16, .16, len(values))
            axis.scatter(position + offsets, values, alpha=.65, s=24)
            axis.scatter([position], [mean(values)], marker="D", s=70, color="black", zorder=4)
    axis.axhline(0, color="black", linewidth=.8, linestyle="--")
    axis.set_xticks(range(len(timed_methods)), [labels[m] for m in timed_methods])
    axis.set(ylabel="SNR Improvement (dB)", title="Per-case improvement; black diamond = macro mean")
    axis.grid(axis="y", alpha=.2)
    figure.savefig(directory / "improvement_cases.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    times, used = [], []
    for method in timed_methods:
        values = [median(row.elapsed_seconds for row in groups[(case_id, method)])
                  for case_id in sorted(complete)]
        data["elapsed_seconds"][method] = values
        if values:
            used.append(method)
            times.append(values)
    if times:
        axis.boxplot(times)
        axis.set_xticks(range(1, len(used) + 1), [labels[m] for m in used])
    axis.set(ylabel="Seconds / recording", title="CPU enhance-only: one median per case; Noisy copy excluded")
    axis.grid(axis="y", alpha=.2)
    figure.savefig(directory / "latency_cases.png", dpi=150)
    plt.close(figure)

    for key, filename, title in (
        ("by_requested_snr", "output_snr_by_input.png", "Output SNR by requested input SNR"),
        ("by_noise_type", "output_snr_by_noise.png", "Output SNR by noise label"),
    ):
        buckets = summary[key]
        items = sorted(buckets.items(), key=lambda item: next(iter(json.loads(item[0]).values())))
        figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
        width = .8 / max(len(method_ids), 1)
        x = np.arange(len(items))
        for position, method in enumerate(method_ids):
            values = [item["common_complete_cases"][method]["output_snr_db"]["macro_mean_db"]
                      for _, item in items]
            axis.bar(x - .4 + (position + .5) * width,
                     [np.nan if v is None else v for v in values], width, label=labels[method])
        tick_labels = []
        for label, item in items:
            values = json.loads(label)
            n = next(iter(item["common_complete_cases"].values()))["n_cases"]
            tick_labels.append(f"{next(iter(values.values()))}\n(n={n} common cases)")
        axis.set_xticks(x, tick_labels)
        axis.set(ylabel="Macro output SNR (dB)", title=title)
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=.2)
        figure.savefig(directory / filename, dpi=150)
        plt.close(figure)
    write_json_new(directory / "data.json", data)
