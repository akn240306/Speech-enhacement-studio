"""Chỉ vẽ/nghe outputs của measured run 0; không sửa waveform tính metric."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # CLI ghi hình, không cần desktop/Qt.
import matplotlib.pyplot as plt
import numpy as np

from speech_enhancement.audio import save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.transforms.stft import stft
from speech_enhancement.visualization import plot_spectrogram
from .reporting import write_json_new


def export_previews(output: Path, cases, captured, selected_ids, method_ids):
    directory = output / "previews"
    directory.mkdir()  # Run directory mới; không overwrite preview cũ.
    by_id = {case.case_id: case for case in cases}
    index = []
    for number, case_id in enumerate(selected_ids):
        case = by_id[case_id]
        signals = {"clean": case.clean, "noisy": case.noisy}
        missing = []
        for method in method_ids:
            if method == "noisy":
                continue
            if (case_id, method) in captured:
                signals[method] = captured[(case_id, method)]
            else:
                missing.append(method)  # Không suy diễn output khi call đã lỗi.
        peak = max(float(np.max(np.abs(a.samples.astype(np.float64)))) for a in signals.values())
        listening_gain = min(1., .9 / peak) if peak else 1.
        limit = max(peak, .01)
        raw_hashes, file_stems = {}, {}
        from hashlib import sha256
        for signal_number, (label, audio) in enumerate(signals.items()):
            # Tên method là metadata, không cho nó trở thành path traversal.
            stem = f"case-{number:03d}-signal-{signal_number:02d}"
            file_stems[label] = stem
            raw_path = directory / f"{stem}-raw.wav"
            save_wav(raw_path, audio)
            raw_hashes[label] = sha256(raw_path.read_bytes()).hexdigest()
            listening = AudioBuffer((audio.samples * listening_gain).astype(np.float32), audio.sample_rate)
            save_wav(directory / f"{stem}-listening.wav", listening)
            time = np.arange(audio.n_samples) / audio.sample_rate
            figure, axis = plt.subplots(figsize=(10, 3), constrained_layout=True)
            axis.plot(time, audio.samples, linewidth=.5)
            axis.set(xlabel="Time (s)", ylabel="Amplitude", title=f"{case_id}: {label}",
                     ylim=(-limit, limit), xlim=(0, audio.duration_seconds))
            figure.savefig(directory / f"{stem}-waveform.png")
            plt.close(figure)
            figure = plot_spectrogram(stft(audio), reference=1., floor_db=-100., ceiling_db=0.)
            figure.savefig(directory / f"{stem}-spectrogram.png")
            plt.close(figure)
        index.append({"case_id": case_id, "file_prefix": f"case-{number:03d}",
                      "measured_run_index": 0, "listening_common_gain": listening_gain,
                      "waveform_ylim": [-limit, limit], "spectrogram_db_range": [-100., 0.],
                      "raw_wav_sha256": raw_hashes, "missing_methods": missing})
        index[-1]["file_stems"] = file_stems
    write_json_new(directory / "index.json", index)
