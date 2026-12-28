"""Presentation Demo Dataset builder (strictly score-independent selection).

Copies 2 clean clips × 9 categories × 6 SNRs = 108 clean/noisy WAV pairs (216 WAVs)
from the frozen Test Dataset into a GUI-friendly folder structure.
Never modifies, normalizes, resamples, or re-mixes source WAV files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import soundfile as sf

from ..audio import load_wav
from ..data.archive import file_sha256
from ..data.pipeline import read_jsonl, write_json, write_jsonl
from ..data.splits import stable_key
from ..evaluation.metrics import snr_db


def _snr_folder_name(snr_db_val: float) -> str:
    v = int(round(snr_db_val))
    if v < 0:
        return f"SNR_-{abs(v):02d}dB"
    return f"SNR_{v:02d}dB"


def build_presentation_demo(
    dataset_root: Path,
    frozen_config_path: Path,
    output_dir: Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing demo directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    cfg = json.loads(frozen_config_path.read_text(encoding="utf-8"))
    test_manifest = dataset_root / "manifests" / "test_manifest.jsonl"
    entries = read_jsonl(test_manifest)

    # Group by clean_clip_id and select 2 distinct clean clips strictly by seed (NO scores!)
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_clip.setdefault(str(e["clean_clip_id"]), []).append(e)

    candidate_clips = sorted(
        by_clip.keys(),
        key=lambda cid: stable_key(seed, "presentation-demo-clean", cid),
    )

    selected_clips: list[str] = []
    seen_sources: set[str] = set()
    for cid in candidate_clips:
        sample_entry = by_clip[cid][0]
        src_id = str(sample_entry["clean_source_segments"][0]["source_id"])
        if src_id in seen_sources:
            continue
        clean_path = dataset_root / sample_entry["clean_path"]
        audio = load_wav(clean_path, target_sample_rate=None)
        if not np.isfinite(audio.samples).all() or audio.n_samples != 64000 or audio.sample_rate != 16000:
            continue
        rms = float(np.sqrt(np.mean(np.square(audio.samples.astype(np.float64)))))
        if rms < 1e-3:
            continue
        selected_clips.append(cid)
        seen_sources.add(src_id)
        if len(selected_clips) == 2:
            break

    if len(selected_clips) != 2:
        raise RuntimeError(f"Could not select 2 eligible demo clean clips; got {selected_clips}")

    manifest_rows: list[dict[str, Any]] = []
    total_bytes = 0
    for s_idx, cid in enumerate(selected_clips, start=1):
        sample_tag = f"sample_{s_idx:02d}"
        clip_entries = sorted(
            by_clip[cid],
            key=lambda e: (str(e["noise_category"]), float(e["requested_snr_db"])),
        )
        assert len(clip_entries) == 54, f"Expected 54 cases for {cid}, got {len(clip_entries)}"
        for e in clip_entries:
            cat = str(e["noise_category"])
            snr_val = float(e["requested_snr_db"])
            sub_dir = output_dir / cat / _snr_folder_name(snr_val)
            sub_dir.mkdir(parents=True, exist_ok=True)

            orig_clean = dataset_root / e["clean_path"]
            orig_noisy = dataset_root / e["noisy_path"]
            dst_clean = sub_dir / f"{sample_tag}_clean.wav"
            dst_noisy = sub_dir / f"{sample_tag}_noisy.wav"

            shutil.copyfile(orig_clean, dst_clean)
            shutil.copyfile(orig_noisy, dst_noisy)

            h_orig_c, h_dst_c = file_sha256(orig_clean), file_sha256(dst_clean)
            h_orig_n, h_dst_n = file_sha256(orig_noisy), file_sha256(dst_noisy)
            assert h_orig_c == h_dst_c, f"Clean hash mismatch for {e['case_id']}"
            assert h_orig_n == h_dst_n, f"Noisy hash mismatch for {e['case_id']}"

            info_c = sf.info(str(dst_clean))
            info_n = sf.info(str(dst_noisy))
            assert info_c.frames == 64000 and info_c.samplerate == 16000 and info_c.channels == 1
            assert info_n.frames == 64000 and info_n.samplerate == 16000 and info_n.channels == 1
            total_bytes += dst_clean.stat().st_size + dst_noisy.stat().st_size

            clean_a = load_wav(dst_clean, target_sample_rate=None)
            noisy_a = load_wav(dst_noisy, target_sample_rate=None)
            m_in = snr_db(clean_a, noisy_a)
            assert m_in.status == "finite" and abs(m_in.value - snr_val) < 1e-3

            manifest_rows.append({
                "demo_sample_id": f"{cat}_{_snr_folder_name(snr_val)}_{sample_tag}",
                "sample_tag": sample_tag,
                "original_test_case_id": e["case_id"],
                "clean_clip_id": cid,
                "clean_source_id": e["clean_source_segments"][0]["source_id"],
                "noise_category": cat,
                "requested_snr_db": snr_val,
                "measured_input_snr_db": float(m_in.value),
                "noise_source_id": e["noise_source_id"],
                "original_clean_path": str(orig_clean),
                "original_noisy_path": str(orig_noisy),
                "demo_clean_path": str(dst_clean.relative_to(output_dir)),
                "demo_noisy_path": str(dst_noisy.relative_to(output_dir)),
                "common_gain": e["common_gain"],
                "clean_hash": h_dst_c,
                "noisy_hash": h_dst_n,
            })

    assert len(manifest_rows) == 108
    write_jsonl(output_dir / "demo_manifest.jsonl", manifest_rows)
    with (output_dir / "demo_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    _write_demo_readme(output_dir / "README.md", cfg, selected_clips, total_bytes)

    return {
        "output_dir": str(output_dir.resolve()),
        "selected_clean_clip_ids": selected_clips,
        "n_categories": 9,
        "n_snr_levels": 6,
        "n_pairs": len(manifest_rows),
        "n_wav_files": len(manifest_rows) * 2,
        "total_wav_bytes": total_bytes,
        "total_wav_mb": round(total_bytes / (1024**2), 2),
        "verified": True,
    }


def _write_demo_readme(path: Path, cfg: dict[str, Any], selected_clips: list[str], total_bytes: int) -> None:
    ss = cfg["methods"]["spectral_subtraction"]
    w = cfg["methods"]["wiener"]
    mag = cfg["methods"]["neural_spectral_masking"]
    cplx = cfg["methods"]["neural_complex_masking"]
    text = f"""# Presentation Demo Dataset — Speech Enhancement Studio

Thư mục này chứa **108 cặp clean/noisy WAV (216 file)** được sao chép nguyên bản từ Test Dataset (`data/ms_snsd_expanded_v1/test/`) để trình diễn trực tiếp 4 thuật toán trên GUI.

- **2 clean clip IDs** (chọn theo seed cố định `0`, **không** dựa vào điểm benchmark): `{selected_clips[0]}` (`sample_01`) và `{selected_clips[1]}` (`sample_02`).
- **Định dạng:** 16.000 Hz, mono, FLOAT 32-bit, 4 giây (`64.000` mẫu/file).
- **Dung lượng WAV thực tế:** `{total_bytes / (1024**2):.2f} MB`.
- **Lưu ý quan trọng:** luôn chọn `sample_XX_clean.wav` **cùng thư mục** với `sample_XX_noisy.wav`, vì `common_gain` có thể khác nhau giữa các điều kiện noise/SNR.

## 1. Cấu trúc thư mục
- **9 noise categories:** `AirConditioner`, `AirportAnnouncements`, `Babble`, `CopyMachine`, `Munching`, `NeighborSpeaking`, `ShuttingDoor`, `Typing`, `VacuumCleaner`.
- **6 mức SNR:** `SNR_-05dB`, `SNR_00dB`, `SNR_05dB`, `SNR_10dB`, `SNR_15dB`, `SNR_20dB`.
- Mỗi thư mục SNR chứa 2 cặp file:
  - `sample_01_noisy.wav` / `sample_01_clean.wav`
  - `sample_02_noisy.wav` / `sample_02_clean.wav`

## 2. Hướng dẫn sử dụng GUI khi thuyết trình
1. Mở GUI của Speech Enhancement Studio (`python -m speech_enhancement.gui`).
2. **Nạp Noisy WAV:** chọn file `*_noisy.wav` trong category/SNR muốn trình diễn.
3. **Nạp Clean reference:** chọn đúng file `*_clean.wav` tương ứng trong **cùng thư mục** để tính SNR đầu vào/đầu ra (clean chỉ dùng cho đo đạc, không đi vào thuật toán).
4. **Nhập thông số đã đóng băng (từ validation tuning):**
   - **Spectral Subtraction** (Automatic noise estimation):
     - `alpha = {ss['alpha']}`
     - `beta = {ss['beta']}`
     - `low_energy_fraction = {ss['low_energy_fraction']}`
     - `min_valid_frames = {ss['min_valid_frames']}`
     - `temporal_smoothing = {ss['temporal_smoothing']}`
   - **Wiener Filtering** (Automatic noise estimation):
     - `gain_floor = {w['gain_floor']}`
     - `low_energy_fraction = {w['low_energy_fraction']}`
     - `min_valid_frames = {w['min_valid_frames']}`
     - `temporal_smoothing = {w['temporal_smoothing']}`
   - **Neural Spectral Masking (Magnitude):**
     - Checkpoint: `{mag['checkpoint_path']}`
   - **Complex Neural Spectral Masking:**
     - Checkpoint: `{cplx['checkpoint_path']}`
5. Chạy từng phương pháp, nghe trực tiếp audio đầu ra, và so sánh **waveform, spectrogram, SNR đầu ra và ΔSNR**.

## 3. Bảng gợi ý trình diễn nhanh
*(Chọn theo điều kiện nhiễu cần minh họa, không dựa trên điểm benchmark.)*

| Mục đích trình diễn | Category | SNR | Sample | File cần mở |
| :--- | :--- | ---: | :--- | :--- |
| Nhiễu tương đối liên tục | `AirConditioner` | 0 dB | `sample_01` | `AirConditioner/SNR_00dB/sample_01_noisy.wav` |
| Nhiễu thay đổi nhanh | `Typing` | 5 dB | `sample_01` | `Typing/SNR_05dB/sample_01_noisy.wav` |
| Nhiễu giống tiếng nói | `Babble` | 0 dB | `sample_01` | `Babble/SNR_00dB/sample_01_noisy.wav` |
| Nhiễu dạng transient | `ShuttingDoor` | 5 dB | `sample_01` | `ShuttingDoor/SNR_05dB/sample_01_noisy.wav` |
| Nhiễu mạnh | `AirConditioner` | -5 dB | `sample_01` | `AirConditioner/SNR_-05dB/sample_01_noisy.wav` |
| Nhiễu nhẹ | `AirConditioner` | 20 dB | `sample_01` | `AirConditioner/SNR_20dB/sample_01_noisy.wav` |
"""
    path.write_text(text, encoding="utf-8")
