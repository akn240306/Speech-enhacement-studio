# M5 pilot metadata snapshot — 2026-12-11

Snapshot từ `data/m5/2026-12-11-pilot/` sau khi data verification thành công. Không chứa audio hoặc ZIP. Paths trong JSONL được tính từ dataset root đã tái tạo, **không phải** từ thư mục snapshot này.

- [run.json](run.json): dataset ID, archive/code hashes, config/runtime versions và data verification.
- [sources.jsonl](sources.jsonl): selected source groups/splits/paths/hashes/provenance.
- [mixtures.jsonl](mixtures.jsonl): 300 clean/noise/noisy cases và thông tin để dựng lại.
- [split_audit.json](split_audit.json): disjointness checks và identity limitations.

Đọc [hướng dẫn M5](../../docs/m5_dataset.md) để tái tạo từ ZIP local và config. Giữ nguyên source identities/splits khi làm M6 hoặc Evaluation; không tái chia theo frames. Không dùng component `noise_path` làm observed manual profile trong inference.

Đây là custom pilot từ upstream training, không phải official MS-SNSD benchmark. Speaker identity, original noise recording identity và per-file original-source/license mapping chưa được xác minh. Manifest metadata không cấp phép phân phối lại audio. Test waveforms chưa được dùng để chọn model; chưa có model được training trong M5.
