# M6 pilot training metadata — 2026-12-11

- [run.json](run.json): actual config/provenance/losses/selected checkpoint và reload verification.
- [history.jsonl](history.jsonl): epoch 0 baseline và 5 completed epochs, selected epoch 2.

Snapshot byte-identical từ `artifacts/m6/2026-12-11-pilot/`. Không chứa weights/audio hoặc test scores. Những paths như `checkpoint-epoch-002` được tính từ training artifact root đã tạo, không phải thư mục metadata này.

Đọc [hướng dẫn M6](../../docs/m6_neural_masking.md) để tái tạo hoặc dùng selected checkpoint local. Pilot chạy CPU fresh initialization trên train/validation M5; source identity/license limitations giữ nguyên. Mask MSE giảm không phải speech-quality benchmark.
