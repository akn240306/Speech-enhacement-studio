# M7 — Neural GUI integration; benchmark còn chờ Evaluation

Ngày triển khai: **2026-12-11**, theo approval registry/checkpoint controls/GUI tests/native smoke. Đây là phần GUI của M7. Full benchmark trong roadmap gốc vẫn pending, theo quyết định bàn giao Evaluation cho thành viên 2 sau nhánh engine/GUI/ML.

## 1. Goal — dùng model M6 trong desktop app

GUI cung cấp ba methods: Spectral Subtraction, Wiener và Neural Spectral Masking. Người dùng chọn thư mục checkpoint, xử lý noisy WAV, xem waveform/spectrogram, phát và export. Không thêm training vào GUI, không train lại model hoặc cài dependencies trong M7.

Checkpoint dùng kiểm chứng trên máy này là **epoch 2 của M6**, tại `artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002`. Model/dataset/core/DSP/STFT implementations giữ nguyên; không thay contract v0.1.

## 2. Intuition — thêm method mà không viết GUI riêng

**Registry** là bảng tra method ID sang hàm tạo và thông tin tham số. **Factory** là hàm tạo denoiser khi người dùng bấm chạy. GUI đọc thông tin đó để dựng controls; cả ba methods đi qua cùng `enhance_audio` và `Denoiser.enhance`.

```text
Chọn method + parameters trong GUI
  -> worker: MethodSpec.build(parameters)
  -> worker: enhance_audio(denoiser, noisy, noise_reference=...)
  -> worker: chuẩn bị preview từ output waveform
  -> GUI thread: cập nhật plots và controls
  -> playback / export waveform
```

Checkpoint không chỉ có weights. `metadata.json` còn chứa architecture, STFT/features, training normalization và provenance. Vì vậy chọn **thư mục chứa cả weights.pt và metadata.json**, không chọn riêng một file `.pt`.

Neural chỉ nhận noisy waveform và dùng fixed learned weights/stats. Không truyền clean reference, noise component M5 hoặc observed profile vào neural inference.

## 3. Design decisions — metadata và state

| Metadata | Ý nghĩa |
|---|---|
| `ParameterSpec.path_kind` | `file` mặc định để tương thích controls cũ; `directory` dùng folder picker |
| `MethodSpec.description` | Hướng dẫn ngắn cho method, không phải Qt widget |
| `MethodSpec.optional_import` | Tên top-level module tùy chọn; neural dùng `torch` |
| `MethodSpec.dependency_help` | Hướng dẫn khi optional dependency chưa có |
| `supports_noise_reference` | Neural False; hai DSP methods True |

`unavailable_reason()` dùng module-spec lookup, không import Torch hoặc load weights. Đây chỉ là kiểm tra có module; nếu native import/runtime hỏng, factory/worker vẫn phải báo lỗi khi chạy. Catalog và GUI khởi động không cần Torch; nếu thiếu Torch, neural vẫn có tên trong danh sách, thông báo lý do và vô hiệu hóa nút chạy của method đó. DSP tiếp tục dùng được.

Neural factory kiểm tra chọn đúng folder/có đủ hai files, rồi dùng checkpoint loader M6 để kiểm tra schema/conventions/weights hash/shapes. Studio preprocess input 16 kHz nên registry factory từ chối checkpoint có sample rate khác. Không cho GUI nhập lại FFT/context/layer sizes của model đã train. Inference frame batch giữ 512 như M6 adapter mặc định.

Chỉ sửa metadata/capability handling chung, không thêm `if method_id == neural` vào GUI hoặc processing service. Representation của denoiser vẫn nằm bên trong engine; preview STFT chỉ để quan sát output waveform, không ép mọi method dùng STFT bên trong.

State policy:

- Chọn neural: noise controls bị vô hiệu hóa, có chú thích không dùng noise estimation/profile. Capability guard ở call site giữ `noise_reference=None`, kể cả combobox bị đổi bằng code.
- Đổi checkpoint/method/parameter: xóa hiệu lực output cũ, dừng playback, disable enhanced playback/export cho đến khi xử lý lại.
- Parameters được nhớ **trong phiên app**, theo method ID. Chuyển qua DSP rồi quay lại neural giữ folder đã chọn; restart app không khôi phục settings. Không ghi preferences vào disk.
- Load recording mới vẫn xóa noise profile như M4. Checkpoint path có thể dùng tiếp vì đó là model cố định, không phải noise estimate của recording trước.
- Import Torch/load checkpoint/inference ở worker. Widgets/plots ở GUI thread; close đang bận chờ worker kết thúc/join, không terminate thread.
- Lỗi checkpoint không làm mất input hợp lệ. Controls được khôi phục để sửa đường dẫn/chọn method khác. Factory không cache model giữa các lần chạy; lần chạy mới đọc lại checkpoint được chọn.

## 4. Implementation — source và cách dùng

| File | Thay đổi |
|---|---|
| [registry.py](../src/speech_enhancement/registry.py) | Neural lazy factory, directory metadata, optional availability |
| [gui/parameters.py](../src/speech_enhancement/gui/parameters.py) | File/folder browser theo metadata, session parameter cache |
| [gui/window.py](../src/speech_enhancement/gui/window.py) | Method notice, unavailable state, profile capability guard |
| [M7 smoke CLI](../examples/m7_gui_smoke.py) | Cửa sổ/process mới, ba methods, screenshots/exports và optional playback backend |
| [Registry tests](../tests/test_m7_registry.py) / [GUI tests](../tests/test_m7_gui.py) | Factories, failure/recovery, isolation và workflow |

Một số catalog assertions cũ đổi từ 2 sang 3 methods; checks lazy import/missing Torch vẫn giữ. Không sửa neural model/features/training/checkpoint loader, core/audio/STFT, DSP methods hoặc dependencies. Các scripts M4/M6 tiếp tục là historical examples, không thay bằng benchmark runner giả.

Trong Conda environment đã setup:

```bash
speech-enhancement-studio
```

Hoặc `python -m speech_enhancement.gui`. Trình tự sử dụng:

1. **Mở WAV**; app preprocess về 16 kHz mono như trước.
2. Chọn **Neural Spectral Masking**.
3. Ở **Thư mục checkpoint**, bấm `…` và chọn folder `checkpoint-epoch-002` của M6; hoặc nhập đường dẫn folder đầy đủ.
4. Bấm **Khử nhiễu**, xem hai tabs waveform/spectrogram, phát original/enhanced và xuất file mới.

Path mặc định để trống: không hardcode đường dẫn cá nhân hoặc giả định app luôn mở từ repository root. Có thể chọn checkpoint hợp lệ khác. Neural không có controls training hoặc manual noise profile. Chuyển qua DSP dùng lại cùng WAV, không tự thay đổi audio nguồn.

GUI export vẫn là WAV FLOAT/no-overwrite như M4, chưa tự ghi config sidecar. Checkpoint hashes/config có trong `EnhancementResult.diagnostics`; smoke CLI ghi riêng `metadata.json` với parameters/diagnostics/output hashes. Đây không phải Evaluation report.

Smoke offscreen, không audio hardware, mỗi run tạo thư mục mới:

```bash
python -B examples/m7_gui_smoke.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002
```

Có thể thêm `--input` để dùng noisy WAV riêng và `--output-dir` chưa tồn tại. Native kiểm tra desktop/playback cần quyền truy cập GUI/audio backend:

```bash
python -B examples/m7_gui_smoke.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002 --input data/m5/2026-12-11-pilot/pairs/validation/validation-000000_noisy.wav --native --playback --output-dir artifacts/m7/2026-12-11-native
```

`--playback` chỉ nhận cùng `--native`, tránh truy cập audio server trong headless smoke. PlayingState/position chỉ chứng minh backend chạy, không phải subjective listening. Script không tính SNR improvement hoặc denoising processing time; timer chỉ dùng deadline/event-loop checks.

## 5. Verification — actual evidence

Targeted registry/GUI/affected legacy checks: **58 passed in 51.04s**, warnings thành errors. Sau thêm smoke CLI test: **1 passed in 5.98s**. Fixture checkpoints trong tests là model nhỏ chưa train, được ghi rõ không phải quality experiment.

Tests gồm:

- Catalog có ba methods nhưng không import SciPy/Qt/Torch khi chỉ đọc catalog; module lookup không import Torch.
- Missing optional module, directory/file metadata validation, empty/missing/incomplete/wrong-schema/hash/rate checkpoints.
- Real neural factory đi qua generic service; không nhận chỉnh sửa FFT ngoài checkpoint.
- GUI profile capability, API-output equivalence, output invalidation, parameter cache, file/folder routing/cancel, playback route/no-overwrite.
- Lỗi checkpoint rồi load lại model hợp lệ, missing Torch rồi chạy DSP.
- Factory bị gate trong worker: event loop tiếp tục tick và close chờ worker.
- Process mới dùng GUI cho cả ba methods, save six PNG/three WAV; startup và empty-checkpoint error chưa import Torch, không audio hardware.

**Một full regression cuối mốc: 383 passed in 79.21s**, gồm 360 cases trước M7 và 23 cases M7 mới. Command thực tế:

```bash
env QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m7-tests PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

Native command phía trên đã chạy thành công trên **Wayland**, process exit 0/stage done/error null. Input là validation noisy WAV 4 giây; không truyền clean/noise components. Cả ba exports đều mono/16 kHz/**64.000 samples/FLOAT**, finite và readback bitwise equal với GUI result trong runtime này. Đã xem trực tiếp neural waveform/spectrogram screenshots; checkpoint controls đọc được, noise controls disabled và các nút process/export/playback hiển thị.

Artifacts cuối tại `artifacts/m7/2026-12-11-native/`: six PNG screenshots, three enhanced WAVs và `metadata.json`. Report ghi Torch **chưa import lúc mở cửa sổ** và **chưa import sau empty-checkpoint error**; xử lý model thành công khi chọn checkpoint hợp lệ. Event-loop timer có 30 ticks trong lúc jobs busy, không diễn giải số này thành latency benchmark.

Playback neural WAV qua Qt/FFmpeg 9.0.1 đã vào **PlayingState**, position tăng đến **128 ms**, volume 0.1 trong smoke. `subjective_listening=false`. Wayland có hai text-input focus diagnostics không fatal, giống môi trường M4; không thay native libraries hoặc che warnings.

Baseline audit sau native: 54 source/config/manifest/checkpoint/environment-lock files, chỉ ba source files dự kiến thay đổi (registry, GUI parameters/window); 51 files còn lại giữ hash. Toàn bộ 40 Python distribution versions không đổi; không cài packages hoặc training lại. Input và cả hai checkpoint files cũng khớp hashes trước/sau native run. Sau full regression không sửa source/tests, chỉ cập nhật docs.

Final static/readback checks: AST parse 64 Python files; 13 Markdown files/146 local links và anchors; compile 8 Python documentation snippets; JSON configs/TOML hợp lệ. M6 trained implementation hashes vẫn khớp snapshot. Ba native WAV hashes/formats và six PNG files đã kiểm tra lại; Git ignore generated WAV/ZIP, chưa commit/push.

## 6. Key takeaways và giới hạn

M7 nối engine đã có vào GUI qua metadata, không thêm một neural processing pipeline khác trong widgets. Checkpoint là một phần cấu hình có provenance; output chỉ hợp lệ cho method/parameters/checkpoint đã dùng tạo nó.

GUI integration không thay thế benchmark. Hiện chưa có reference metrics/runner/shared timing helper, raw benchmark rows/aggregation, speech-quality hoặc listening comparison. M6 validation loss và M7 playback/plots không giải quyết các acceptance criteria đó. Pilot limitations M5/M6 và per-file provenance chưa xác minh vẫn giữ nguyên.

Spectrogram tối hơn hoặc waveform nhỏ hơn cho thấy amplitude/energy thay đổi; cả noise lẫn speech đều có thể bị giảm. Chưa có clean-reference metrics hoặc listening protocol để kết luận chất lượng tốt hơn.

## 7. Knowledge check

1. Vì sao GUI cần folder có cả metadata và weights, thay vì chỉ lấy file `.pt`?
2. Nếu đổi checkpoint rồi chưa chạy lại, vì sao nút export/enhanced playback phải bị vô hiệu hóa?
3. Vì sao lazy factory và optional metadata giúp hai DSP methods chạy khi không có PyTorch?

## 8. Next step

Review phần GUI M7 trước M8 docs/handoff. Full benchmark M7 và các Evaluation gates M3/M4 vẫn chờ thành viên 2 theo lịch đã chốt; không xem M7 GUI smoke là nghiệm thu benchmark. Không tự triển khai M8 hoặc Evaluation khi chưa được duyệt.
