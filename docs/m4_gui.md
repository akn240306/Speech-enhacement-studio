# M4 — Desktop GUI MVP

Ngày thực hiện: 2026-12-10. Chủ dự án duyệt registry, processing service, GUI, dependencies và verification trước triển khai. GUI chức năng đã có; Evaluation/timing/benchmark sẽ ghép sau khi thành viên 2 bàn giao. **Không gọi toàn bộ P0 theo specification gốc đã nghiệm thu**, vì phần Evaluation vẫn chưa có. M5 chưa bắt đầu.

## 1. Goal

Ứng dụng desktop cho phép mở WAV, chọn Spectral Subtraction/Wiener, chỉnh tham số, chọn automatic/manual noise estimation, khử nhiễu nền, nghe original/enhanced, xem waveform/spectrogram và xuất WAV mới.

Không yêu cầu PyTorch, checkpoint hoặc Evaluation Framework để chạy các chức năng này. GUI không có SNR/timing giả, không tự viết metric thay phần việc thành viên 2.

## 2. Intuition and Theory

### GUI là nơi điều khiển, không phải nơi viết lại DSP

```text
Chọn method + controls → MethodSpec/registry → factory → Denoiser
WAV → worker đọc/mono/resample 16 kHz → AudioBuffer
    → worker gọi processing service → Denoiser.enhance → EnhancementResult
    → worker chuẩn bị display arrays → signal về GUI thread → vẽ biểu đồ
    → playback / export WAV FLOAT
```

**Registry** là catalog nhỏ chứa ID, tên, factory và parameter metadata. **Factory** là hàm tạo instance từ tham số đã validate. GUI dựng controls theo metadata int/float/bool/enum/path, không if/else theo tên thuật toán. Thêm Wavelet sau này không cần buộc nó dùng STFT: GUI/processing chỉ truyền waveform. STFT trong preview dùng để quan sát output, không phải representation bắt buộc của denoiser.

**Worker thread** là luồng chạy công việc tốn thời gian. Event loop của GUI vẫn nhận tương tác khi worker đọc file, tính DSP, chuẩn bị preview hoặc xuất WAV. Widgets và Matplotlib canvases chỉ cập nhật ở GUI thread; worker trả data hoặc error qua signals. M4 dùng subclass QThread.run cho một tác vụ hữu hạn, không đặt GUI slots vào thread. Cách dùng này và worker-object approach được mô tả trong [Qt QThread documentation](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QThread.html).

Khi thread phát finished, native/thread-local cleanup có thể chưa kết thúc hoàn toàn. App giữ reference, gọi wait sau finished, rồi mới dọn thread. Nếu đóng cửa sổ trong lúc xử lý, app chờ tác vụ xong; không terminate giữa SciPy hoặc khi ghi file. Nút **Dừng phát** chỉ dừng playback, không hủy inference.

### Input/output ownership

Frozen AudioBuffer không khóa NumPy array. Service tạo bản sao private read-only cho inference, kiểm tra result type/method ID/rate/length/finite và trả output có storage riêng. Method viết sai không được làm hỏng audio GUI đang giữ. Service không xác minh alignment từ sample count: algorithm/impulse tests M1–M3 vẫn cần thiết. Không dùng clean reference để shift/crop output.

Thay tham số, method hoặc noise mode làm mất hiệu lực output cũ. Mở recording mới xóa profile cũ và trở về automatic, tránh âm thầm dùng profile môi trường trước. File lỗi không được gán thành input thành công; UI báo lỗi inline và tiếp tục dùng được.

### Biểu đồ và audio thật

Waveform preview tối đa khoảng 20000 điểm, dùng min/max envelope khi cần để giữ peaks. Spectrogram preview tối đa 1200 cột; khi gộp, lấy mean POWER rồi đổi `10 log10(power)`, không trung bình dB. Cả hai spectrogram dùng reference=1 và color range -100..0 dB, không normalize riêng. Đây vẫn không phải calibrated PSD/Hz hoặc dBFS.

Giới hạn chỉ dành cho display; inference/export vẫn dùng mọi mẫu. FFT đầy đủ vẫn tính trong worker nên RAM tăng theo độ dài recording; M4 chưa phải streaming processor cho file rất dài. Chuẩn bị temporary WAV để playback hiện đồng bộ, có thể chậm với recording rất dài.

## 3. Design Decisions

| Thành phần | Lựa chọn |
| --- | --- |
| GUI | PySide6 Widgets, light palette tường minh để không trộn dark OS theme |
| Plots | Matplotlib FigureCanvasQTAgg, hai tabs Waveform/Spectrogram |
| Registry | Fresh dict ID→MethodSpec, lazy factories; không plugin framework |
| Parameters | Metadata int/float/bool/enum/path; validation cả ngoài GUI |
| Input policy | WAV → mono mean → explicit 16 kHz resampling, giữ metadata nguồn |
| Processing | Một finite WorkerThread mỗi tác vụ; kết quả/signals về main thread |
| Playback | Qt QMediaPlayer/QAudioOutput, temporary FLOAT WAV không normalize |
| Export | WAV FLOAT, giữ sample count/rate/amplitude; từ chối existing destination |
| Evaluation | Chưa import, chưa có metrics/timing trong GUI; ghép sau |

Input controls metadata M4 có bounds thực dụng: alpha 0..100, beta/gain_floor 0..1, automatic fraction 0.01..1 và min_valid_frames 1..10000. Đây là phạm vi form của MVP, không thay giới hạn toán học của engine API. Float controls lưu đến 15 chữ số thập phân và hiển thị gọn khoảng 8 significant digits; config thực dùng có trong result diagnostics. Default beta=0.02, Wiener amplitude floor≈sqrt(0.02), fraction=0.2, min frames=5.

Playback dùng cùng volume 0.5 cho original/enhanced; không sửa samples/exports. Nếu peak>1, status playback ghi khả năng device clipping, không tự normalize audio. Backend loading/playback asynchronous: app theo dõi error/state thay vì coi setSource là đã phát thành công. Xem [QMediaPlayer documentation](https://doc.qt.io/qtforpython-6/PySide6/QtMultimedia/QMediaPlayer.html).

### Compatibility và installation thực tế

Runtime kiểm tra trước cài: Python 3.12.16, Linux x86-64, glibc 2.43, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2. PySide6 chưa có ở đầu M4.

Pip dry-run gói tổng PySide6 6.12.0 kéo thêm WebEngine/PDF không dùng. App chỉ cần Widgets và Multimedia nên cài **PySide6-Essentials 6.12.0, PySide6-Addons 6.12.0, shiboken6 6.12.0**. Namespace import vẫn là PySide6. Không cài PyQtGraph vì tái sử dụng Matplotlib; không cài PyTorch hoặc system packages.

Ba wheels cp310-abi3/manylinux_2_34_x86_64 được resolver chấp nhận trên Python 3.12/glibc 2.43, rồi thực sự install/import/draw/playback-test. Metadata compatibility chưa được dùng thay runtime proof. Core Conda 109 packages và explicit spec cũ không đổi. Qt wheels nằm trong cùng Conda environment dưới dạng **pip overlay** (phần bổ sung cài bằng pip).

### Các vấn đề đã phát hiện khi verification

- Sandbox chặn DNS/PipeWire/PulseAudio; resolver/install và native audio checks thực hiện qua quyền ngoài sandbox. Không xem lỗi permission là package không tồn tại hoặc audio backend hỏng.
- Qt-first import từng gây FreeType raster overflow khi render. ldd cho thấy Qt và Matplotlib có đường dẫn FreeType khác nhau; import Matplotlib native renderer trước Qt đã draw được. GUI bootstrap giữ thứ tự này; không sửa system libs/LD_LIBRARY_PATH. Chỉ claim stack/launcher đã kiểm tra, không khẳng định mọi embedding order đều tương thích.
- Các thử nghiệm GUI đầu có native bus/segmentation faults quanh cleanup/icon painting. Implementation cuối dùng finite QThread.run, wait sau finished và WA_DeleteOnClose để native widgets được dọn khi Qt còn sống. Toolbar zoom/pan không bắt buộc cho MVP đã bỏ; app dùng canvases trực tiếp. Các ca lỗi export/close-while-busy được giữ trong tests và final suite thoát sạch. Chưa xác định mọi nguyên nhân native bằng debugger; không che các lần chạy thất bại.
- Native Wayland smoke vẫn in text-input focus diagnostics khi thao tác chương trình; workflow/export/playback hoàn tất exit 0. Chưa kiểm tra mọi IME/native-dialog tương tác bằng người dùng.

## 4. Implementation và cách chạy

| Module/file | Trách nhiệm |
| --- | --- |
| [registry.py](../src/speech_enhancement/registry.py) | MethodSpec/ParameterSpec, DSP lazy factories, schema validation |
| [processing/service.py](../src/speech_enhancement/processing/service.py) | Load policy, ownership và output-contract validation |
| [processing/preview.py](../src/speech_enhancement/processing/preview.py) | Bounded display arrays, không sửa audio |
| [gui/window.py](../src/speech_enhancement/gui/window.py) | UI state, jobs, invalidation, file dialogs, playback/export interaction |
| [gui/worker.py](../src/speech_enhancement/gui/worker.py) | Finite background operation, data/error signals |
| [gui/parameters.py](../src/speech_enhancement/gui/parameters.py) | Dựng form metadata; không chứa tên DSP methods |
| [gui/plots.py](../src/speech_enhancement/gui/plots.py) | FigureCanvas chỉ render arrays ở main thread |
| [gui/playback.py](../src/speech_enhancement/gui/playback.py) | Lazy audio backend, temp WAVs, state/error reporting |
| [GUI smoke example](../examples/m4_gui_smoke.py) | Synthetic workflow, exports, screenshots và optional real playback check |

Kích hoạt environment hiện có và chạy từ repository root:

```bash
source /home/anh-kiet-nguyen/anaconda3/etc/profile.d/conda.sh
conda activate /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement
speech-enhancement-studio
```

Hoặc `python -m speech_enhancement.gui`. Có thể thêm `--input` với WAV thật. Lệnh console đã đăng ký bằng editable install --no-deps --no-build-isolation và --help đã thực chạy. Nếu chạy trong sandbox, desktop/audio cần quyền phù hợp; terminal bình thường dùng desktop session của người dùng.

Workflow:

1. **Mở WAV**; app hiển thị sample rate/channels nguồn và audio đã chuẩn bị 16 kHz mono.
2. Chọn method, chỉnh parameters. Automatic cần khoảng noise-dominant; manual cần chọn observed noise-only WAV phù hợp, không normalize profile riêng.
3. **Khử nhiễu**; controls bị khóa trong tác vụ, progress không hiển thị phần trăm giả.
4. Chọn tabs, **Nghe original/enhanced**, **Dừng phát**.
5. **Xuất enhanced WAV** tới tên mới. Existing file bị từ chối; không có overwrite mode.

Core environment tái tạo từ [environment.yml](../environment.yml) hoặc [Linux explicit spec](../environment-linux-64.explicit.txt). Sau đó, trên Linux x86-64 phù hợp:

```bash
python -m pip install --no-user --require-hashes -r requirements-gui-linux-64.txt
python -m pip install --no-user --no-deps --no-build-isolation -e .
```

[requirements-gui-linux-64.txt](../requirements-gui-linux-64.txt) chứa ba wheel hashes thực từ install report. Nó bổ sung Qt, không thay core Conda lock. Trên platform khác, dùng `python -m pip install --no-user -e '.[gui]'` sau khi kiểm tra resolver; các Linux hashes không phải lock đa nền tảng. Chưa tạo lại toàn bộ environment trên máy thành viên 2. Tránh dùng Conda thay packages chồng lên env đã trộn pip mà không có kế hoạch tái tạo.

Smoke tự tạo synthetic input và observed profile độc lập, không cần dataset:

```bash
python -B examples/m4_gui_smoke.py
python -B examples/m4_gui_smoke.py --native --playback
```

Default offscreen không chạm hardware playback. --native mở cửa sổ thật; --playback kiểm tra PlayingState và position, không chứng minh người nghe đánh giá tốt. Mỗi run tạo thư mục mới artifacts/m4; --output-dir chỉ nhận thư mục chưa tồn tại.

GUI export hiện chỉ xuất WAV, không tự tạo experiment manifest/metrics sidecar. Result diagnostics giữ config trong session; Evaluation sau này chịu trách nhiệm reports/snapshots có thể tái lập. Đây không phải giao diện benchmark hoàn chỉnh.

## 5. Verification — thực chạy

Final full suite, chạy một lần sau khi source hoàn tất:

```bash
env QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m4-tests PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

**259 passed in 40.42s**, gồm 224 cases cũ và 35 M4. Development có các targeted runs để sửa lỗi thực đã phát hiện; sau lifecycle fix, targeted registry/service/GUI 35 passed in 20.59s; sau compact form/palette changes, GUI 9 passed in 20.50s; full suite trên kiểm tra source cuối. Không ghi các native-crash runs đầu là pass.

| Phạm vi | Bằng chứng |
| --- | --- |
| Registry | Lazy imports, parameter schema 5 kinds, defaults/bounds/types/unknown-key validation, actual DSP factories |
| Service | Real methods, private read-only input, mutation/wrong ID/rate/length/nonfinite/wrong result rejection, no input alias |
| Preview | Preserved min/max peaks, power-domain time averaging, finite silence, original samples không đổi |
| GUI | Cả hai methods × automatic/manual; load, fake playback routing, FLOAT export readback, no-overwrite và source preservation |
| State/errors | Parameter changes invalidate output, new recording clears old profile, input/short-auto errors restore controls |
| Concurrency | Slow mock chạy khác main thread, QTimer vẫn tick; close-while-busy chờ hoàn tất và thoát sạch |
| Extensibility | Non-STFT identity-like mock với int/float/bool/enum/path đi qua cùng GUI/service mà không sửa algorithm branches; không claim đã implement Wavelet |

Native smoke cuối thực chạy trên **Wayland**: `artifacts/m4/native-1l_u19v0`. Spectral Subtraction automatic và Wiener manual xử lý synthetic 2 s, xuất đúng mono FLOAT/16 kHz/32000 mẫu; source/profile hashes không đổi. Đã mở các screenshot để kiểm tra labels, contrast, bố cục và shared spectrogram scale.

Playback thật nhận hai audio outputs; Qt FFmpeg backend đọc pcm_f32le/16 kHz/mono, PlayingState được quan sát và position tăng tới **128 ms**. Smoke giảm volume xuống 0.1. Đây là backend execution proof, **không phải subjective listening/quality score**. Metadata ghi rõ subjective_listening=false.

Các checks bổ sung thực chạy: pip check pass sau install; 109 Conda package name/version/build khớp lock; chỉ thêm ba Qt wheels 6.12.0; SHA-256 của core/audio/STFT/noise estimator/Spectral Subtraction/Wiener và core explicit spec không đổi. Fresh root/registry import không nạp SciPy/Matplotlib/Qt/PyTorch. PyTorch chưa cài.

Documentation/static checks thực chạy: parse 40 Python files, 8 Python doc snippets, TOML/console entrypoint; kiểm tra 8 Markdown files, 84 local links/anchors và ba GUI wheel hashes so với install report. Một --help chạy trong sandbox phải dùng temporary Matplotlib cache do user config dir không writable; các checks headless đặt MPLCONFIGDIR dưới /tmp. Không xem cache fallback là algorithm/GUI test failure.

**Chưa kiểm chứng:** speech-quality benchmark, SNR/SNR Improvement/timing framework, subjective listening, mọi native file dialog/IME/accessibility/platform khác, very-long-file performance và setup trên máy thành viên 2. GUI tests dùng fake playback để không phụ thuộc audio server; native smoke riêng mới kiểm tra backend thật.

## 6. Key Takeaways

1. Registry metadata cho phép GUI gọi thêm strategies mà không biết STFT/Wavelet bên trong.
2. Worker xử lý data; widgets/rendering thuộc main thread. Thread finished và native cleanup xong không phải luôn cùng thời điểm.
3. GUI state phải khớp audio/config đã tạo result; đổi input/params cần invalidation rõ ràng.
4. Preview được rút gọn không được thay đổi audio xử lý/xuất hoặc normalize riêng các plots.
5. GUI chạy được và tests pass không thay thế Evaluation hay xác nhận speech tốt hơn.

## 7. Knowledge Check

1. Vì sao FFT/denoising được đưa vào worker nhưng việc cập nhật widgets/canvases phải ở main thread? Vì sao không terminate thread ngay khi người dùng đóng cửa sổ?
2. Sau khi có output, đổi alpha mà chưa chạy lại: vì sao app xóa hiệu lực output cũ thay vì vẫn cho export như bình thường?
3. Vì sao spectrogram preview lấy mean power rồi đổi sang dB, thay vì mean dB? Khi gộp waveform, vì sao min/max envelope giữ thông tin peaks tốt hơn chỉ bỏ xen kẽ samples?

## 8. Next Step

Theo quyết định mới: làm tiếp M5 dataset, M6 training/validation và M7 neural GUI integration/M8 handoff theo từng approval; Evaluation của thành viên 2 được ghép sau. M5 data provenance/splits và M6 validation trong training vẫn cần làm đúng, không đợi Evaluation Framework. Full comparison/quality claims và P0 evaluation acceptance tiếp tục pending. Không tự bắt đầu M5 hoặc tải dataset.
