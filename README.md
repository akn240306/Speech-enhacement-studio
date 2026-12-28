# Speech Enhancement Studio

Ứng dụng Python desktop xử lý speech enhancement offline, so sánh hai phương pháp DSP cổ điển và hai mô hình neural spectral masking nhỏ.

## Trạng thái

**Milestone 0 — thiết kế đã được duyệt, tài liệu được hoàn thiện ngày 2026-11-29.**

**Cập nhật 2026-11-30:** đã thiết lập Conda environment riêng và kiểm tra imports của bộ thư viện ban đầu theo approval riêng của chủ dự án.

**M1 đã triển khai và kiểm tra ngày 2026-11-30:** shared contracts, WAV I/O, mono/resampling, STFT/iSTFT, Matplotlib plots và demo. Bộ tests tại mốc M1: **99 passed**. Xem [hướng dẫn M1](docs/m1_audio_pipeline.md).

**M2 đã triển khai và kiểm tra ngày 2026-12-10:** manual/automatic noise estimation, power-domain Spectral Subtraction, tests và demo. Suite tại mốc M2: **162 passed in 11.43s**, gồm 99 tests M1 và 63 tests M2. Xem [hướng dẫn M2](docs/m2_spectral_subtraction.md).

**M3 — phần DSP Engine và demo đã triển khai ngày 2026-12-10:** Wiener, common contract tests và shared-input comparison. Suite tại M3: **224 passed in 19.27s**. Xem [hướng dẫn M3](docs/m3_wiener.md).

**M4 — GUI MVP đã triển khai ngày 2026-12-10:** registry, processing service, background jobs, playback, plots và export. Suite tại M4: **259 passed in 40.42s** (224 cũ + 35 M4). Cửa sổ Wayland thật đã xử lý/export; audio backend đã vào PlayingState với position tăng. Xem [hướng dẫn M4](docs/m4_gui.md).

**M5 — dataset pipeline đã triển khai ngày 2026-12-11:** dùng ZIP local chủ dự án đã tải; inventory, manifests/split audit, controlled-SNR mixing và readback/source regeneration. Smoke 18 mixtures; pilot 300 mixtures từ khoảng 30,2 phút clean source. **Full suite 320 passed in 41.52s** (259 cũ + 61 M5). Xem [hướng dẫn M5](docs/m5_dataset.md). Đây là custom pilot với filename grouping, chưa xác minh speaker identity hoặc per-file original-source/license mapping.

**M6 — tiny neural masking đã triển khai và training ngày 2026-12-11:** MLP 214.273 parameters, train-only normalization, validation selection, checkpoint và waveform inference. Pilot dừng sau 5 epochs; chọn epoch 2, validation mask MSE 0.156888 trước train -> 0.123924. Full suite **360 passed in 54.64s** (320 cũ +40 M6). Xem [hướng dẫn M6](docs/m6_neural_masking.md).

**M7 — phần neural GUI đã triển khai ngày 2026-12-11:** ba methods chung workflow; chọn thư mục checkpoint, optional dependency status, background load/inference, plots/playback/export. Full suite **383 passed in 79.21s** (360 cũ +23 M7). Native Wayland smoke với checkpoint M6 đã chạy cả ba methods/export và neural playback backend. Xem [hướng dẫn M7](docs/m7_neural_gui.md).

**M8 — docs/handoff và tutorial Evaluation ngày 2026-12-11:** bổ sung hướng dẫn nhận code/data/checkpoint, tái lập môi trường, demo/interview và tutorial từng chặng để thành viên 2 tự xây Evaluation. Reference code được trích sang thư mục tạm: **39 passed** khi cung cấp checkpoint; **38 passed, 1 skipped** khi không cung cấp. Không tạo production Evaluation source hoặc chạy final speech benchmark. Xem [M8 handoff](docs/m8_handoff.md) và [tutorial Evaluation](docs/evaluation_tutorial.md).

**Evaluation sau M8 — 2026-12-13:** theo approval mới, đã triển khai metrics/runner/timing/reporting và GUI optional clean-reference metrics. **Full suite 444 passed in 98.19s**; final test run `test-6ex3hn1g` có **900/900 OK rows, 45/45 common complete cases**. Mean SNR Improvement: Wiener **+1.054 dB**, Spectral Subtraction **+0.660 dB**, Neural **+0.265 dB**; Neural có 13/45 cases âm. Audit readback 180 WAVs và tính lại đủ 900 rows, sai khác tối đa 3.91e-14 dB. Xem [kết quả thật](docs/evaluation_results.md), [hướng dẫn thuyết trình](docs/evaluation_presenter_guide.md) và [kịch bản 7–10 phút](docs/evaluation_presentation.md).

Evaluation cơ bản, benchmark waveform/timing và GUI integration đã có bằng chứng trong runtime hiện tại. Đây là custom pilot, chưa subjective listening/MOS/STOI/PESQ hoặc cross-platform verification. Hai DSP methods/GUI chạy không cần PyTorch/checkpoint; neural dùng optional ML và checkpoint. Các counts M1–M8 ở trên là ledgers lịch sử, không thay số đo quality hiện tại.

## Phạm vi

| Ưu tiên | Đầu ra |
| --- | --- |
| P0 | WAV import/export; Spectral Subtraction; Wiener Filtering; desktop GUI; playback; waveform/spectrogram; evaluation cơ bản |
| P1 | Dataset pipeline tái lập; tiny MLP spectral masking; checkpoint; DSP–ML comparison |
| P2 | Wavelet và phương pháp khác; metrics bổ sung; UI nâng cao; các hướng mở rộng sau dự án |

Input xử lý ban đầu: **16 kHz, mono, WAV**. Dự án offline, chưa có real-time microphone processing. Không đặt yêu cầu neural model phải tốt hơn DSP; kết luận phải dựa vào phép đo công bằng.

P0 phải chạy mà không cần PyTorch hoặc checkpoint. GUI MVP hoàn thành sau hai DSP algorithms và trước dataset/ML training.

## Tài liệu để bắt đầu

**Bạn thứ hai chuẩn bị thuyết trình:** mở [Evaluation — bắt đầu ở đây](docs/evaluation_start_here.md), chưa cần cài môi trường hoặc chạy lại benchmark.

1. [Architecture và contracts v0.1](docs/architecture.md): module dependencies, data flow, noise estimation, môi trường và các quy ước khoa học.
2. [Development roadmap](docs/roadmap.md): milestones, acceptance criteria và scope gates.
3. [Team handoff](docs/team_handoff.md): ownership hai thành viên, evaluation interfaces, metrics, timing policy và integration checklist.
4. [M1 — Audio pipeline](docs/m1_audio_pipeline.md): source/API, cách chạy, giải thích thuật toán nền và kết quả kiểm chứng thực tế.
5. [M2 — Noise estimation và Spectral Subtraction](docs/m2_spectral_subtraction.md): công thức, assumptions, code có comments, cách chạy và giới hạn đã kiểm tra.
6. [M3 — Wiener và DSP comparison](docs/m3_wiener.md): estimated signal power, Wiener gain, differences với M2 và Evaluation integration còn chờ.
7. [M4 — Desktop GUI](docs/m4_gui.md): cách mở app/cài GUI, registry/worker/state flow và verification/limitations.
8. [M5 — Dataset pipeline](docs/m5_dataset.md): ZIP local, source terms, grouping/splits, công thức mixing, manifests và data verification.
9. [M6 — Neural masking](docs/m6_neural_masking.md): model/shapes/target/loss, CPU setup, training/checkpoint/inference và actual validation results.
10. [M7 — Neural GUI](docs/m7_neural_gui.md): checkpoint folder, lazy factory/capability controls, native GUI verification tại M7; benchmark bổ sung sau M8.
11. [M8 — Handoff và tái lập](docs/m8_handoff.md): máy thành viên 2, Conda setup, files cần nhận, runbook và bằng chứng/giới hạn.
12. [Tutorial Evaluation cho người mới](docs/evaluation_tutorial.md): cần đánh giá gì/vì sao, SNR tính tay, code/tests từng file, mocks/runner, DSP/neural integration, reports và final test protocol.
13. [Demo và interview](docs/demo_and_interview.md): demo 3–5 phút, giải thích kiến trúc và cách trình bày kết quả đúng bằng chứng.
14. [Evaluation results](docs/evaluation_results.md): protocol đã freeze, actual scores, figures, case study và giới hạn.
15. [Presenter guide](docs/evaluation_presenter_guide.md): giải thích metric/protocol/code và 28 câu phản biện.
16. [Presentation content](docs/evaluation_presentation.md): nội dung slides và speaker notes 7–10 phút.
17. [GPT tutor prompt](docs/evaluation_gpt_tutor_prompt.md): học từng bước, hỏi kiểm tra và tập dượt dựa trên số liệu thật.

## Kiến trúc cốt lõi

```text
AudioBuffer → Denoiser.enhance(...) → EnhancementResult
```

Interface chung ở mức waveform. STFT-based methods dùng chung STFT utility bên trong; một Wavelet method tương lai có thể dùng representation riêng. GUI, benchmark runner và metrics không phụ thuộc representation nội bộ của denoiser.

Registry cung cấp bốn lazy factories; GUI dựng controls từ int/float/bool/enum/path và file/folder metadata. Processing service bảo vệ input và validate output. GUI không import PyTorch để khởi động; chỉ tạo neural model trong worker khi chạy method đó. Thiếu optional ML không chặn DSP. Registry/GUI không có xử lý riêng theo representation nội bộ của denoiser.

## Phân công

| Thành viên | Trách nhiệm chính |
| --- | --- |
| Thành viên 1 — chủ dự án | Shared contracts; Audio/DSP/ML Engine; registry; GUI; tích hợp hệ thống |
| Thành viên 2 | Học/kiểm chứng module Evaluation đã triển khai; phân tích số liệu và trình bày/phản biện |
| Cả hai | Review contract và scientific protocol; integration tests |

Approval 2026-12-13 chuyển phần implementation Evaluation sang coding assistant theo specification nhóm, gồm cả benchmark và GUI; thành viên 2 nhận bộ source/evidence và tài liệu tự học/thuyết trình. Synthetic/Identity/mocks vẫn là nền tảng kiểm tra framework. Contract v0.1 giữ nguyên.

## Môi trường và dependencies

`pyproject.toml` khai báo yêu cầu package và các nhóm tính năng; không phải environment lock:

| Nhóm | Dependencies |
| --- | --- |
| Lõi | NumPy, SciPy, SoundFile |
| `dev` | pytest, Matplotlib |
| `gui` | PySide6-Essentials 6.12.0, PySide6-Addons 6.12.0, Matplotlib |
| `ml` | PyTorch 2.15.0; Linux CPU wheel overlay được lock riêng |

Môi trường được chọn là **Conda `speech-enhancement`**, thay cho phương án `.venv` ban đầu. Vị trí trên máy chủ dự án:

```text
/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement
```

| Thành phần đã kiểm tra | Phiên bản |
| --- | --- |
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| SoundFile | 0.14.0, libsndfile 1.2.2 |
| pytest | 9.2.0 |
| Matplotlib | 3.11.2 |
| pip | 26.2.2 |
| Optional ML | PyTorch 2.15.0+cpu |

Các gói core được cài từ `conda-forge`. Conda package `pysoundfile` cung cấp import `soundfile`; `matplotlib-base` cung cấp Matplotlib. M4 thêm ba pip wheels PySide6-Essentials/Addons/shiboken6 6.12.0 trong cùng Conda environment; namespace import là PySide6. Không cài gói tổng WebEngine/PDF hoặc PyQtGraph không dùng.

- [environment.yml](environment.yml): pin phiên bản trực tiếp, dùng để giải quyết dependencies khi tạo lại môi trường. Chưa kiểm thử trên nền tảng khác.
- [environment-linux-64.explicit.txt](environment-linux-64.explicit.txt): danh sách chính xác 109 Conda packages/builds/URLs với MD5, dành cho tái tạo trên Linux x86-64 phù hợp. Đây không phải lock đa nền tảng.
- [requirements-gui-linux-64.txt](requirements-gui-linux-64.txt): ba Qt wheel hashes đã install-test; bổ sung GUI sau core env, không nằm trong Conda explicit spec.
- [requirements-ml-linux-64.txt](requirements-ml-linux-64.txt): tám ML CPU overlay pins/hashes đã install-test; giữ nguyên core/GUI packages. Xem caveats/platform tại M6.

Python target range vẫn là `>=3.12,<3.15`; runtime verified là **3.12.16, Linux x86-64, glibc 2.43**. DSP tests, offscreen GUI và native Wayland/playback smoke đã chạy. M6 đã kiểm tra Torch/NumPy bridge, forward/backward, CPU training và checkpoint inference. Chi tiết font/thread tại M4 và ML overlay/training tại M6; không suy ra speech quality từ tests hoặc mask loss.

### Sử dụng môi trường đã tạo trên máy này

```bash
source /home/anh-kiet-nguyen/anaconda3/etc/profile.d/conda.sh
conda activate /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement
python -c "import sys; print(sys.executable)"
```

Đường dẫn Python phải trỏ vào environment trên. `source` chỉ nạp hỗ trợ Conda vào terminal hiện tại; không sửa shell startup files. Trong IDE, chọn interpreter:

```text
/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python
```

### Tạo lại trên máy khác

Từ thư mục gốc repository, trên máy đã cài Conda và chưa có environment trùng tên:

```bash
conda env create --file environment.yml --no-default-packages
conda activate speech-enhancement
```

Đây là hướng dẫn tái tạo từ manifest, chưa chạy trên máy thành viên 2. Muốn dùng đúng các builds Linux đã lưu, tạo một environment mới từ explicit spec:

```bash
conda create --name speech-enhancement-repro --file environment-linux-64.explicit.txt --no-default-packages
```

Khi setup Conda đã kiểm tra interpreter/prefix, imports, native libraries và `pip check`. Metadata/history của base và hai environments có sẵn được đối chiếu trước/sau setup và không thay đổi. M1 bổ sung audio tests, M4 GUI/native playback, M5 dataset checks, M6 neural shapes/training/checkpoint/inference. M6 overlay không thay pre-existing package versions hoặc 109 Conda builds.

Code dự án giữ trong `src/speech_enhancement` của repository, tách khỏi environment. Đã đăng ký project ở editable mode trong Conda environment. Explicit spec chỉ ghi thư viện Conda; cần bước cài local project bên dưới khi tái tạo.

### Chạy M1

Sau activation, từ repository root:

```
python -m pip --no-cache-dir install --no-deps --no-build-isolation -e .
MPLBACKEND=Agg python -m pytest -q -W error
MPLBACKEND=Agg python examples/m1_audio_pipeline.py
```

Demo tự tạo thư mục mới dưới `artifacts/m1/run-*`, chứa WAV tái tạo, waveform/spectrogram PNG và metadata. Với WAV riêng: thêm `--input "YOUR_RECORDING.wav"`, thay bằng đường dẫn thật. Demo không khử nhiễu; nó kiểm tra vòng STFT/iSTFT.

### Chạy M2

Sau activation và editable install ở trên, từ repository root:

```bash
python -B examples/m2_spectral_subtraction.py --noise-mode automatic
python -B examples/m2_spectral_subtraction.py --noise-mode manual
```

Demo synthetic 2 s có tone bursts và khoảng nghỉ; manual dùng quan sát noise độc lập, không dùng chính noise component của mixture. Mỗi run tạo thư mục mới trong `artifacts/m2` với noisy/enhanced WAV, waveform, hai spectrogram dùng chung color scale và metadata. Manual có thêm WAV profile. Đây không phải speech benchmark.

Với WAV của mình: thêm `--input` và đường dẫn thật. Manual cần thêm `--noise-reference` trỏ tới observed noise-only WAV. Các tham số alpha/beta/fraction và minimum-frame policy được giải thích tại [M2](docs/m2_spectral_subtraction.md#3-design-decisions).

### Chạy M3 — hai DSP methods trên cùng input

```bash
python -B examples/m3_compare_dsp.py --noise-mode automatic
python -B examples/m3_compare_dsp.py --noise-mode manual
```

Mỗi run tạo thư mục mới trong `artifacts/m3` với noisy/spectral_subtraction/wiener WAV, waveform so sánh, ba spectrogram và metadata. Manual thêm noise profile WAV. Cùng STFT/noise config và amplitude gain floor; không normalize output riêng. `--gain-floor` đặt mức sàn amplitude chung, tương ứng beta=floor² cho Spectral Subtraction. Với WAV riêng, thêm `--input`, và `--noise-reference` khi manual.

Đây là demo/contract integration, chưa phải Evaluation benchmark: không tính SNR hoặc processing time, không giả lập runner/metric results.

Các API chính:

| Module | API |
| --- | --- |
| `speech_enhancement.core.contracts` | AudioBuffer, EnhancementResult, Denoiser, validate_audio_buffer |
| `speech_enhancement.audio` | load_wav, save_wav, to_mono, resample_audio |
| `speech_enhancement.transforms.stft` | STFTConfig, STFTResult, stft, istft |
| `speech_enhancement.visualization` | plot_waveform, plot_spectrogram |
| `speech_enhancement.noise.estimation` | NoiseEstimationConfig, NoiseEstimate, estimate_noise_power |
| `speech_enhancement.methods.spectral_subtraction` | SpectralSubtractionConfig, SpectralSubtractionDenoiser, spectral_subtraction_gain |
| `speech_enhancement.methods.wiener` | WienerConfig, WienerDenoiser, wiener_gain |
| `speech_enhancement.registry` | builtin_methods, MethodSpec, ParameterSpec |
| `speech_enhancement.processing.service` | load_for_studio, load_reference_for_studio, enhance_audio, enhance_audio_with_timing |
| `speech_enhancement.evaluation.metrics` | MetricValue, snr_db, snr_improvement, evaluate_enhancement |
| `speech_enhancement.evaluation.runner` | run_benchmark, waveform_sha256 |
| `speech_enhancement.evaluation.reporting` | summarize, write_reports |
| `speech_enhancement.data.pipeline` | DatasetConfig, prepare_dataset, verify_dataset, read_jsonl |
| `speech_enhancement.data.mixing` | mix_at_snr, MixedAudio, component_snr_db (mixer checks) |
| `speech_enhancement.ml.training` | train (CPU, train/validation only) |
| `speech_enhancement.methods.neural` | NeuralSpectralMaskDenoiser |

### Làm mượt gain theo thời gian

Spectral Subtraction và Wiener có tùy chọn **Temporal smoothing (EMA)**, mặc định tắt. Xem [công thức, GUI, CLI và tuning trên validation](docs/temporal_gain_smoothing.md).

### Chạy M4 — desktop app

Sau activation environment hiện có:

```bash
speech-enhancement-studio
```

Hoặc `python -m speech_enhancement.gui`. Mở WAV, chọn method/noise mode, khử nhiễu, nghe/xem và xuất file mới. GUI không ghi đè WAV đã tồn tại. Đổi cấu hình làm mất hiệu lực output cũ; mở recording mới xóa noise profile cũ.

Trên Linux x86-64 phù hợp, sau khi tạo core Conda env từ manifest/spec:

```bash
python -m pip install --no-user --require-hashes -r requirements-gui-linux-64.txt
python -m pip install --no-user --no-deps --no-build-isolation -e .
```

Platform khác dùng `python -m pip install --no-user -e '.[gui]'` sau compatibility/resolver check; chưa verified trên máy khác. [M4](docs/m4_gui.md) có smoke synthetic và giải thích wheel overlay, import order, audio/backend limitations. Không sửa Python hệ thống hoặc Conda base.

WAV export dùng FLOAT và từ chối existing destination. ML dependencies cần resolver/runtime checks và approval riêng ở milestone tương ứng.

### Chạy M5 — chuẩn bị dữ liệu từ ZIP đã có

Đặt `MS-SNSD-master.zip` tại repository root, rồi trong Conda environment hiện có:

```bash
python -B examples/m5_prepare_dataset.py --config configs/m5_smoke.json
python -B examples/m5_prepare_dataset.py --config configs/m5_pilot.json
```

Không có download; không chạy scripts trong archive. Mỗi lệnh tạo output mới dưới `data/m5/`. Có thể chỉ rõ `--archive` và `--output-dir` chưa tồn tại. Các bản cuối trên máy này nằm ở `data/m5/2026-12-11-smoke` và `data/m5/2026-12-11-pilot`.

```bash
python -B examples/m5_prepare_dataset.py --verify-only data/m5/2026-12-11-pilot
```

Pilot có 210/45/45 mixtures, mỗi đoạn 4 giây/16 kHz mono, SNR 0/5/10 dB. Dữ liệu upstream test không được dùng; split labels này là custom pilot từ upstream training. ZIP/raw/pairs bị Git ignore; [snapshot manifests](manifests/m5_pilot/) dùng để bàn giao metadata và đối chiếu sau khi tái tạo dataset. Không ghép smoke và pilot thành một dataset vì chia sẻ nguồn. [M5](docs/m5_dataset.md) giải thích nguồn chưa xác minh, giới hạn grouping và noise ground truth chỉ thuộc data/training/reference checks.

### Chạy M6 — CPU training và standalone neural inference

Sau core Conda env, trên Linux x86-64/CPython 3.12 phù hợp, thêm optional CPU ML:

```bash
python -m pip install --no-user --require-hashes -r requirements-ml-linux-64.txt
python -m pip install --no-user --no-deps --no-build-isolation -e .
```

Môi trường hiện có trên máy này đã cài. Lệnh training tạo run mới; không overwrite các runs đã có:

```bash
python -B examples/m6_train.py --dataset-root data/m5/2026-12-11-smoke --config configs/m6_smoke.json
python -B examples/m6_train.py --dataset-root data/m5/2026-12-11-pilot --config configs/m6_pilot.json
```

Selected checkpoint thực tế nằm tại `artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002/`. [Training metadata snapshot](manifests/m6_pilot/) không chứa weights/audio; giữ checkpoint local hoặc tái tạo theo [M6](docs/m6_neural_masking.md). Inference chỉ cần noisy WAV:

```bash
python -B examples/m6_denoise.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002 --input data/m5/2026-12-11-pilot/pairs/validation/validation-000000_noisy.wav --output artifacts/m6/new_neural_preview.wav
```

Output WAV/JSON phải chưa tồn tại. Model dùng shared STFT, context 5 frames và training normalization; không nhận clean/noise target/manual profile trong inference. M7 bên dưới cho phép chọn model này trong GUI.

### Chạy M7 — dùng neural model trong GUI

Mở `speech-enhancement-studio`, load WAV và chọn **Neural Spectral Masking**. Bấm `…` ở **Thư mục checkpoint** để chọn `artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002` hoặc folder model hợp lệ khác. Folder phải có cả `weights.pt` và `metadata.json`; chọn xong bấm **Khử nhiễu**.

Controls noise estimation/profile bị vô hiệu hóa với neural. Đổi checkpoint/method làm mất hiệu lực output cũ; tham số/checkpoint được nhớ trong phiên app khi chuyển methods. Missing PyTorch hoặc checkpoint lỗi có thông báo, DSP vẫn dùng được. [M7](docs/m7_neural_gui.md) ghi workflow và limits. GUI export chỉ WAV như M4, không tự tạo Evaluation report.

Smoke GUI trong process mới, không audio hardware:

```bash
python -B examples/m7_gui_smoke.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002
```

Native run thật đã tạo artifacts ở `artifacts/m7/2026-12-11-native/`, gồm waveform/spectrogram screenshots, ba WAV và metadata. Playback backend pass không thay subjective listening hoặc speech-quality comparison.

### Complex Neural Spectral Masking

Phương pháp tùy chọn `neural_complex_masking` dùng MLP dự đoán mặt nạ phức để điều chỉnh biên độ và pha, với loss Complex Signal Approximation. Trong GUI, chọn **Complex Neural Spectral Masking** và thư mục checkpoint riêng của phương pháp. Xem [công thức, quy trình train/inference và lệnh benchmark](docs/complex_neural_masking.md).

## Scientific protocol

- Clean reference và ground-truth noise không được truyền vào inference thông thường.
- Manual noise profile là audio nhiễu quan sát được; không lấy component noise đã biết của mixture để giả làm profile.
- SNR dùng waveform đã căn chỉnh, cùng sample rate/length và scaling; không normalize riêng trước khi tính.
- Ground-truth noise chỉ dùng trong synthetic fixtures/reference checks; clean/noise targets của supervised training thuộc pipeline huấn luyện riêng.
- Chia dữ liệu theo speaker/recording và nguồn noise trước khi cắt overlapping frames; fit learned normalization trên training set.
- Ghi seed, split manifest, cấu hình preprocessing/model, phiên bản môi trường và checkpoint provenance.
- Báo cáo cả failures, distortion và trường hợp SNR giảm. Không bịa kết quả hoặc ngầm bỏ mẫu lỗi.

## Chạy Evaluation và dùng trong GUI

Trong Conda environment hiện có, từ repository root:

```bash
python -B examples/evaluate_m5.py --dataset-root data/m5/2026-12-11-pilot --split validation --limit 3
```

Lệnh trên chạy Noisy + hai DSP, chưa cần Torch. Final comparison có neural dùng config đã freeze và checkpoint M6:

```bash
python -B examples/evaluate_m5.py --config configs/evaluation_pilot.json --final-test
python -B examples/evaluation_report.py --run-dir RESULTS_DIRECTORY
```

Thay RESULTS_DIRECTORY bằng folder mới CLI vừa in ra. Mỗi benchmark tạo run mới; không ghi đè runs cũ. Frozen config dành cho đúng dataset/checkpoint snapshots đã bàn giao: nếu tái tạo manifests khác, review hashes/protocol và dùng config mới trước test, không âm thầm bỏ kiểm tra. `results/` vẫn bị Git ignore; [evidence bundle](manifests/evaluation_pilot/test-6ex3hn1g/) chứa metadata/raw rows không audio/weights, figures đã lưu trong docs.

Trong app: mở noisy WAV → có thể chạy bình thường để xem enhance-only time. Nếu muốn SNR, chọn **Clean reference** đúng recording/alignment; clean được chuyển mono/resample giống input trước khi kiểm tra length và tính metrics. GUI hiển thị format gốc/sau chuẩn bị, không tự crop/pad/shift hoặc normalize biên độ. Xem [hướng dẫn nạp reference dataset khác](docs/clean_reference_loading.md). Clean chỉ vào metrics, không vào denoiser. Đổi cấu hình/xem recording mới xóa hiệu lực output/metrics cũ. Bỏ clean vẫn giữ enhanced waveform và timing.

Thành viên 2 đọc theo thứ tự: [report](docs/evaluation_results.md) → [presenter guide](docs/evaluation_presenter_guide.md) → [kịch bản](docs/evaluation_presentation.md) → [prompt học GPT](docs/evaluation_gpt_tutor_prompt.md); mở [tutorial/code](docs/evaluation_tutorial.md) để đào sâu. Không cần train lại hoặc chạy lại final test chỉ để đọc/thuyết trình kết quả. Chi tiết setup trên máy khác và verification tại [M8 handoff, cập nhật Evaluation](docs/m8_handoff.md#9-cập-nhật-evaluation-sau-m8--2026-12-13).
