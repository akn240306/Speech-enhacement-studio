# Architecture — Milestone 0

Status: M0 duyệt ngày 2026-11-29; M1 ngày 2026-11-30; M2/M3 DSP và M4 GUI ngày 2026-12-10; M5 dataset, M6 ML, M7 neural GUI và M8 docs/handoff ngày 2026-12-11. Contract version: **v0.1**. Core/audio/STFT/DSP, registry, processing service/preview, GUI, data và neural engine/integration đã có source. Evaluation/timing/full benchmark đã được triển khai sau approval 2026-12-13; full suite 444 pass và pilot test 900 rows đã đo. Các ledgers M0–M8 bên dưới giữ lịch sử từng mốc. [Tutorial](evaluation_tutorial.md) hiện đồng bộ code production; [report](evaluation_results.md) và [presenter guide](evaluation_presenter_guide.md) ghi kết quả/giới hạn.

## 1. Requirements và scope

Functional requirements P0:

- Đọc WAV; chuyển về 16 kHz mono bằng preprocessing tường minh.
- Chọn Spectral Subtraction hoặc Wiener; cấu hình tham số.
- Hỗ trợ observed manual noise profile và automatic noise estimation.
- Nghe original/enhanced audio; xem waveform và spectrogram; xuất WAV.
- Tính reference-based metrics khi có clean reference hợp lệ.
- Xử lý nền để GUI tiếp tục nhận tương tác.

P1 bổ sung dataset pipeline, tiny MLP masking, training, checkpoint và fair DSP–ML benchmark. P0 không phụ thuộc PyTorch/checkpoint.

Sau approval M4, GUI MVP triển khai độc lập Evaluation. Reference metrics/shared timing và full comparison nối sau handoff cho thành viên 2; GUI chạy được không chứng minh P0 Evaluation hoàn thành. Training validation và data split audit vẫn thuộc nhánh chính.

Non-functional requirements: đơn giản, modular, type hints, lỗi rõ ràng, không sửa source data, không overwrite outputs có giá trị, configuration/provenance tái lập, kiểm thử đúng numerical behavior. Nhóm có hai người; kế hoạch ban đầu dưới ba tuần.

## 2. Contract v0.1

Đây là khai báo rút gọn để hai thành viên thống nhất interface. Implementation có validation tại [core/contracts.py](../src/speech_enhancement/core/contracts.py). Dataclasses chứa NumPy array dùng thêm eq=False để tránh phép so sánh == không rõ nghĩa; fields/signature không đổi. Frozen không làm samples bất biến.

```python
from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AudioBuffer:
    samples: NDArray[np.float32]
    sample_rate: int


@dataclass(frozen=True)
class EnhancementResult:
    audio: AudioBuffer
    method_id: str
    diagnostics: Mapping[str, object] = field(default_factory=dict)


class Denoiser(Protocol):
    def enhance(
        self,
        audio: AudioBuffer,
        *,
        noise_reference: AudioBuffer | None = None,
    ) -> EnhancementResult:
        ...
```

### Audio invariants

- `samples` là NumPy `float32`, mono, shape `(N,)`, `N > 0`, không có NaN/Inf.
- `sample_rate` là số nguyên dương. `AudioBuffer` không hardcode 16 kHz; processing policy của project ban đầu chọn 16 kHz.
- Float waveform giữ scaling của dữ liệu. Giá trị vượt khoảng PCM thông thường không bị âm thầm clip hoặc normalize.
- Denoiser không sửa input/noise reference tại chỗ. Frozen dataclass không bảo vệ array khỏi in-place mutation; cần contract tests.
- Output giữ sample rate, số mẫu và alignment của input đã preprocessing.
- Zero-valued audio là input hợp lệ. Empty array là input không hợp lệ. Các preconditions riêng như độ dài cần cho automatic noise estimation phải được báo rõ.
- Không dùng clean reference để sửa alignment sau inference. Thuật toán chịu trách nhiệm bù delay/padding do chính nó tạo ra.

### Result và configuration

- `method_id` phải khớp ID được factory/runner yêu cầu.
- `diagnostics` chỉ chứa dữ liệu chuyển được sang JSON: warnings, estimator mode, số frame được chọn và thông tin tương tự; không bắt buộc mask hoặc spectrum.
- Algorithm parameters được validate khi khởi tạo denoiser. Benchmark lưu snapshot cấu hình bên ngoài, không suy đoán từ object internals.
- Processing time được đo bên ngoài denoiser bằng helper dùng chung, không do từng thuật toán tự báo cáo.
- Mỗi call là một recording độc lập; không mang adaptive noise state của recording trước sang recording sau. Learned model weights có thể được tái sử dụng.

Không có clean reference hoặc ground-truth noise trong inference interface. Nếu method không hỗ trợ noise reference mà vẫn nhận profile, phải báo lỗi rõ ràng thay vì âm thầm bỏ qua.

## 3. Strategy và Registry/Factory

Processing service nhận đối tượng đáp ứng `Denoiser` và gọi cùng `enhance()`. Đây là Strategy Pattern: thay implementation mà giữ nguyên contract waveform. Không cần một base class bắt buộc mọi method kế thừa STFT.

Registry là mapping `method_id -> MethodSpec`, với:

| Trường | Trách nhiệm |
| --- | --- |
| `id`, `label` | Stable identifier và tên hiển thị |
| `factory` | Validate cấu hình và tạo denoiser |
| `parameters` | Parameter names, labels, types, defaults, bounds/choices |
| `supports_noise_reference` | Khả năng nhận observed manual profile |
| `description`, `optional_import`, `dependency_help` | Hướng dẫn và optional-dependency availability, không import runtime |

GUI dựng controls cho int, float, bool, enum và path từ metadata; M7 thêm `path_kind=file/directory`, mặc định file để giữ compatibility. Parameter values được cache theo method trong RAM của phiên app. Validation vẫn tồn tại ngoài GUI. Registry không chứa Qt widgets.

Factory neural dùng lazy imports; khởi động GUI/DSP không buộc import PyTorch. Optional module lookup không thay runtime compatibility proof. Thiếu module -> neural có reason/Run disabled, DSP vẫn dùng được. Checkpoint schema/hash/config load và inference chạy worker; controls/error recovery chung. Neural folder mặc định trống, lấy cấu hình từ checkpoint; không cho GUI sửa kiến trúc đã train. Noise-profile capability guard giữ None cho methods không hỗ trợ, không chỉ disable widgets.

Thêm Wavelet sau này: thêm method/config, registry entry, optional dependency và tests. GUI/evaluation không sửa logic nếu tham số nằm trong schema đã hỗ trợ. Một tương tác UI hoàn toàn mới có thể cần mở rộng schema/UI; không cam kết mọi phương pháp tương lai đều không bao giờ cần sửa giao diện.

Không xây plugin discovery, dependency injection framework hoặc hệ thống inheritance phức tạp ở giai đoạn này.

## 4. Module dependencies

Package `speech_enhancement` dùng src layout. M1 tạo core/audio/STFT/visualization; M2 noise estimation/subtraction; M3 Wiener; M4 registry, processing.service/preview và GUI; M5 data; M6 ML/neural; M7 mở rộng registry/GUI qua metadata. Evaluation/timing/reporting đã có source sau M8. Root chỉ nạp core; registry lazy không nạp SciPy/Matplotlib/Qt/ML.

| Module/package | Phụ thuộc chính | Trách nhiệm |
| --- | --- | --- |
| `core.contracts` | NumPy, standard library | AudioBuffer, EnhancementResult, Denoiser |
| `audio` | core, SoundFile, SciPy | I/O, mono conversion, resampling |
| `transforms.stft` | core, SciPy | STFT/iSTFT và configuration |
| `noise.estimation` | core, STFT utility | Manual/automatic noise power estimation |
| `methods.spectral_subtraction` | core, STFT utility, noise estimation | Spectral Subtraction |
| `methods.wiener` | core, STFT utility, noise estimation | Wiener |
| `methods.neural` | core, STFT, NumPy features; Torch/checkpoint lazy khi tạo instance | CPU waveform -> learned mask -> waveform |
| `ml` | core/audio/STFT/data manifests, NumPy, PyTorch | Features/targets, frame Dataset/DataLoader, tiny MLP, validation selection, checkpoints |
| `data` | core, audio, NumPy, SoundFile, standard library | Local ZIP inventory, manifest, split audit, mixture generation/readback |
| `registry` | core, lazy factories | Discovery metadata và khởi tạo |
| `processing.service` | core, audio, NumPy/SoundFile | Private read-only input, waveform dispatch, output validation |
| `processing.preview` | core, shared STFT, NumPy | Bounded display arrays tính trong worker |
| `processing.timing` | core, standard library | Shared enhance-only timing; service GUI và runner dùng chung |
| `evaluation` | core, NumPy, shared timing helper | Metrics, runner, reporting; optional preview dùng visualization/Matplotlib |
| `visualization` | core, STFT utility | Dữ liệu waveform/spectrogram |
| `gui` | processing, registry, audio, Qt, Matplotlib QtAgg | Widgets, finite workers, plots, playback/export |

Dependency rules:

- Core không import Qt, PyTorch, SciPy, registry hoặc evaluation.
- DSP methods không import GUI hoặc evaluation và không import lẫn nhau.
- Evaluation runner không import concrete denoisers, registry hoặc GUI; nhận sẵn instances. Reporting dùng Matplotlib khi cần, metrics không phụ thuộc Matplotlib.
- Timing helper chỉ phụ thuộc core và standard library. Nó nằm trong `processing`, không import service/registry; tránh circular imports.
- Registry/factory được gọi ở composition layer; `processing` package initializer phải nhẹ, không eager-import mọi method.
- GUI không tính lại công thức SNR hoặc viết lại thuật toán DSP.

M4 GUI dựng form từ metadata (int/float/bool/enum/path), không rẽ nhánh theo concrete method ID. Service nhận Denoiser và chỉ biết waveform contract. Preview STFT quan sát waveform, không ép representation của algorithm. Native widgets được xóa khi Qt còn hoạt động; close trong lúc job chạy chờ finished/wait, không terminate. Chi tiết import order/font và runtime verification tại [M4](m4_gui.md).

## 5. Data flow

```mermaid
flowchart LR
    A[WAV input] --> B[Audio I/O + preprocessing]
    B --> C[AudioBuffer]
    C --> D[Processing service]
    R[Registry + Factory] --> D
    N[Observed noise profile, optional] --> D
    D --> E[Denoiser.enhance]
    E --> F[EnhancementResult]
    F --> G[Visualization]
    F --> H[Playback / export]
    F --> I[Evaluation metrics/report]
    C --> I
    I --> K[GUI metrics / benchmark report]
    J[Aligned clean reference] --> I
```

Processing service không STFT mọi input trước khi dispatch. Mỗi denoiser tự chọn representation:

- STFT methods: waveform -> shared STFT -> gain/mask -> shared iSTFT -> waveform.
- Wavelet tương lai: waveform -> wavelet transform -> coefficient processing -> inverse transform -> waveform.

Spectrogram hiển thị được tính từ waveform bằng visualization utility, kể cả output Wavelet. Representation dùng để quan sát không ràng buộc representation của algorithm.

Shared preprocessing được thực hiện trước inference. Benchmark cases phải có clean/noisy đã căn chỉnh và cùng sample rate/length; runner không tự resample/crop/shift để che lỗi.

Data flow Evaluation đã triển khai sau M8: composition script đọc paired manifests/hash-checked clean/noisy -> tạo BenchmarkCase và denoiser instances/config snapshots -> runner copy noisy/observed profile -> timer quanh `enhance` -> validate output -> metrics với clean -> raw rows/aggregation. Optional callback giữ đúng measured output ngoài timer để reporting vẽ/nghe. Runner không import concrete methods/data/GUI; preview/reporting không đi ngược vào algorithms. Clean chỉ nằm ở nhánh metric, không truyền vào denoiser. Chi tiết files/commands hiện có và walkthrough cho thành viên 2 nằm trong [tutorial](evaluation_tutorial.md) và [handoff M8](m8_handoff.md).

M5 data flow riêng cho paired data: ZIP local read-only -> member inventory/group assignment -> selected raw sources/byte+audio hashes -> split audit -> crops/noise offsets -> common-gain controlled-SNR mixing -> paired FLOAT WAV/manifests -> readback/source regeneration. Không có data->GUI/methods/evaluation dependency. Clean/noise component chỉ ở data/training/reference checks, không đổi inference interface.

## 6. STFT và ML configuration

Điểm khởi đầu được duyệt:

| Tham số | Giá trị |
| --- | --- |
| Sample rate | 16,000 Hz |
| `n_fft`, `win_length` | 512 samples, 32 ms |
| `hop_length` | 128 samples, 8 ms |
| Window | Hann |
| Spectrum | One-sided, 257 frequency bins |

Configuration là tường minh, không phải global mutable state. M1 đã chốt periodic Hann (sym=False), one-sided magnitude scaling, phase_shift=0, không detrend, zero boundary extension, float64/complex128 analysis và float32 waveform output. Wrapper dùng SciPy `ShortTimeFFT` đã đối chiếu source 1.18.1 đang cài. Short signals pad bên phải đến win_length, inverse theo analysis_length rồi bỏ đúng phần thêm. STFTResult giữ original_length, analysis_length, config và axes/valid-frame mask. [Hướng dẫn M1](m1_audio_pipeline.md) ghi đầy đủ conventions/tests.

Checkpoint neural lưu STFT configuration, feature definition, learned normalization, model configuration và training provenance. Training/inference dùng cùng feature convention; không dùng hai STFT implementations khác nhau mà chưa đối chiếu.

M6 đã chốt: natural-log noisy magnitude floor=1e-7; training-only per-bin mean/std, std floor=1e-4; context t-2..t+2 (replicate biên trong cùng recording); MLP 1285->128->128->257, ReLU/Sigmoid, 214273 parameters. Target sqrt(P_clean/(P_clean+P_noise)), both-zero=0; mask MSE trên all shared-STFT frames gồm padding. Adam1e-3/batch256/CPU4threads/seed0, max10epochs/patience3/900s budget. Macro per-record validation MSE chọn checkpoint, test không dùng chọn model. Chi tiết adaptation/limitations tại [M6](m6_neural_masking.md).

Training flow M6: M5 paired train/validation hashes -> shared STFT/features/targets -> train-only stats -> context frame minibatches -> mask loss/backward/Adam -> validation -> immutable checkpoint. Inference chỉ noisy waveform -> saved STFT/features/stats -> MLP mask * noisy spectrum -> shared iSTFT. Không import Evaluation/GUI trong ML; model/normalization tái dùng, không có recording-adaptive state. Noise reference khác None bị từ chối. M7 registry factory gọi đúng adapter này trong GUI worker, không viết lại ML logic trong widgets.

## 7. Noise estimation

### Manual mode

Input là observed noise-only segment của recording hoặc bản ghi noise quan sát được. Interface nhận waveform, không nhận STFT PSD bắt buộc.

- Ghi provenance: nguồn audio và vùng thời gian chọn nếu có.
- Kiểm tra sample rate, độ dài, finite values và quy ước amplitude.
- Nếu cần resample, preprocessing làm tường minh; không normalize profile độc lập.
- STFT method chuyển profile thành average noise power spectrum theo cùng configuration/scaling với noisy input.
- Không gọi spectrum là PSD theo đơn vị power/Hz nếu scaling chưa đáp ứng định nghĩa đó.
- Profile lẫn speech hoặc có gain/điều kiện ghi khác input có thể làm ước lượng sai; không tự khẳng định profile sạch speech.

### Automatic mode

Baseline được chọn để triển khai và khảo sát tại M2: **low-energy-frame averaging**.

1. Xét các frame đầy đủ trong audio thật, không dùng frame sinh do boundary padding.
2. Tính windowed frame energy và chọn nhóm frame năng lượng thấp.
3. Lấy trung bình power spectrum của nhóm đó.

M2 đã chốt: tỷ lệ mặc định 20%, chọn ceil(0.2 × K), configurable; cần >=5 frame đầy đủ mặc định. Xếp hạng theo windowed energy tương ứng one-sided Parseval weights, stable tie-breaking theo frame xuất hiện trước. Không tune bằng final test set.

Giả định: recording có một số frame noise-dominant; noise tương đối stationary; speech thường có năng lượng cao hơn noise-dominant intervals.

Giới hạn: speech nhỏ vẫn có thể bị chọn; conditioning theo năng lượng tạo selection bias; estimator không được tuyên bố là không chệch. Noise thay đổi nhanh hoặc speech liên tục có thể làm ước lượng kém. Không xem frame được chọn là noise-only ground truth.

Không đủ dữ liệu hợp lệ cho automatic và input khác 0 thì báo lý do và yêu cầu manual profile, không âm thầm dùng clean/noise ground truth. Manual cần >=1 frame đầy đủ, dùng mọi frame đầy đủ của profile. Audio toàn 0 trả zero copy với status skipped_silent_input; profile nếu được cung cấp vẫn được validate trước. Default 512/128 cần ít nhất 1024 noisy samples cho 5 frames và 512 profile samples cho 1 frame. Minimum này không bảo đảm chất lượng estimate; frames chồng lấn không độc lập.

Benchmark mặc định dùng automatic mode. Manual comparison là experiment riêng, cùng observed profile cho hai DSP methods và có provenance. Không lấy noise component từ mixture generator làm profile của inference thông thường.

### Spectral Subtraction đã triển khai tại M2

Source: [methods/spectral_subtraction.py](../src/speech_enhancement/methods/spectral_subtraction.py). Config defaults alpha=1.0, beta=0.02. P_out=max(P_noisy-alpha*P_noise, beta*P_noisy); amplitude gain=sqrt(P_out/P_noisy), gain=0 ở zero-power bins. Floor tham chiếu noisy **power**, không phải magnitude hoặc noise power. Nhân gain thực không âm vào noisy complex spectrum rồi iSTFT với metadata M1. Không normalize/clip/shift waveform.

Mỗi enhance tự estimate noise, không giữ noise state giữa recordings. Result ghi config/mode/frame counts/indices/warnings; không tự đo processing time. Noisy/profile phải cùng rate và đúng configured rate, caller preprocessing tường minh trước enhance. Chi tiết derivation, giới hạn musical noise, code có comments và verified failure example tại [M2](m2_spectral_subtraction.md).

### Wiener đã triển khai tại M3

Source: [methods/wiener.py](../src/speech_enhancement/methods/wiener.py). P_speech_hat=max(P_noisy-P_noise_hat,0); G_raw=P_speech_hat/(P_speech_hat+P_noise_hat). Gain là amplitude gain, không lấy sqrt thêm. Với noisy power dương, G=max(G_raw,gain_floor); zero-power bins dùng G=0 và tránh 0/0. Default gain_floor=sqrt(0.02), tương đương amplitude floor của M2. Không temporal smoothing trong baseline.

Wiener tái sử dụng noise estimator/STFT M1/M2, có cùng minimum-frame/silence/sample-rate policy và waveform contract. Không import Spectral Subtraction hoặc dùng clean/ground-truth noise. Đây là practical estimated-power approximation, không claim true-PSD Wiener optimality. Power giữ cùng convention M2, không tự gọi là calibrated PSD/Hz. [Hướng dẫn M3](m3_wiener.md) có derivation và verified tests.

## 8. Evaluation và ranh giới ground truth

Chi tiết normative tại [team handoff](team_handoff.md). Evaluation bắt đầu với synthetic signals và Identity/mock denoisers.

- Runner nhận clean để tính metrics nhưng chỉ truyền noisy và optional observed profile vào `enhance()`.
- Ground-truth noise chỉ tồn tại trong synthetic fixture/reference checks, không có field riêng trong benchmark input.
- Shared timing helper đo cùng boundary cho GUI và benchmark.
- Model setup/checkpoint load tách khỏi per-recording enhancement time; record riêng khi cần.
- Không viết algorithm-specific metric branches.
- Báo cáo failures và undefined metrics; không bỏ mẫu âm thầm.

Tại M3 đã có common contract tests/demo nhưng runner/metrics/timing còn pending; demo lúc đó không thay benchmark. Đợt sau M8 ngày 2026-12-13 đã triển khai framework và ghép gate này bằng tests/benchmark thực tế, xem mục 12 và report.

## 9. Dataset và reproducibility

Dataset M5: [Microsoft MS-SNSD](https://github.com/microsoft/MS-SNSD), dùng `MS-SNSD-master.zip` chủ dự án đã tải. Không network download/execute upstream code. Inventory thật có clean_train=23075, clean_test=1100, noise_train=128, noise_test=51; README có tên thư mục không khớp archive.

[README: dataset licenses](https://github.com/microsoft/MS-SNSD#dataset-licenses) phân biệt terms dữ liệu theo nguồn với [MIT code license](https://github.com/microsoft/MS-SNSD/blob/master/LICENSE). M5 lưu README evidence và per-file hashes/paths, nhưng archive thiếu file-level original-source/license mapping; manifest giữ unresolved, không tự gán CC0/MIT cho audio hoặc claim redistribution clearance.

M5 đã chạy smoke 18 mixtures rồi pilot 300 mixtures từ 342 clean sources (~30,2 phút) và 6 noise files, lấy 78,16 MiB audio nguồn. Dùng custom split từ upstream training, giữ upstream test ngoài pipeline. Clean group theo 58 filename prefixes p### (40/9/9), chưa xác minh identity; noise group theo category prefix, hai noise files khác category mỗi tập. Audit groups/member/path/byte+decoded hashes disjoint, không claim near-duplicate/original-recording identity verification. Chi tiết config/seed/SNR/headroom/mixing adaptation và evidence tại [M5](m5_dataset.md).

- Split trước segmentation/overlapping frames; ưu tiên speaker-disjoint khi xác minh được speaker IDs.
- Nếu chỉ xác minh recording-disjoint, giới hạn claim tương ứng.
- Không chia các đoạn của cùng noise recording sang các tập khác nhau khi claim independent-noise evaluation.
- Mixing theo controlled SNR; nếu áp dụng headroom gain thì cùng gain cho clean, scaled noise và noisy để giữ quan hệ additive/SNR.
- Không clip hoặc normalize từng thành phần độc lập. Reject/handle nguồn năng lượng zero bằng policy rõ ràng.
- Fit normalization trên train; model selection trên validation; final test giữ riêng.
- Ghi manifest IDs/hashes, nguồn/terms, seeds, preprocessing, cấu hình và environment versions.

## 10. Environment decision và bằng chứng M0

Kiểm tra chỉ đọc trong phiên M0:

| Quan sát                                                   | Trạng thái                                                                                         |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Git repository, chưa có commit/source trước M0             | Đã kiểm tra                                                                                        |
| `/usr/bin/python3` trỏ tới `python3.14`                    | Đã kiểm tra symlink; doc checks cuối M0 chạy bằng Python 3.14.4; chưa xác minh đầy đủ ABI/platform |
| Python 3.12/3.13 trong PATH                                | Không tìm thấy khi khảo sát                                                                        |
| NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.0.2 | Đã đọc metadata; chưa import-test                                                                  |

Đối chiếu release metadata ngày 2026-11-29:

- [PyTorch 2.15.0 files](https://pypi.org/project/torch/2.15.0/#files): CPython 3.14 Linux x86-64 wheel, glibc >=2.28. Đây chưa phải quyết định wheel/backend để cài.
- [PySide6 6.12.0](https://pypi.org/project/PySide6/6.12.0/): Python >=3.10,<3.16 và Linux x86-64 stable-ABI wheel. Các thành phần Qt và platform/backend vẫn cần runtime tests.
- [NumPy](https://pypi.org/project/numpy/#files), [SciPy](https://pypi.org/project/scipy/#files), [Matplotlib](https://pypi.org/project/matplotlib/#files): có CPython 3.14 Linux wheels.
- [SoundFile](https://pypi.org/project/soundfile/): Python >=3.10; kiểm tra cả [CFFI](https://pypi.org/project/cffi/#files) và libsndfile.
- [PyQtGraph](https://pypi.org/project/pyqtgraph/), [pytest](https://pypi.org/project/pytest/): Python >=3.10 theo metadata đã xem.

Đây là khảo sát ban đầu, chưa phải stack đã verified. Quyết định môi trường được cập nhật ngày 2026-11-30: dùng Anaconda/Conda hiện có, tạo environment riêng với Python 3.12 thay cho phương án `.venv`. Target metadata `>=3.12,<3.15` không thay cho compatibility matrix.

Kiểm tra thực sự đã chạy để hoàn tất tài liệu M0: Python 3.14.4 với standard library đọc sáu tệp UTF-8, parse TOML bằng `tomllib`, kiểm tra dependency groups, tám local Markdown file links, code fences và tổng roadmap 19 ngày. Đã kiểm tra Git ignore behavior bằng `git check-ignore`. Không chạy third-party imports, resolver, cài đặt, DSP/ML/GUI hoặc test suite. Chưa kiểm tra Markdown rendering/anchors bằng renderer.

### Conda setup đã thực hiện ngày 2026-11-30

Phạm vi được chủ dự án duyệt riêng: kiểm tra Conda/compatibility, tạo environment mới, cài bộ thư viện ban đầu, kiểm tra imports/versions và cập nhật tài liệu; chưa source M1, GUI hoặc ML.

| Thành phần | Kết quả thực tế |
| --- | --- |
| Conda | 26.5.3; bản Anaconda đã có tại `/home/anh-kiet-nguyen/anaconda3` |
| Environment | `/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement` |
| Runtime | Python 3.12.16, `cpython-312-x86_64-linux-gnu` |
| Platform | Linux x86-64, glibc 2.43 |
| Nguồn packages | `conda-forge`, không dùng default channels cho transaction này |
| Direct dependencies | NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0, pytest 9.2.0, Matplotlib 3.11.2, pip 26.2.2 |
| Native audio library | libsndfile 1.2.2 |

Đã chạy thành công:

1. `conda --version`, `conda info --json` và inspection các environments có sẵn.
2. `conda env create`: dry-run giải quyết được bộ dependencies trước khi cài; sau đó tạo tại prefix riêng với `--no-default-packages` và versions đã pin.
3. Activation từ shell và kiểm tra `sys.executable`/`sys.prefix` trỏ đúng environment mới.
4. Imports NumPy/SciPy/SoundFile/pytest/Matplotlib; kiểm tra tất cả direct imports đến từ prefix mới, không từ system/user packages.
5. Imports SciPy signal/linalg; kiểm tra sự tồn tại của `ShortTimeFFT`; SoundFile import được libsndfile và liệt kê WAV support; import Matplotlib pyplot với Agg backend.
6. `python -m pip --no-cache-dir check`: `No broken requirements found.` Đây là kiểm tra metadata dependencies, không phải algorithm validation.
7. So sánh hash package metadata/history trước/sau của base và hai environments có sẵn: không thay đổi.

Lần smoke check trong sandbox ban đầu phát thông báo Fontconfig không ghi được cache. Chạy lại ngoài sandbox bằng quyền được duyệt đã hoàn tất không còn thông báo đó. Pip cache warning trong sandbox được xử lý bằng việc chạy metadata check với `--no-cache-dir`; không cần cache cho phép kiểm tra này.

Reproducibility artifacts:

- [environment.yml](../environment.yml): pin direct versions; `pysoundfile` là tên Conda package cho import `soundfile`, `matplotlib-base` cung cấp Matplotlib. Manifest vẫn cần solver khi tạo lại.
- [environment-linux-64.explicit.txt](../environment-linux-64.explicit.txt): 109 packages với exact builds, public URLs và MD5 từ `conda list --explicit --md5`; dành cho Linux x86-64 phù hợp, không phải lock đa nền tảng.

PyTorch/PySide6 chỉ đối chiếu compatibility ở mức phát hành: [PyTorch 2.15.0](https://pypi.org/project/torch/2.15.0/#files) có CPython 3.12 Linux x86-64 wheel yêu cầu glibc >=2.28; [PySide6 6.12.0](https://pypi.org/project/PySide6/6.12.0/) hỗ trợ Python >=3.10,<3.16 và có Linux stable-ABI wheel yêu cầu glibc >=2.34 trên x86-64. Runtime/platform mới phù hợp các metadata này. Chưa giải quyết/cài toàn bộ GUI/ML dependency groups, chưa runtime-test chúng; không xem đây là chứng nhận compatibility end-to-end.

Ở bước setup Conda chưa chạy WAV round-trip, STFT reconstruction, unit tests, GUI/playback hoặc model forward/backward. M1 sau đó chạy WAV/STFT/resampling/visualization/CLI tests; M4 thêm GUI/playback checks theo approvals riêng. Model forward/backward vẫn chưa thực hiện.

Code vẫn nằm trong repository, tách khỏi Conda environment. Không sửa Python hệ thống hoặc shell startup files, không cài vào base. [README](../README.md) có lệnh activation đã kiểm tra. Quản lý environments theo [Conda documentation](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html).

Khi thêm GUI/ML: kiểm tra resolver/platform và nguồn packages trước, rồi smoke-test nhóm mới và cập nhật manifests/spec. Chỉ dùng pip trong đúng environment nếu thực sự cần; ghi lại yêu cầu và tránh chạy Conda thay đổi chồng lên một môi trường đã trộn pip mà không có kế hoạch tái tạo. Không build toolchains nặng hoặc cài system packages như fallback âm thầm. Thay đổi lớn cần approval mới.

### M4 GUI overlay — 2026-12-10

Đã resolver/install/runtime-test PySide6-Essentials, PySide6-Addons và shiboken6 6.12.0 dưới dạng pip wheels trong speech-enhancement env. Import namespace PySide6, Qt version 6.12.0. Không cài gói tổng kéo WebEngine/PDF, PyQtGraph hoặc PyTorch. Core 109 Conda packages/explicit spec vẫn khớp; [GUI Linux wheel lock](../requirements-gui-linux-64.txt) bổ sung ba SHA-256 hashes ngoài Conda lock.

QtAgg draw, offscreen tests, native Wayland workflow/export và actual playback state/position đã chạy. Không xem metadata là runtime proof hoặc playback state là subjective listening. Các font/lifecycle failures, fixes/reruns và residual Wayland diagnostics ghi tại [M4](m4_gui.md#3-design-decisions). Chưa tái tạo GUI env trên máy khác.

## 11. Rủi ro và verification gates

M1 đã chạy **99 tests pass**, gồm reconstruction trong tolerance 1e-6 trên fixtures biên độ <=1, input immutability, WAV FLOAT/no-overwrite, resampling anti-alias, axes/scaling và CLI. Demo 2 s seed=0 cho shape (257,253), 32000 samples trước/sau và max/RMS error 0.0 sau cast float32. Đã xem PNG thực tế. Không suy ra chất lượng denoising từ round-trip này. [Verification M1](m1_audio_pipeline.md#5-verification--kết-quả-thực-tế).

M2: **162 passed in 11.43s** cho full suite với -W error (99 M1 + 63 M2). Đã kiểm tra hand-calculated power/gain, frame selection/energy weights, short/silent inputs, immutability, rate/length, recording independence, common scaling và failure trên continuous tone. Hai synthetic demos auto/manual đã chạy và xuất artifacts; đã xem PNG. pip check pass, 109 Conda packages vẫn khớp explicit spec. Chưa speech dataset/listening/quality benchmark. [Verification M2](m2_spectral_subtraction.md#5-verification--kết-quả-thực-tế).

M3: **224 passed in 19.27s**, gồm 162 cũ + 62 cases mới. Trong development chỉ chạy hai targeted suites M3; một full regression cuối mốc pass với -W error/PYTHONWARNINGS=error. Hand-calculated Wiener gain, scalar theoretical MSE, numerical extremes, common waveform contract và CLI đã kiểm tra; hai standalone demos auto/manual đã chạy. SHA-256 của core/audio/STFT/noise estimator/Spectral Subtraction không đổi; 109 Conda packages khớp lock. Runner integration, speech quality/listening và GUI vẫn chưa được kiểm chứng. [Verification M3](m3_wiener.md#5-verification--kết-quả-thực-tế).

| Rủi ro                                   | Gate kiểm chứng                                                         |
| ---------------------------------------- | ----------------------------------------------------------------------- |
| Sai STFT biên/độ dài                     | Round-trip, impulse, silence, short signals, odd lengths tại M1         |
| Sai noise estimate                       | Manual/automatic synthetic cases và failure cases tại M2/M3             |
| Leakage                                  | Split/provenance audit trước feature extraction tại M5                  |
| Sai model shapes hoặc feature convention | Shape/target/inference tests tại M6                                     |
| GUI đơ hoặc backend audio lỗi            | Worker lifecycle và interactive tests tại M4                            |
| Benchmark lệch scaling/timing            | Metric/fake-clock/contract tests khi ghép Evaluation sau handoff         |
| ML kéo dài tiến độ                       | GUI functionality gate M4; Evaluation gate riêng; giới hạn training    |

M4: **259 passed in 40.42s** (224 cũ +35 M4), -W error/PYTHONWARNINGS=error. Registry/schema, service/ownership/output validation, preview averaging, GUI state/errors/no-overwrite, responsiveness/deferred close và non-STFT mock đã kiểm tra. Native Wayland/export thành công, actual PlayingState/position=128 ms. Core engine M1–M3 hashes và 109 Conda packages không đổi. Chưa Evaluation/quality benchmark; [verification/limitations M4](m4_gui.md#5-verification--thực-chạy).

M5: **320 passed in 41.52s**, full regression một lần sau source hoàn tất (259 cũ +61 M5). Smoke 18/pilot 300 cases pass readback/source regeneration/SNR/split/hash checks; ZIP/core hashes/109 Conda packages không đổi. Đây là ledger cuối M5; sau đó M6 được duyệt và triển khai.

M6: **360 passed in 54.64s**, full regression một lần (320 cũ +40 M6). CPU Torch2.15.0+cpu/NumPy bridge/forward/backward/checkpoint passed. Smoke1epoch; pilot5epochs/earlystop, bestepoch2/validation mask MSE=0.12392397162674654, reload khớp. Neural inference trên validation WAV đã export; chưa test speech quality/listening/latency hoặc neural GUI. 109 Conda builds/existing Python package versions, 35 baseline file hashes và 1314 M5 WAV hashes không đổi. Xem [M6](m6_neural_masking.md) và [roadmap](roadmap.md); Evaluation gates M3/M4/full comparison vẫn chờ.

M7 GUI: **383 passed in 79.21s**, full regression một lần (360 cũ +23 M7). Ba lazy factories/file-folder metadata, missing optional Torch và checkpoint errors, stale-output/session parameters, worker factory/close và all-method GUI smoke đã kiểm tra. Native Wayland có ba exports/plots trên cùng noisy WAV 64.000 mẫu; neural backend PlayingState/position 128 ms. Chỉ registry/GUI parameters/window đổi trong 54 baseline files, 51 files khác và 40 package versions giữ nguyên; không training/dependencies mới. [M7](m7_neural_gui.md) ghi actual scope; full benchmark vẫn pending.

## 12. Evaluation integration — 2026-12-13

GUI gọi `enhance_audio_with_timing` giữ timer ngoài copies/setup/metrics; API cũ `enhance_audio` vẫn trả EnhancementResult để compatibility. `load_reference_for_studio` chuẩn bị clean bằng cùng mono/resampling utility với input GUI, rồi từ chối length mismatch còn lại bằng lỗi có thông số cụ thể. GUI công bố format trước/sau; không crop/pad/shift hoặc normalize biên độ. Đúng rate/length không tự chứng minh semantic alignment. Benchmark loader native mono/16 kHz/hash policy giữ nguyên; xem [clean-reference fix](clean_reference_loading.md). Clean chỉ vào `evaluation.metrics.evaluate_enhancement` sau inference; không có field clean trong Denoiser. Mở recording mới xóa clean/profile, đổi config xóa output/time/metrics; đổi/bỏ reference không rerun denoiser.

`evaluation.runner` giữ schema/statuses/config snapshots/output waveform hashes và failures. Composition ở `examples/evaluate_m5.py` tạo concrete methods, đọc cặp/hash manifests, lưu outputs run 0 và metadata. Reporting/preview/charts chạy ngoài timer, dùng case-first aggregation và common complete cases. Noisy copy là baseline quality, bị loại khỏi denoise-speed comparison. Không thay core contract v0.1 hoặc nội bộ algorithms.

Source/model/data/config environment nguyên trạng được đối chiếu bằng baseline hashes. Chi tiết commands, 444 tests, GUI offscreen smoke và benchmark/audit tại [handoff cập nhật](m8_handoff.md#9-cập-nhật-evaluation-sau-m8--2026-12-13). Không suy rộng quality hoặc real-time từ RTF; [report](evaluation_results.md) ghi limitations.
