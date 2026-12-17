# Team handoff — shared interfaces và Evaluation

Specification gốc: 2026-11-29. Contract: **v0.1**.

**Cập nhật 2026-12-13:** sau approval mới, coding assistant đã triển khai Evaluation và GUI integration theo specification này. Full suite **444 passed**, final test **900/900 OK**, audit 180 WAVs/900 rows. Thành viên 2 hiện nhận source/evidence để hiểu, kiểm chứng và thuyết trình; không còn chờ tự implement từ đầu. Đọc [results](evaluation_results.md), [presenter guide](evaluation_presenter_guide.md), [speaker notes](evaluation_presentation.md) và [GPT tutor prompt](evaluation_gpt_tutor_prompt.md). Các đoạn cập nhật theo ngày M1–M8 dưới đây là **lịch sử tại từng mốc**, không phải trạng thái hiện tại.

Cập nhật 2026-11-30: shared core đã được implement/kiểm thử ở M1. Evaluation metrics/runner/mocks vẫn thuộc công việc thành viên 2, chưa được triển khai trong source hiện tại.

Cập nhật 2026-12-10: M2 đã có SpectralSubtractionDenoiser và shared noise estimator, contract v0.1 không đổi. Thành viên 2 có thể dùng instance thật ngoài Identity/mocks; Wiener chưa có. [Hướng dẫn M2](m2_spectral_subtraction.md) ghi minimum-frame/zero-input policies và verified tests. Evaluation Framework vẫn chưa được implement trong repo.

Cập nhật tiếp tại M3, 2026-12-10: cả SpectralSubtractionDenoiser và WienerDenoiser đã có source/tests. Full suite 224 passed; common call loop đã kiểm tra. **Evaluation runner/metrics/timing helper vẫn chưa có source; tiêu chí tích hợp runner thật còn pending.** Không xem demo M3 là benchmark results. [Hướng dẫn M3](m3_wiener.md).

Quyết định được duyệt trước M4: chủ dự án hoàn thiện engine/GUI/ML rồi bàn giao Evaluation sau. M4 đã có registry, service/preview, GUI background/playback/plots/export; full suite 259 passed và native Wayland/audio backend smoke. Các specifications Evaluation bên dưới giữ nguyên. Metric/timing/benchmark source vẫn chưa có; GUI không viết thay phần này. Training validation/data audit vẫn cần làm trong M5/M6.

Cập nhật M5 — 2026-12-11: đã có data pipeline từ ZIP local, source/mixing manifests, custom split audit và paired FLOAT WAV (18-case smoke/300-case pilot). Chưa training và chưa Evaluation. Xem [M5](m5_dataset.md) và [snapshot pilot manifests](../manifests/m5_pilot/) để dùng paired data sau khi framework sẵn sàng; speaker/original-noise identities và file-level license mapping chưa được xác minh.

Cập nhật M6 — 2026-12-11: đã có trained tiny MLP checkpoint và NeuralSpectralMaskDenoiser standalone. Full suite 360 passed; pilot best epoch 2/validation mask MSE 0.123924; chưa test quality/timing/neural GUI. [Hướng dẫn M6](m6_neural_masking.md)/[training snapshot](../manifests/m6_pilot/) ghi trained config/provenance, không đưa test scores vào model selection. Các interfaces Evaluation bên dưới vẫn là specification chưa implement.

Cập nhật phần GUI M7 — 2026-12-11: ba methods đã có lazy registry factories và dùng chung GUI workflow. Full suite 383 passed/native Wayland exports+neural playback backend pass; chưa Evaluation/full benchmark hoặc listening-quality comparison. [Hướng dẫn M7](m7_neural_gui.md) ghi metadata/folder picker/capability và errors. Nhiệm vụ metrics/runner/timing của thành viên 2 giữ nguyên, không được xem là đã hoàn thành nhờ GUI.

## 1. Ownership và điểm bắt đầu

**Bàn giao M8 — 2026-12-11:** [tutorial Evaluation](evaluation_tutorial.md) giải thích từng bước và cung cấp reference code/tests để thành viên 2 tự implement. [M8 handoff](m8_handoff.md) hướng dẫn môi trường/data/checkpoint; [demo/interview](demo_and_interview.md) phân biệt implementation với quality evidence. Reference snippets đã được kiểm tra trong temporary workspace; production `evaluation/` và `processing/timing.py` vẫn chưa có, không đổi ownership.

| Phạm vi | Người chịu trách nhiệm | Reviewer/integration |
| --- | --- | --- |
| `core.contracts` và shared contract tests | Thành viên 1 | Thành viên 2 review |
| Audio, transforms, noise estimation, DSP methods | Thành viên 1 | Thành viên 2 review evaluation boundary |
| Registry và parameter metadata | Thành viên 1 | Thành viên 2 dùng IDs/config snapshots |
| Dataset và ML/training/inference adapter | Thành viên 1 | Thành viên 2 audit evaluation cases |
| `evaluation.metrics`, runner, reporting | Thành viên 2 | Thành viên 1 review/integrate |
| Shared timing helper trong `processing` | Thành viên 2 | Thành viên 1 review/integrate |
| Synthetic fixtures, mock denoisers, evaluation tests | Thành viên 2 | Thành viên 1 review scientific assumptions |
| Processing service, GUI, integration | Thành viên 1 | Thành viên 2 hỗ trợ metrics/timing |

Thành viên 1 đã tạo minimal core types/protocol tại M1. Thành viên 2 có thể triển khai metric functions theo spec và dùng shared core để hoàn thiện runner với mocks, trong phạm vi thực thi được duyệt. Không cần đợi DSP algorithms.

Không sao chép `AudioBuffer` thành một class khác bên Evaluation. Thay đổi contract gây mất tương thích phải review chung, cập nhật version/spec và shared tests.

### Gọi instance thật sau M2

```python
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig,
    SpectralSubtractionDenoiser,
)

configuration = SpectralSubtractionConfig(alpha=1.0, beta=0.02)
denoiser = SpectralSubtractionDenoiser(configuration)
configuration_snapshot = configuration.to_dict()
# Trong runner: chỉ truyền case.noisy và optional observed profile.
# result = denoiser.enhance(case.noisy, noise_reference=case.noise_reference)
```

method_id là `spectral_subtraction`. Runner vẫn nhận instance theo Denoiser contract, không import concrete method; đoạn khởi tạo này thuộc composition layer (nơi ghép các modules để chạy). Snapshot do caller lưu ngoài result. Diagnostics cũng ghi config/mode/frame counts/warnings để truy vết, không chứa tự đo elapsed time.

Automatic cần >=5 frames đầy đủ ở config mặc định, trừ digital silence được shortcut. Case ngắn khác 0 phải thành failure row rõ ràng hoặc được chuẩn bị manual profile hợp lệ theo protocol, không âm thầm crop/pad để che precondition. Manual profile cần >=1 complete frame và matching rate/amplitude. Cùng observed profile cho comparison; clean chỉ đi vào metric functions.

### Hai DSP instances sẵn sàng sau phần Engine M3

```python
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig,
    SpectralSubtractionDenoiser,
)
from speech_enhancement.methods.wiener import WienerConfig, WienerDenoiser

subtraction_config = SpectralSubtractionConfig()
wiener_config = WienerConfig()
denoisers = {
    "spectral_subtraction": SpectralSubtractionDenoiser(subtraction_config),
    "wiener": WienerDenoiser(wiener_config),
}
method_configs = {
    "spectral_subtraction": subtraction_config.to_dict(),
    "wiener": wiener_config.to_dict(),
}
# Khi runner thật có mặt, composition layer truyền hai mappings này vào nó.
# Runner vẫn chỉ gọi enhance(case.noisy, noise_reference=case.noise_reference).
```

Defaults cùng STFT/noise config; Wiener gain_floor=sqrt(0.02), tương đương amplitude floor của subtraction beta=0.02. Khi đổi common floor f, caller dùng beta=f² cho subtraction và gain_floor=f cho Wiener. Subtraction alpha=1 trong demo M3. Mỗi snapshot ghi riêng và không suy ra configs từ method internals.

[Common contract tests M3](../tests/test_dsp_contracts.py) đã chạy hai implementations bằng cùng logic và đối chiếu frame selection, output invariants, nonmutation và error policies. Chúng chưa kiểm tra BenchmarkRow, metric statuses, fake-clock timing hoặc aggregation. Khi Evaluation có mặt, tiếp tục integration checklist mục 7 trên cùng cases; không thêm algorithm-specific branches vào runner.

### Điểm ghép sau M4

GUI hiện đi qua [processing/service.py](../src/speech_enhancement/processing/service.py), không import Evaluation. Service bảo vệ input/private copies, validate output và gọi waveform enhance. Timing helper tương lai vẫn đo chính enhance, không gộp private copies, I/O, preview/render/playback vào elapsed time. `processing/__init__.py` nhẹ để import helper không kéo service/registry/Qt.

Composition có thể dùng [registry.py](../src/speech_enhancement/registry.py) để tạo instances; runner chỉ nhận mapping Denoiser như spec. Registry resolved parameters là user knobs; benchmark cần lưu đủ fixed STFT/noise conventions (có thể dùng explicit config.to_dict như ví dụ M3), không suy rằng knobs là toàn bộ experiment config. Result diagnostics cũng giữ actual configuration.

Khi bàn giao: giữ nguyên metric/BenchmarkCase/Row/timing specifications, chạy synthetic/mocks rồi cùng cases với hai DSP instances/neural adapter sau này. Full benchmark, GUI metric/timing integration và P0 Evaluation acceptance vẫn pending; không cần sửa thuật toán để ghép framework.

## 2. Shared contract

Normative fields và invariants nằm ở [architecture, mục 2](architecture.md#2-contract-v01). Tóm tắt:

Source dùng chung: [core/contracts.py](../src/speech_enhancement/core/contracts.py). Import trực tiếp từ `speech_enhancement.core.contracts`; không tạo lại class riêng bên Evaluation. Package root/core chỉ nạp NumPy và standard library. Fixtures tạo AudioBuffer cần float32; metric calculations chuyển sang float64 khi tính sai số/năng lượng.

| Interface | Fields/signature |
| --- | --- |
| `AudioBuffer` | `samples: NDArray[np.float32]`, `sample_rate: int` |
| `EnhancementResult` | `audio: AudioBuffer`, `method_id: str`, `diagnostics: Mapping[str, object]` |
| `Denoiser` | `enhance(audio, *, noise_reference=None) -> EnhancementResult` |

Audio: finite, nonempty, mono `(N,)`. Denoiser không mutate inputs, giữ length/sample rate/alignment; không peak-normalize ngầm. Model/noise transient state không đi từ recording trước sang recording sau.

Algorithm configuration nằm ở constructor/factory. Result không tự báo elapsed time; runner lưu cấu hình và đo thời gian bên ngoài.

## 3. Evaluation interfaces

### BenchmarkCase

| Field | Kiểu/ý nghĩa |
| --- | --- |
| `case_id` | Nonempty unique string |
| `noisy` | AudioBuffer, input inference |
| `clean` | AudioBuffer, reference metrics |
| `noise_reference` | Optional AudioBuffer, mặc định None; observed manual profile |
| `metadata` | JSON-compatible mapping: seed, nguồn, noise type, requested SNR, provenance/split IDs khi có |

Clean/noisy phải có cùng sample rate, length và alignment trước khi vào runner. Không tự fix mismatch bằng resampling/cropping/shift trong Evaluation.

Không có ground-truth noise waveform trong schema. Manual profile cần nguồn rõ ràng; không phải component `v` do synthetic mixture generator giữ lại.

### Nối paired data M5 vào BenchmarkCase khi triển khai Evaluation

1. Verify dataset root bằng CLI M5. Chọn một dataset/config đã freeze; không ghép smoke và pilot vì chúng chia sẻ nguồn.
2. Đọc `mixtures.jsonl`; final comparison chỉ dùng rows `split=test` sau khi chốt test protocol. Training/model selection lần lượt dùng train/validation, không nhìn test scores để chọn model.
3. Load `noisy_path` và `clean_path` từ cùng row, tính relative từ dataset root. Giữ nguyên samples/rate/length/scaling. Dùng `case_id`, `dataset_id`, source IDs/offsets/requested SNR và hashes làm provenance.
4. Tạo BenchmarkCase với noisy/clean; **noise_reference=None** cho automatic DSP baseline. `noise_path` là component ground truth, không phải observed noise profile. Manual profile cần một protocol quan sát độc lập khác; M5 chưa tạo profile đó.
5. Composition layer đưa cả hai DSP instances vào runner; M6/M7 bổ sung neural instance. Runner không phân nhánh theo tên method và không import data/mixer để thay metric riêng.

`data.mixing.component_snr_db` kiểm tra mixer bằng các components đã biết; không thay Evaluation SNR(clean, enhanced), SNR improvement, timing hoặc benchmark aggregation. Synthetic metric tests của thành viên 2 vẫn phải độc lập, không lấy kết quả cùng implementation làm oracle.

Paths trong `manifests/m5_pilot/` là metadata snapshots; audio vẫn nằm trong dataset root local. Bạn thứ hai cần archive tương ứng và tái tạo bằng config/CLI hoặc nhận dữ liệu theo terms phù hợp. Không đưa ZIP/raw/pairs lên Git.

### Nối neural Engine M6 khi runner sẵn sàng

Composition layer tạo `NeuralSpectralMaskDenoiser(checkpoint_dir, frame_batch_size=512)` từ [methods/neural.py](../src/speech_enhancement/methods/neural.py); method_id là `neural_spectral_masking`. Truyền instance vào cùng mapping denoisers của runner, không sửa metric logic. Selected local checkpoint là `artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002`; metadata snapshots không chứa weights.

Common benchmark cả ba methods dùng `noise_reference=None`; DSP chạy automatic mode. Neural chỉ nhận noisy waveform và báo lỗi nếu nhận profile. Manual-profile DSP experiments cần protocol riêng khi ghép Evaluation; M6 không đổi runner schema hoặc gửi component ground-truth noise vào inference.

Checkpoint config snapshot gồm weights hash, schema, feature/STFT/normalization/model conventions và training provenance. Setup/checkpoint load nằm ngoài enhancement timing; ghi Torch threads/frame batch/device ở experiment config. Training wall time trong M6 report là ngân sách huấn luyện, không thay elapsed_seconds của benchmark runner. M6 validation mask MSE cũng không thay waveform SNR/improvement hoặc listening comparison.

Sau M7, composition layer cũng có thể tạo instance bằng `builtin_methods()["neural_spectral_masking"].build({"checkpoint": checkpoint_dir})`; factory mặc định Studio 16 kHz, frame batch 512 và `supports_noise_reference=False`. Catalog lookup không import Torch; build/load có thể raise lỗi dependency/checkpoint. Runner vẫn nhận instances đã setup; không đưa factory/model load vào timed enhancement call hoặc thêm method-ID branches vào metrics.

### Runner signature hiện có

```python
def run_benchmark(
    cases: Sequence[BenchmarkCase],
    denoisers: Mapping[str, Denoiser],
    *,
    method_configs: Mapping[str, Mapping[str, object]],
    warmup_runs: int = 0,
    measured_runs: int = 1,
    on_result: Callable[[BenchmarkCase, str, int, EnhancementResult], None] | None = None,
) -> list[BenchmarkRow]:
    ...
```

Implementation hiện có tại [runner.py](../src/speech_enhancement/evaluation/runner.py). Import concrete algorithms/registry không nằm trong runner. Application/script tạo instances từ registry/factory rồi truyền vào.

M8 bổ sung optional `on_result` để caller giữ output của chính measured call cho plots/listening. Callback nhận case/method ID/run index/result sau validation/metrics, ngoài timer; không gọi inference thêm để tạo hình rồi gán cho row cũ. Callback/artifact failure phải được báo và không được giả thành lỗi chất lượng của denoiser. Không thay contract v0.1; `Callable` thuộc `collections.abc`.

`method_configs` keys phải khớp denoiser IDs và chứa snapshot có thể serialize. Kết quả phải mang đúng method ID. Warm-up/repeats được validate, lưu trong run metadata; mặc định 0/1 phục vụ smoke tests, chưa phải cấu hình performance study cuối cùng.

Mỗi measured run tạo một row cho `(case_id, method_id, run_index)`. Metrics từ output của chính lượt đó; không trộn output các lượt. Warm-up không đưa vào measured rows. Aggregation xử lý ở reporting layer.

### BenchmarkRow

| Field/group | Nội dung |
| --- | --- |
| Identity | case_id, method_id, run_index |
| Reproducibility | config snapshot, case metadata; run-level environment/device/thread settings khi có |
| Audio | sample_rate, n_samples |
| Metrics | input_snr_db, output_snr_db, snr_improvement_db và metric statuses |
| Time | elapsed_seconds, hoặc None nếu không đo được do failure |
| Output traceability | output_waveform_sha256; đối chiếu với raw WAV run 0 |
| Execution status | ok, invalid_input, invalid_output hoặc error; error message/notes |

Không tạo con số timing/metric giả khi thất bại. Một failure phải xuất hiện trong báo cáo; không bị bỏ qua để làm đẹp mean score. Ghi thông báo đủ debug, không đưa secrets vào reports.

## 4. Metric specification

Với clean `s` và waveform `y`:

\[
\operatorname{SNR}(s,y)=10\log_{10}
\frac{\sum_n s[n]^2}{\sum_n(s[n]-y[n])^2}.
\]

- Input SNR: `SNR(clean, noisy)`.
- Output SNR: `SNR(clean, enhanced)`.
- SNR improvement: output minus input, khi cả hai hữu hạn.
- Mặc định full-recording waveform SNR; không SI-SNR, segmental SNR, active-speech masking hoặc DC removal.
- Chuyển operands sang float64 trước subtraction/squared-energy accumulation; không chỉ đổi dtype sau khi đã tính float32 error.
- Không normalize/gain-match/align riêng trong metric functions. Output residual bao gồm cả residual noise và speech distortion.

Edge policies:

| Điều kiện | Policy |
| --- | --- |
| Nonfinite/empty input, shape hoặc sample rate mismatch | Validation error |
| Clean energy bằng 0 | Undefined reference; value None kèm status |
| Clean energy >0 và error energy bằng 0 | Positive infinity; status riêng |
| SNR hữu hạn, kể cả số âm | Giá trị hợp lệ |
| Input/output SNR không hữu hạn | Improvement None kèm status; không tính inf-inf |

Không cộng epsilon tùy ý để biến silence/perfect reconstruction thành số hữu hạn. JSON dùng null + status cho giá trị không hữu hạn; không ghi JSON Infinity/NaN. Chưa xây framework metric plugins; các functions nhỏ và edge-status handling là đủ.

Reporting mặc định macro-average theo recording với finite metrics, kèm tổng số mẫu, số finite/undefined/failure. Với measured repeats, tổng hợp trong từng recording/method trước rồi mới macro-average để không tăng trọng số recording có nhiều lượt hơn. Báo riêng theo noise type/input SNR khi protocol có các nhóm đó. Không gộp tất cả waveform thành một recording dài hoặc âm thầm loại failures.

Khi failures làm tập cases giữa methods khác nhau, báo thêm common complete cases (đủ repeats thành công và finite metrics cho tất cả methods); không xếp hạng trực tiếp các unpaired means. Nhóm SNR dùng `requested_snr_db` trong metadata, không lấy exact measured float làm khóa. Noisy passthrough là baseline chất lượng; timing copy của nó không được xếp như denoising latency. Tutorial M8 cụ thể hóa aggregation/counts và giữ cả raw rows.

## 5. Shared timing policy

Helper hiện có trong [processing.timing](../src/speech_enhancement/processing/timing.py):

```python
def measure_enhancement(
    denoiser: Denoiser,
    audio: AudioBuffer,
    *,
    noise_reference: AudioBuffer | None = None,
) -> tuple[EnhancementResult, float]:
    ...
```

Dependencies của helper chỉ là core và standard library; không import processing service/registry. Thành viên 2 triển khai, thành viên 1 sử dụng cho GUI/service.

Boundary:

1. Validate input và chuẩn bị các bản input cần thiết ngoài khoảng đo; các methods nhận cùng dữ liệu chưa bị method khác sửa.
2. Đọc `time.perf_counter()` trước `enhance()`.
3. Gọi `enhance(audio, noise_reference=...)`.
4. Đọc counter ngay sau call; lấy hiệu theo seconds.
5. Validate output và tính metrics bên ngoài khoảng đo.

Đo bao gồm representation transform, noise estimation, filtering/model forward và reconstruction bên trong `enhance()`. Không bao gồm shared I/O/resampling, setup/load checkpoint, plots, file export hoặc metric calculations. Setup time có thể ghi riêng, không nhập nhằng với per-recording processing time.

[Python perf_counter documentation](https://docs.python.org/3.14/library/time.html#time.perf_counter): đo elapsed wall time bằng hiệu hai counter values. Đây không phải chỉ số CPU compute time thuần.

CPU là baseline timing ban đầu. GPU timing chỉ được báo khi đã có synchronization policy/adapter đúng; không tự dùng CPU wall-clock quanh asynchronous launch rồi xem đó là thời gian hoàn thành GPU.

Timing unit tests dùng fake clock/injected counter hoặc monkeypatch; không sleep để giả lập thời gian chính xác và không assert hardware-specific speed thresholds.

## 6. Synthetic signals và mocks

Synthetic fixture có thể tạo và giữ `(s, v, x=s+v)` với fixed seeds. Ground-truth noise `v` dùng để kiểm tra mixture/SNR reference calculation; không được chuyển vào inference call.

| Mock | Hành vi | Mục tiêu |
| --- | --- | --- |
| IdentityDenoiser | Trả bản sao waveform và method ID tương ứng | Runner baseline, delta SNR = 0 trong finite cases |
| GainDenoiser | Nhân waveform với fixed gain | Metric nhạy với scaling; không normalize ngầm |
| SilentDenoiser | Trả waveform zeros cùng shape | Output SNR = 0 dB khi clean khác 0 |
| WrongLengthDenoiser | Cố ý trả sai số mẫu | Invalid-output path |
| FailingDenoiser | Cố ý raise exception | Failure reporting và tiếp tục các cases/methods khác |
| Spy denoiser | Ghi nhận arguments | Chỉ noisy và optional observed profile đi qua inference boundary |

Mocks nằm trong shared test utilities, không coi là enhancement algorithms để đưa ra claim nghiên cứu. Không mock denoiser bằng cách cung cấp clean waveform làm output ngầm.

Acceptance behaviors dưới đây đã có tests production; actual commands/counts nằm ở [verification ledger](m8_handoff.md#9-cập-nhật-evaluation-sau-m8--2026-12-13):

| Test | Expected behavior theo toán học/contract |
| --- | --- |
| Noise energy = speech energy /4 | Input SNR = 10 log10(4), khoảng 6.0206 dB |
| Nhân noise amplitude lên 2 | Input SNR giảm khoảng 6.0206 dB |
| Identity với finite SNR | Output SNR bằng input; improvement 0 trong tolerance |
| Silent output, nonzero clean | Output SNR = 0 dB |
| Output bằng clean | Positive-infinity status |
| Zero-energy clean | Undefined-reference status |
| Mismatch/NaN/Inf/empty | Validation error |
| Input mutation | Contract test phát hiện mutation |
| Wrong output sample rate/length/nonfinite/method ID | Invalid-output row |
| Fake clock | Elapsed time bằng chênh lệch counter định trước |
| Failing method | Failure row, không mất các rows khác |
| Spy arguments | Không nhận clean, v hoặc toàn bộ BenchmarkCase |
| Missing optional ML dependency | Core/evaluation/Identity tests vẫn chạy được |

Các tolerances được chốt theo dtype ở implementation, không dùng một expected decimal đã làm tròn làm exact equality. Input float32 có rounding; reference calculations phải tôn trọng dữ liệu thực được truyền vào.

SNR limitation cần giải thích trong report: SilentDenoiser có thể tạo improvement dương nếu input SNR âm dù xóa toàn bộ speech. Do đó cần listening, plots và phân tích distortion; metric đơn lẻ không chứng minh speech quality tốt.

## 7. Integration checklist khi hai DSP methods sẵn sàng

1. Thành viên 1 chạy contract tests cho từng method: finite output, đúng shape/rate/alignment, không mutate input.
2. Composition layer tạo DSP instances bằng registry/factory với explicit configs; chuyển vào runner vốn đã dùng mocks. Không sửa metric/runner theo tên algorithm.
3. Chạy cùng synthetic/observed cases, mặc định automatic noise estimation và `noise_reference=None`.
4. Recompute metrics trực tiếp từ returned waveform để đối chiếu rows; kiểm tra config snapshots, output validation, error paths và timing helper.
5. Manual comparison là experiment riêng, cùng observed profile cho hai methods, có provenance; không đưa synthetic component v vào.
6. GUI tại M4 gọi processing service và shared metric/timing functions. Không để GUI tự triển khai SNR.
7. Lưu failures và trường hợp negative improvement. Không bắt buộc mọi DSP case tốt hơn noisy baseline.

Neural integration tại M6/M7: thành viên 1 chịu trách nhiệm checkpoint/feature consistency, model evaluation mode và inference không gradient. Runner vẫn gọi cùng interface, không nhận PyTorch-specific model internals.

## 8. Definition of ready và done

Evaluation ready để phát triển sau approval khi: contract v0.1 được chốt, có môi trường NumPy/pytest đã duyệt và có minimal core cho phần runner. Metric functions bằng arrays không phải chờ audio loader.

Ngày 2026-11-30 đã thiết lập Conda environment cho chủ dự án với NumPy/pytest và core scientific libraries; [README](../README.md) có phiên bản, activation và editable-install instructions, [environment.yml](../environment.yml) dùng cho việc tạo lại. Máy thành viên 2 vẫn cần tạo/check environment riêng; không sao chép nguyên folder environment giữa các máy. Shared core đã có, runner chưa triển khai.

Evaluation framework done cho P0 khi:

- Unit/contract/mock-runner tests thực chạy và được báo kết quả.
- Hai DSP instances chạy trên cùng case list mà không có algorithm-specific evaluation branches.
- Rows tái lập được, có configuration và failure accounting.
- Shared timing boundary được GUI/service sử dụng thống nhất.
- Báo cáo phân biệt synthetic checks, observed audio, manual profile và automatic mode.

M0 bàn giao specification này; môi trường và M1 được thực hiện theo approvals riêng. M1 có 99 tests pass cho contracts/audio/STFT/visualization/CLI; [tài liệu M1](m1_audio_pipeline.md) phân biệt tests thực chạy với các Evaluation acceptance tests còn dự kiến. Chưa có enhancement benchmark results hoặc Evaluation framework source. Không tự bắt đầu milestone tiếp theo, cài thêm dependencies, tải data hoặc commit/push.

M2 bổ sung 63 tests, full suite 162 passed; đây là algorithm/contract/demo checks, không phải bằng chứng Evaluation runner/metrics đã hoạt động. Không có source Evaluation được tạo thay phần việc thành viên 2. Thành viên 2 vẫn phát triển framework độc lập; integration đủ hai DSP methods diễn ra ở M3.

M3 Engine bổ sung 62 cases, full suite 224 passed in 19.27s. Hai strategies đã sẵn sàng nhận cùng BenchmarkCase.noisy/observed profile, nhưng chưa chạy runner thật vì module đó chưa có. Integration gate M3 được giữ pending cho đến khi có bằng chứng runner/metrics/timing thực chạy.

## 9. Handoff hiện tại cho người trình bày

Bộ source đã gồm metrics/schemas/runner/reporting/preview/charts và shared timing helper, 61 test cases mới so với M7. GUI có optional clean reference và enhance-only time. Vai trò thành viên 2 chuyển sang đọc hiểu, kiểm chứng, phân tích và trình bày đúng số liệu; tác giả implementation/hỗ trợ coding assistant phải mô tả trung thực.

Các gates runner M3, timing/reference metrics GUI M4 và full benchmark M7 đã được ghép ở đợt sau M8, không viết lại lịch sử các mốc. Chuẩn nghiệm thu hiện tại giới hạn ở waveform SNR/CPU timing/pilot; chưa listening study/perceptual metrics/cross-platform verification. Source mapping, test results, data/model preservation và run IDs tại [M8 handoff cập nhật](m8_handoff.md#9-cập-nhật-evaluation-sau-m8--2026-12-13).
