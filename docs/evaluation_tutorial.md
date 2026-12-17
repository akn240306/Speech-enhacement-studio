# Tutorial Evaluation — tự xây dựng phần đánh giá cho project này

Bản đầu M8: 2026-12-11. Cập nhật 2026-12-13 sau approval triển khai Evaluation: **source đã có trong repository**, gồm benchmark và GUI metrics/timing. Dành cho thành viên 2, kể cả khi mới học Python và DSP.

Mục tiêu hiện tại là đọc hiểu, kiểm chứng và thuyết trình code/kết quả. Những chặng dưới là walkthrough; không cần tạo đè các files đang có. Xem thêm [báo cáo đo thật](evaluation_results.md), [hướng dẫn người thuyết trình](evaluation_presenter_guide.md), [kịch bản/slide](evaluation_presentation.md) và [prompt học cùng GPT](evaluation_gpt_tutor_prompt.md).

**Đọc theo thứ tự, làm từng chặng.** Mục tiêu là hiểu và tự implement được phép đánh giá, biết khi nào kết quả đáng tin và khi nào chưa đủ bằng chứng. Không cần viết lại các thuật toán khử nhiễu.

Gợi ý học theo ba buổi, không cần copy toàn bộ code một lần:

| Buổi | Đọc/làm | Điểm dừng để tự kiểm tra |
| --- | --- | --- |
| 1 | Mục 0–6: mục tiêu, arrays, SNR, metric/schema/timer | Tự tính 6.0206 dB và giải thích các statuses; viết tests phần tương ứng ở mục 8 |
| 2 | Mục 7–9: runner/mocks/reporting | Identity Improvement 0, failures không mất rows, hiểu macro theo case |
| 3 | Mục 10–15: data/methods/preview/integration/report | Validation smoke trước; review protocol trước khi chạy test |

Thời lượng tùy nền tảng của bạn. Nếu chưa hiểu function/class/array, dừng ở mục 2 và thử với các dãy số 4 phần tử trước. Không cần hiểu toàn bộ ML để hoàn thành metrics và runner.

## 0. Có gì sẵn, bạn sẽ làm gì?

| Nhãn trong tutorial | Ý nghĩa |
| --- | --- |
| **Đã có** | Source thật trong repository, có thể mở đọc/import |
| **File hiện có** | Snapshot implementation trong repository để đọc và đối chiếu |
| **Ví dụ tính tay** | Dữ liệu nhỏ để kiểm tra lý luận, không phải kết quả trên speech thật |

Ở M8 ban đầu chỉ có reference code. Sau approval ngày 2026-12-13, code đã được triển khai trong source chính. Công cụ [kiểm tra tutorial](../examples/m8_verify_tutorial.py) vẫn kiểm tra code snapshots trong thư mục tạm; tests production và benchmark thực tế được ghi riêng trong báo cáo. Có thể tự viết lại trên nhánh học tập rồi đối chiếu, không ghi đè source đang dùng.

**Đã có:** `AudioBuffer`, `EnhancementResult`, `Denoiser`, WAV I/O, hai DSP methods, neural adapter/checkpoint, GUI và dữ liệu M5 local trên máy chủ dự án. **Đã bổ sung source production:** `evaluation/`, `processing/timing.py`, script benchmark/report và GUI reference metrics. Các đoạn code bên dưới được đồng bộ từ source tại lần cập nhật này.

Đọc [team_handoff.md](team_handoff.md) khi cần specification đầy đủ; đọc [m8_handoff.md](m8_handoff.md) để nhận code/data/model và thiết lập môi trường.

## 1. Với project này, thực sự cần đánh giá những gì?

**Evaluation** là quá trình đo và phân tích đầu ra bằng quy tắc đã thống nhất. **Benchmark runner** là vòng lặp tự gọi các thuật toán trên cùng bộ dữ liệu và lưu kết quả. Runner không tự làm cho một thí nghiệm trở nên công bằng: người thiết kế phải chọn đúng dữ liệu, công thức và cách tổng hợp.

| Câu hỏi cần trả lời | Cách đo/kiểm tra | Vì sao cần |
| --- | --- | --- |
| Framework có tính đúng không? | Ví dụ tính tay, Identity, fake clock, failure tests | Một phép tính sai có thể tạo bảng đẹp nhưng kết luận sai |
| Có cải thiện so với noisy không? | Input/output waveform SNR và SNR Improvement | Có mốc so sánh trước/sau trên cùng recording |
| Có làm hỏng speech không? | SNR residual + waveform/spectrogram + nghe có cấu trúc | Xóa hết speech cũng có thể làm một chỉ số trông tốt hơn |
| Mất bao lâu để xử lý? | Elapsed seconds, median qua repeats; RTF suy ra | So sánh chi phí xử lý trên cùng máy/boundary |
| Method có tuân thủ interface không? | Shape/rate/finite/method ID/nonmutation/error tests | Không âm thầm đánh giá một output sai cấu trúc |
| Kết luận có công bằng và tái lập được không? | Cùng cases/configs, hashes, splits, raw rows, failures | Người khác có thể kiểm tra lại phép đo |
| Kết luận đúng trong phạm vi nào? | Theo SNR/noise label, phân tích lỗi và giới hạn pilot | Trung bình chung có thể che trường hợp thuật toán làm tệ đi |

**Baseline** là mốc so sánh. Bảng cuối cần `Noisy` (không lọc), Spectral Subtraction, Wiener và Neural Spectral Masking. Noisy cho biết chất lượng input; thời gian copy của nó không phải tốc độ khử nhiễu để đem xếp hạng.

**Protocol** là bản quy định cách làm thí nghiệm. Đề xuất cụ thể để cả hai review/freeze trước khi mở test scores:

| Thành phần | Quy định đề xuất |
| --- | --- |
| Debug framework | Synthetic trước; sau đó 3 cases validation của pilot, warm-up 0/repeat 1 |
| Final data | Đúng 45 test cases của pilot M5: 15 cases/SNR 0, 5, 10 dB; không trộn smoke/pilot |
| Inference | Cả ba chỉ nhận noisy, `noise_reference=None`; DSP automatic |
| DSP config | Defaults hiện có, cùng STFT 16 kHz/512/128 và amplitude floor tương ứng |
| Neural | Checkpoint epoch 2 đã chọn bằng validation M6; frame batch 512; không retrain bằng test |
| Runtime | CPU, một process; yêu cầu native threads 1, Torch threads 1; ghi máy/OS/packages |
| Timing cuối | 1 warm-up/case/method, 5 measured calls; thứ tự methods cố định và được ghi |
| Metrics | Full-recording waveform SNR; không align/crop/normalize/VAD/gain-match |
| Aggregation | Gộp repeats trong case trước, rồi trung bình đều các cases; báo status/failure counts |
| Listening/plots | Chọn trước 1 case mỗi ô noise label × requested SNR từ metadata, không chọn theo score |

**Freeze** nghĩa là ghi cấu hình/chọn cases trước, rồi giữ nguyên khi đo test. Thay đổi sau khi xem test phải khai báo là thăm dò; không gọi kết quả sau đó là một lần test độc lập mới.

**Validation** dùng để phát triển/chọn cấu hình; **test** dùng để đánh giá cuối. Dùng validation để debug framework là phù hợp. Không dùng test SNR để chọn alpha, gain floor, epoch hay chuẩn hóa.

Chưa cần STOI/PESQ ở phạm vi bắt buộc: đó là các chỉ số bổ sung về intelligibility/chất lượng, có yêu cầu và giới hạn riêng. Không cài thêm rồi coi chúng tự giải quyết mọi vấn đề. SNR + timing + kiểm tra contract + nghe/plots + báo giới hạn là bộ khởi đầu của dự án này.

## 2. Chuẩn bị và hiểu dữ liệu trước khi code

Mở terminal ở repository root: thư mục có `README.md`, `pyproject.toml`, `src/`. Dùng Conda environment riêng theo [M8 handoff, mục 2](m8_handoff.md#2-thiết-lập-trên-máy-thành-viên-2). Chặng synthetic chỉ cần core + pytest; chưa cần Qt, GPU hoặc Torch.

Trong environment đã thiết lập, kiểm tra:

```bash
python -c "import sys, numpy, pytest; print(sys.executable); print(numpy.__version__); print(pytest.__version__)"
python -c "from speech_enhancement.core.contracts import AudioBuffer; print(AudioBuffer)"
```

Lệnh `python -c` chạy đoạn Python ngắn. Nếu import project thất bại, sửa interpreter/editable install trước; không chép class `AudioBuffer` sang một file riêng để né lỗi.

**Waveform** là dãy số biên độ theo thời gian. **Sample** là một số trong dãy. **Sample rate** là số samples/giây: 64.000 samples ở 16.000 Hz dài 4 giây. Chỉ đổi nhãn 16 kHz thành 8 kHz sẽ đổi cách diễn giải thời gian, chưa resample dữ liệu.

**NumPy array** là mảng số; `shape (N,)` là một dãy mono gồm N số; `float32` là kiểu số thực lưu bằng 32 bit. Trong project, `AudioBuffer(samples, sample_rate)` đóng gói mảng và tốc độ lấy mẫu. `frozen=True` chặn gán lại field nhưng không làm mọi phần tử array bất biến.

**Alignment** nghĩa là cùng vị trí sample ứng với cùng thời điểm. Hai tín hiệu cùng length/rate vẫn có thể lệch thời gian. Contract không thể tự chứng minh alignment từ hai dãy số; ta dựa vào pipeline tạo cặp M5 và tests nhận biết sai lệch. Evaluation không tự dịch waveform để làm score đẹp hơn.

**Function** nhận input và trả output. **Class** gom dữ liệu/hành vi; **instance** là một đối tượng cụ thể tạo từ class. **Dictionary/mapping** ánh xạ một khóa sang giá trị, ví dụ method ID → denoiser instance. **Dataclass** giúp khai báo một gói dữ liệu có fields; type hints mô tả kiểu mong đợi, không tự thay validation lúc chạy.

## 3. Tính tay trước: đáp án để kiểm tra code

Gọi `s` là clean speech giả, `v` là noise đã biết, `x=s+v` là noisy:

```text
s = [ 1, -1,  1, -1]
v = [ .5, .5, -.5, -.5]
x = [1.5, -.5, .5, -1.5]
```

Năng lượng ở đây là tổng bình phương samples, không phải năng lượng vật lý đo bằng joule. `sum(s²)=4`, `sum(v²)=1`. Tỉ số là 4, nên `10 log10(4) ≈ 6.020599913 dB`. dB là thang logarit để biểu diễn tỉ số. `np.log10` là log cơ số 10, xem [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.log10.html).

Tăng biên độ noise lên 2 lần → năng lượng noise tăng 4 lần → SNR về 0 dB. Identity trả nguyên noisy → output SNR bằng input SNR → Improvement 0 dB. Đây là đáp án từ phép tính độc lập, không lấy chính function cần test để tạo expected value.

Với output bất kỳ `y`, ta dùng:

```text
SNR(s, y) = 10 log10(sum(s²) / sum((s-y)²))
Input SNR  = SNR(clean, noisy)
Output SNR = SNR(clean, enhanced)
Improvement = Output SNR - Input SNR  (chỉ khi cả hai hữu hạn)
```

`s-y` là **residual/error**, chứa cả noise còn lại và speech bị thuật toán làm méo. Không gọi toàn bộ residual là “true noise”. Không dùng noise component của mixer để thay residual sau denoising.

Nếu `y=0`, error energy bằng clean energy → output SNR 0 dB. Nếu input SNR âm, silent output có Improvement dương dù toàn bộ speech biến mất. Vì thế không kết luận “nghe tốt hơn” chỉ từ Improvement.

## 4. Chặng A — metric nhỏ, xử lý rõ trường hợp đặc biệt

**File hiện có** `src/speech_enhancement/evaluation/` và file `__init__.py` bên dưới. Package này không import GUI/Torch hoặc concrete algorithms.

<!-- tutorial-file: src/speech_enhancement/evaluation/__init__.py -->
```python
"""Waveform Evaluation; initializer nhẹ, không nạp GUI hoặc neural model."""
```

**File hiện có** `metrics.py`. Một metric trả cả `value` lẫn `status`: `None` khác số 0. `None` được ghi thành JSON `null`; trạng thái giải thích vì sao không có số.

| Tình huống | value | status |
| --- | --- | --- |
| SNR hữu hạn, kể cả âm | số dB | `finite` |
| Clean không có năng lượng | None | `undefined_reference` |
| Clean khác zero, output đúng clean | None | `positive_infinity` |
| Improvement có operand không hữu hạn | None | `nonfinite_operand` |
| Chưa tính vì call lỗi | None | `not_computed` |

Không cộng epsilon tùy ý: epsilon sẽ đổi định nghĩa ở silence/perfect output. Quy định zero clean có ưu tiên hơn zero residual. JSON mặc định của Python có thể cho phép NaN/Infinity; dùng `allow_nan=False` để bắt lỗi serialization, theo [Python JSON](https://docs.python.org/3.12/library/json.html#infinite-and-nan-number-values).

<!-- tutorial-file: src/speech_enhancement/evaluation/metrics.py -->
```python
"""Waveform SNR: không chuẩn hóa, căn lại thời gian hoặc thêm epsilon ngầm."""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from speech_enhancement.core.contracts import AudioBuffer, validate_audio_buffer


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    status: str

    def __post_init__(self) -> None:
        statuses = {"finite", "undefined_reference", "positive_infinity",
                    "nonfinite_operand", "not_computed"}
        if self.status not in statuses:
            raise ValueError(f"Unknown metric status: {self.status}")
        if self.status == "finite":
            if isinstance(self.value, (bool, np.bool_)) or not isinstance(self.value, Real):
                raise TypeError("A finite metric requires a real number.")
            if not math.isfinite(self.value):
                raise ValueError("A finite metric must not contain NaN/Infinity.")
            object.__setattr__(self, "value", float(self.value))
        elif self.value is not None:
            raise ValueError("Nonfinite/not-computed metrics must use None plus a status.")


def snr_db(clean: AudioBuffer, observed: AudioBuffer) -> MetricValue:
    validate_audio_buffer(clean)
    validate_audio_buffer(observed)
    if (clean.sample_rate, clean.n_samples) != (
        observed.sample_rate, observed.n_samples
    ):
        raise ValueError("SNR requires matching sample rate and length.")

    # Đổi CẢ HAI operands trước subtraction, tránh tính sai số ở float32.
    reference = clean.samples.astype(np.float64)
    estimate = observed.samples.astype(np.float64)
    error = reference - estimate
    reference_energy = float(np.sum(reference * reference, dtype=np.float64))
    error_energy = float(np.sum(error * error, dtype=np.float64))
    if reference_energy == 0:
        return MetricValue(None, "undefined_reference")
    if error_energy == 0:
        return MetricValue(None, "positive_infinity")
    # Hiệu hai log tránh overflow của phép chia hai năng lượng rất chênh nhau.
    value = 10 * (math.log10(reference_energy) - math.log10(error_energy))
    return MetricValue(value, "finite")


def snr_improvement(input_snr: MetricValue, output_snr: MetricValue) -> MetricValue:
    if input_snr.status != "finite" or output_snr.status != "finite":
        return MetricValue(None, "nonfinite_operand")
    if input_snr.value is None or output_snr.value is None:
        raise ValueError("A finite metric must contain a value.")
    if not math.isfinite(input_snr.value) or not math.isfinite(output_snr.value):
        raise ValueError("Finite metrics must not contain NaN/Infinity.")
    return MetricValue(output_snr.value - input_snr.value, "finite")


def evaluate_enhancement(clean: AudioBuffer, noisy: AudioBuffer,
                         enhanced: AudioBuffer) -> dict[str, MetricValue]:
    """Dùng chung cho GUI/report; clean chỉ đi vào phép đo, không vào inference."""
    before, after = snr_db(clean, noisy), snr_db(clean, enhanced)
    return {"input_snr_db": before, "output_snr_db": after,
            "snr_improvement_db": snr_improvement(before, after)}
```

Lưu ý: đầu vào contract là float32 hữu hạn. Cộng bình phương ở float64 đủ cho audio thông thường của project; không tự nhận đây là bộ tính năng lượng cho mọi mảng có kích thước vô hạn.

## 5. Chặng B — định dạng case và row

**Schema** là quy định các fields một bản ghi phải có. Một `BenchmarkCase` là một bài kiểm tra với noisy/clean. Một `BenchmarkRow` là kết quả của **một** measured call; không gộp 5 calls thành một row rồi mất dữ liệu gốc.

`metadata` chứa thông tin nguồn/seed/split; `method_config` chụp lại cấu hình thuật toán. **Snapshot** là bản sao tại thời điểm chạy, tránh thay dict ở ngoài làm đổi kết quả đã lưu.

**File hiện có** `schemas.py`:

<!-- tutorial-file: src/speech_enhancement/evaluation/schemas.py -->
```python
"""Một case = một cặp audio; một row = một measured call, kể cả failure."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from speech_enhancement.core.contracts import AudioBuffer
from .metrics import MetricValue


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    noisy: AudioBuffer
    clean: AudioBuffer
    noise_reference: AudioBuffer | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkRow:
    case_id: str
    method_id: str
    run_index: int
    sample_rate: int | None
    n_samples: int | None
    method_config: dict[str, object]
    case_metadata: dict[str, object]
    input_snr_db: MetricValue
    output_snr_db: MetricValue
    snr_improvement_db: MetricValue
    elapsed_seconds: float | None
    status: str
    error: str | None = None
    output_waveform_sha256: str | None = None
```

Validation nằm ở runner để một case có buffer lỗi vẫn tạo failure rows thay vì làm mất cả báo cáo. Cấu hình runner sai, trùng IDs hoặc config không serialize được là lỗi setup: dừng trước benchmark để sửa.

## 6. Chặng C — thời gian: chỉ đo đúng đoạn cần đo

**Wall time** là thời gian trôi qua người dùng phải chờ, bao gồm cả tác động scheduling của máy. Dùng hiệu hai `perf_counter()` values; đây không phải tổng CPU cycles. Xem [Python time](https://docs.python.org/3.12/library/time.html#time.perf_counter).

```text
Ngoài timer: đọc WAV → validate → copy riêng → load model/setup
Trong timer: enhance(noisy) [STFT, estimate/forward/filter, iSTFT]
Ngoài timer: validate output → SNR → ghi WAV/JSON → vẽ plots
```

**File hiện có** `src/speech_enhancement/processing/timing.py`. Helper chỉ phụ thuộc core và standard library; việc copy/validate thuộc caller. Không đưa model constructor vào đây.

<!-- tutorial-file: src/speech_enhancement/processing/timing.py -->
```python
"""Đo wall time của enhance; caller chuẩn bị copies/setup ngoài khoảng đo."""

import math
from time import perf_counter

from speech_enhancement.core.contracts import AudioBuffer, Denoiser, EnhancementResult


def measure_enhancement(
    denoiser: Denoiser,
    audio: AudioBuffer,
    *,
    noise_reference: AudioBuffer | None = None,
) -> tuple[EnhancementResult, float]:
    start = perf_counter()
    result = denoiser.enhance(audio, noise_reference=noise_reference)
    elapsed = perf_counter() - start
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Elapsed wall time must be finite and nonnegative.")
    return result, elapsed
```

Nếu `enhance` raise exception, helper không trả timing thành công. Runner ghi `elapsed_seconds=None`, không giả bằng 0. Nếu call trả output sai nhưng timer đã kết thúc, runner có thể giữ elapsed thực đo kèm `invalid_output`; không dùng row đó trong so sánh tốc độ thành công.

**Warm-up** là lượt gọi thử để giảm ảnh hưởng khởi tạo/cache lần đầu; không có metric rows. **Repeat** là lượt đo được lưu. Không tính 5 repeats của một recording thành 5 recordings độc lập. CPU là baseline; GPU bất đồng bộ cần synchronization policy khác, tutorial này chưa hỗ trợ.

## 7. Chặng D — runner dùng chung, không biết tên thuật toán

Runner dưới chỉ gọi `enhance`. Nó không biết STFT, Wavelet, neural layer hoặc loại noise estimator bên trong. **Composition layer** ở chặng G mới tạo các instances cụ thể.

Input được copy riêng trước mỗi call. Sau call so sánh lại để phát hiện mutation. Điều này vừa giữ dữ liệu gốc cho method sau, vừa báo method vi phạm contract. Copy có overhead nhưng nằm ngoài timer đã thống nhất.

`on_result` là **callback**: function caller có thể truyền vào để giữ output của chính measured call đó cho plots/listening. Nó chạy sau timer/metrics, không phải một lần inference thứ hai. Đây là bổ sung tùy chọn cho signature dự kiến ở M0, không đổi waveform contract v0.1. Callback lỗi sẽ dừng script; không ngụy trang lỗi ghi artifact thành lỗi thuật toán.

**File hiện có** `runner.py`:

<!-- tutorial-file: src/speech_enhancement/evaluation/runner.py -->
```python
"""Runner chỉ biết waveform contract, không import concrete DSP/neural methods."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
import json
import math

import numpy as np

from speech_enhancement.core.contracts import (
    AudioBuffer, Denoiser, EnhancementResult, validate_audio_buffer,
)
from speech_enhancement.processing.timing import measure_enhancement
from .metrics import MetricValue, snr_db, snr_improvement
from .schemas import BenchmarkCase, BenchmarkRow


def json_snapshot(values: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(values, Mapping) or not all(isinstance(k, str) for k in values):
        raise TypeError("Metadata/config must be a mapping with string keys.")
    return json.loads(json.dumps(dict(values), allow_nan=False))


def private_copy(audio: AudioBuffer | None) -> AudioBuffer | None:
    if audio is None:
        return None
    return AudioBuffer(audio.samples.copy(), audio.sample_rate)


def validate_case(case: BenchmarkCase) -> None:
    validate_audio_buffer(case.noisy)
    validate_audio_buffer(case.clean)
    if (case.noisy.sample_rate, case.noisy.n_samples) != (
        case.clean.sample_rate, case.clean.n_samples
    ):
        raise ValueError("Clean/noisy rate and length must match; do not auto-fix.")
    if case.noise_reference is not None:
        validate_audio_buffer(case.noise_reference)
        if case.noise_reference.sample_rate != case.noisy.sample_rate:
            raise ValueError("Observed profile rate must match noisy rate.")
    json_snapshot(case.metadata)


def validate_result(result, method_id, case, input_copy, profile_copy) -> None:
    if not isinstance(result, EnhancementResult):
        raise TypeError("enhance must return EnhancementResult.")
    validate_audio_buffer(result.audio)
    if result.method_id != method_id:
        raise ValueError("Returned method ID does not match mapping key.")
    if (result.audio.sample_rate, result.audio.n_samples) != (
        case.noisy.sample_rate, case.noisy.n_samples
    ):
        raise ValueError("Output rate/length violates waveform contract.")
    if not np.array_equal(input_copy.samples, case.noisy.samples):
        raise ValueError("Method mutated its noisy input.")
    if profile_copy is not None and not np.array_equal(
        profile_copy.samples, case.noise_reference.samples
    ):
        raise ValueError("Method mutated its observed profile.")
    json_snapshot(result.diagnostics)


def waveform_sha256(audio: AudioBuffer) -> str:
    """Hash decoded float32 samples + rate, độc lập với WAV container metadata."""
    digest = sha256(str(audio.sample_rate).encode("ascii") + b"\0")
    digest.update(audio.samples.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    denoisers: Mapping[str, Denoiser],
    *,
    method_configs: Mapping[str, Mapping[str, object]],
    warmup_runs: int = 0,
    measured_runs: int = 1,
    on_result: Callable[[BenchmarkCase, str, int, EnhancementResult], None] | None = None,
) -> list[BenchmarkRow]:
    for name, value, minimum in (
        ("warmup_runs", warmup_runs, 0), ("measured_runs", measured_runs, 1)
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not isinstance(cases, Sequence) or any(not isinstance(c, BenchmarkCase) for c in cases):
        raise TypeError("cases must be a sequence of BenchmarkCase objects.")
    ids = [case.case_id for case in cases]
    if not ids or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Cases require nonempty IDs and a nonempty case list.")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs.")
    if not denoisers or set(denoisers) != set(method_configs):
        raise ValueError("Denoiser/config keys must match and not be empty.")
    if any(not isinstance(i, str) or not i.strip() for i in denoisers):
        raise ValueError("Method IDs must be nonempty strings.")
    configs = {key: json_snapshot(value) for key, value in method_configs.items()}
    missing = MetricValue(None, "not_computed")
    rows = []

    for case in cases:
        input_snr, case_error = missing, None
        rate, length, metadata = None, None, {}
        try:
            metadata = json_snapshot(case.metadata)
            validate_case(case)
            rate, length = case.noisy.sample_rate, case.noisy.n_samples
            input_snr = snr_db(case.clean, case.noisy)
        except (TypeError, ValueError, OverflowError) as error:
            case_error = f"{type(error).__name__}: {error}"

        for method_id, denoiser in denoisers.items():
            warmup_error = None
            if case_error is None:
                for index in range(warmup_runs):
                    x, profile = private_copy(case.noisy), private_copy(case.noise_reference)
                    try:
                        result = denoiser.enhance(x, noise_reference=profile)
                    except Exception as error:
                        warmup_error = ("error", f"warmup {index}: {type(error).__name__}: {error}")
                        break
                    try:
                        validate_result(result, method_id, case, x, profile)
                    except (TypeError, ValueError, OverflowError) as error:
                        warmup_error = ("invalid_output", f"warmup {index}: {error}")
                        break

            for run_index in range(measured_runs):
                output_snr, improvement = missing, missing
                elapsed, error_text, result, output_hash = None, case_error, None, None
                status = "invalid_input" if case_error else "ok"
                if warmup_error is not None:
                    status, error_text = warmup_error
                if status == "ok":
                    x, profile = private_copy(case.noisy), private_copy(case.noise_reference)
                    try:
                        result, elapsed = measure_enhancement(
                            denoiser, x, noise_reference=profile
                        )
                    except Exception as error:
                        status, error_text = "error", f"{type(error).__name__}: {error}"
                    else:
                        try:
                            if not math.isfinite(elapsed) or elapsed < 0:
                                raise ValueError("Invalid elapsed wall time.")
                            validate_result(result, method_id, case, x, profile)
                            output_snr = snr_db(case.clean, result.audio)
                            improvement = snr_improvement(input_snr, output_snr)
                            output_hash = waveform_sha256(result.audio)
                        except (TypeError, ValueError, OverflowError) as error:
                            status, error_text = "invalid_output", f"{type(error).__name__}: {error}"
                rows.append(BenchmarkRow(
                    case.case_id, method_id, run_index, rate, length,
                    json_snapshot(configs[method_id]), json_snapshot(metadata),
                    input_snr, output_snr, improvement, elapsed, status, error_text, output_hash,
                ))
                if status == "ok" and on_result is not None:
                    on_result(case, method_id, run_index, result)
    return rows
```

`try/except` giữ thông tin call thất bại và tiếp tục các calls còn lại. Chỉ bắt `Exception`, không nuốt thao tác dừng `KeyboardInterrupt`. Warm-up lỗi → ghi đủ measured rows báo lỗi warm-up, không giả đã thực hiện các calls đó.

Ví dụ này bảo vệ khỏi mutation thông thường của arguments; không phải sandbox chống plugin độc hại. Không cho denoiser giữ tham chiếu tới `case.clean` hoặc toàn bộ case qua constructor. Reusing instance yêu cầu method giữ contract không mang noise state từ recording trước sang sau; ba adapters hiện có tuân theo thiết kế đó.

## 8. Chặng E — test từ đáp án độc lập và mocks

**Unit test** kiểm tra một phần nhỏ. **Mock** là method giả có hành vi biết trước. **Fixture** là dữ liệu dùng trong test. **Assertion** là điều kiện phải đúng; `pytest.approx` so sánh số thực với tolerance vì tính toán không luôn chính xác từng bit. Xem [pytest assertions](https://docs.pytest.org/en/stable/how-to/assert.html).

**File hiện có** `tests/test_evaluation_runner.py`. Bạn nên viết test tương ứng sau mỗi chặng, chưa cần chờ hết tutorial. Không dùng giá trị metric vừa tính làm expected value của chính metric đó.

<!-- tutorial-file: tests/test_evaluation_runner.py -->
```python
from dataclasses import replace
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.metrics import snr_db, snr_improvement
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark
from speech_enhancement.processing import timing


def audio(values, rate=16000):
    return AudioBuffer(np.array(values, dtype=np.float32), rate)


def toy_case(case_id="toy"):
    return BenchmarkCase(case_id, audio([1.5, -.5, .5, -1.5]), audio([1, -1, 1, -1]))


class IdentityDenoiser:
    def enhance(self, audio, *, noise_reference=None):
        return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "identity")


def run(cases=None, methods=None, **kwargs):
    methods = {"identity": IdentityDenoiser()} if methods is None else methods
    configs = {key: {"test_only": True} for key in methods}
    return run_benchmark([toy_case()] if cases is None else cases, methods,
                         method_configs=configs, **kwargs)


def test_hand_calculation_and_doubled_noise():
    case = toy_case()
    assert snr_db(case.clean, case.noisy).value == pytest.approx(6.020599913279624)
    doubled = audio([2, 0, 0, -2])
    assert snr_db(case.clean, doubled).value == pytest.approx(0, abs=1e-12)


def test_identity_improvement_and_immutable_original():
    case = toy_case()
    before = case.noisy.samples.copy()
    row = run([case])[0]
    assert row.status == "ok"
    assert row.snr_improvement_db.value == pytest.approx(0, abs=1e-12)
    np.testing.assert_array_equal(case.noisy.samples, before)


def test_silence_perfect_zero_reference_and_json():
    case = toy_case()
    silent = audio([0] * 4)
    assert snr_db(case.clean, silent).value == pytest.approx(0, abs=1e-12)
    perfect = snr_db(case.clean, case.clean)
    assert (perfect.value, perfect.status) == (None, "positive_infinity")
    assert snr_db(silent, silent).status == "undefined_reference"
    assert snr_db(silent, case.noisy).status == "undefined_reference"
    assert snr_improvement(perfect, perfect).status == "nonfinite_operand"
    json.dumps(perfect.__dict__, allow_nan=False)


def test_silent_output_can_improve_negative_input_snr():
    clean = audio([1, -1, 1, -1])
    noisy = audio([3, 1, -1, -3])  # noise energy 16, clean energy 4
    original = snr_db(clean, noisy)
    silent = snr_db(clean, audio([0] * 4))
    assert original.value == pytest.approx(-6.020599913279624)
    assert snr_improvement(original, silent).value == pytest.approx(6.020599913279624)


@pytest.mark.parametrize("bad", [audio([1, 2]), audio([1, 2, 3, 4], 8000)])
def test_metric_mismatch(bad):
    with pytest.raises(ValueError):
        snr_db(toy_case().clean, bad)


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf]])
def test_invalid_buffer_rejected(values):
    with pytest.raises(ValueError):
        audio(values)


def test_revalidate_mutated_buffer():
    case = toy_case()
    case.noisy.samples[0] = np.nan
    assert run([case])[0].status == "invalid_input"


def test_float64_before_subtraction_and_gain_sensitivity():
    maximum = np.finfo(np.float32).max
    assert snr_db(audio([maximum]), audio([-maximum])).value == pytest.approx(-6.020599913279624)
    case = toy_case()
    assert snr_db(case.clean, audio(case.noisy.samples * .5)).value != pytest.approx(
        snr_db(case.clean, case.noisy).value
    )


def test_fake_clock_and_forwarded_profile(monkeypatch):
    clock = iter([10.0, 10.125])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(clock))
    case = toy_case()
    profile = audio([.1, -.1])
    class Spy:
        def enhance(self, received, *, noise_reference=None):
            assert received is case.noisy
            assert noise_reference is profile
            return IdentityDenoiser().enhance(received)
    result, seconds = timing.measure_enhancement(Spy(), case.noisy, noise_reference=profile)
    assert result.method_id == "identity"
    assert seconds == .125


@pytest.mark.parametrize("fault", ["length", "rate", "id", "type", "nan", "mutation", "exception"])
def test_failure_rows_continue_and_do_not_contaminate_next_method(fault):
    class Broken:
        def enhance(self, received, *, noise_reference=None):
            if fault == "exception":
                raise RuntimeError("intentional test failure")
            if fault == "type":
                return received
            if fault == "mutation":
                received.samples[:] = 0
            output = received.samples.copy()
            if fault == "length":
                output = output[:-1]
            result = EnhancementResult(AudioBuffer(output, 8000 if fault == "rate" else 16000),
                                       "wrong" if fault == "id" else "broken")
            if fault == "nan":
                result.audio.samples[0] = np.nan
            return result
    rows = run(methods={"broken": Broken(), "identity": IdentityDenoiser()})
    assert len(rows) == 2
    assert rows[0].status == ("error" if fault == "exception" else "invalid_output")
    assert rows[0].output_snr_db.value is None
    assert rows[0].elapsed_seconds is None if fault == "exception" else rows[0].elapsed_seconds >= 0
    assert rows[1].status == "ok"
    assert rows[1].snr_improvement_db.value == pytest.approx(0)


def test_runner_spy_sees_only_private_noisy_and_optional_profile():
    case = replace(toy_case(), noise_reference=audio([.1, -.1]))
    class Spy:
        def enhance(self, received, *, noise_reference=None):
            assert received is not case.noisy
            assert not np.shares_memory(received.samples, case.clean.samples)
            np.testing.assert_array_equal(received.samples, case.noisy.samples)
            np.testing.assert_array_equal(noise_reference.samples, case.noise_reference.samples)
            return IdentityDenoiser().enhance(received)
    assert run([case], {"identity": Spy()})[0].status == "ok"


def test_warmup_repeats_capture_exact_call_and_snapshot():
    outputs = []
    class Counted:
        count = 0
        def enhance(self, received, *, noise_reference=None):
            self.count += 1
            result = IdentityDenoiser().enhance(received)
            outputs.append(result)
            return result
    method = Counted()
    captured = []
    config = {"nested": {"value": 1}}
    rows = run_benchmark([toy_case()], {"identity": method},
                         method_configs={"identity": config}, warmup_runs=1, measured_runs=2,
                         on_result=lambda c, m, i, result: captured.append(result))
    assert method.count == 3 and len(rows) == 2
    assert captured[0] is outputs[1] and captured[1] is outputs[2]
    config["nested"]["value"] = 99
    assert rows[0].method_config["nested"]["value"] == 1


def test_warmup_failure_has_explicit_rows():
    class Failing:
        count = 0
        def enhance(self, audio, *, noise_reference=None):
            self.count += 1
            raise RuntimeError("warmup failed")
    method = Failing()
    rows = run(methods={"broken": method}, warmup_runs=1, measured_runs=2)
    assert method.count == 1 and len(rows) == 2
    assert all(row.status == "error" and "warmup" in row.error for row in rows)


@pytest.mark.parametrize("kwargs", [{"warmup_runs": -1}, {"measured_runs": 0}, {"measured_runs": True}])
def test_invalid_run_counts(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        run([toy_case(), toy_case()])


def test_profile_mutation_is_detected():
    case = replace(toy_case(), noise_reference=audio([.1, -.1]))
    class Mutator:
        def enhance(self, received, *, noise_reference=None):
            noise_reference.samples[:] = 0
            return IdentityDenoiser().enhance(received)
    assert run([case], {"identity": Mutator()})[0].status == "invalid_output"
    assert case.noise_reference.samples[0] == pytest.approx(.1)


def test_setup_errors_and_callback_failure_are_not_hidden():
    with pytest.raises(ValueError):
        run([])
    with pytest.raises(ValueError):
        run_benchmark([toy_case()], {"identity": IdentityDenoiser()}, method_configs={})
    with pytest.raises(ValueError):
        run_benchmark([toy_case()], {"identity": IdentityDenoiser()},
                      method_configs={"identity": {"bad": float("nan")}})
    def failing_callback(*args):
        raise OSError("Intentional artifact error")
    with pytest.raises(OSError, match="artifact error"):
        run(on_result=failing_callback)


def test_invalid_input_retains_valid_metadata():
    case = replace(toy_case(), metadata={"noise_type": "synthetic", "seed": 7})
    case.noisy.samples[0] = np.inf
    row = run([case])[0]
    assert row.status == "invalid_input" and row.elapsed_seconds is None
    assert row.case_metadata == {"noise_type": "synthetic", "seed": 7}


@pytest.mark.parametrize("value,status", [(None, "finite"), (True, "finite"),
    (np.nan, "finite"), (np.inf, "finite"), (0., "positive_infinity"), (None, "typo")])
def test_metric_value_invariants(value, status):
    from speech_enhancement.evaluation.metrics import MetricValue
    with pytest.raises((TypeError, ValueError)):
        MetricValue(value, status)


def test_waveform_hash_and_semantic_alignment_sensitivity():
    from speech_enhancement.evaluation.runner import waveform_sha256
    case = toy_case()
    assert waveform_sha256(case.noisy) == waveform_sha256(audio(case.noisy.samples))
    assert waveform_sha256(case.noisy) != waveform_sha256(audio(case.noisy.samples, 8000))
    # Cùng length/rate nhưng lệch samples vẫn phải ảnh hưởng metric; không tự align.
    assert snr_db(case.clean, audio(np.roll(case.clean.samples, 1))).value < 0


def test_shared_service_timer_excludes_copy_and_keeps_old_api(monkeypatch):
    from speech_enhancement.processing import service
    events = []
    original_copy = service._private_copy
    def copy(audio):
        events.append("copy")
        return original_copy(audio)
    clock = iter([2., 2.25])
    def counter():
        events.append("clock")
        return next(clock)
    class Checked:
        def enhance(self, received, *, noise_reference=None):
            events.append("enhance")
            assert not received.samples.flags.writeable
            return IdentityDenoiser().enhance(received)
    monkeypatch.setattr(service, "_private_copy", copy)
    monkeypatch.setattr(timing, "perf_counter", counter)
    result, elapsed = service.enhance_audio_with_timing(Checked(), toy_case().noisy,
                                                       expected_method_id="identity")
    assert events == ["copy", "clock", "enhance", "clock"]
    assert elapsed == .25 and "elapsed_seconds" not in result.diagnostics
    assert isinstance(service.enhance_audio(IdentityDenoiser(), toy_case().noisy,
                                          expected_method_id="identity"), EnhancementResult)


@pytest.mark.parametrize("clock_values", [[5., 4.], [5., float("inf")]])
def test_invalid_clock_never_serializes_bad_time(monkeypatch, clock_values):
    values = iter(clock_values)
    monkeypatch.setattr(timing, "perf_counter", lambda: next(values))
    row = run()[0]
    assert row.status == "error" and row.elapsed_seconds is None


def test_runner_rejects_generator_instead_of_silently_consuming_it():
    with pytest.raises(TypeError):
        run((case for case in [toy_case()]))
```

Chạy từ root sau khi đã tạo các files tương ứng:

```bash
python -B -m pytest -q tests/test_evaluation_runner.py -W error
```

`-q` làm output gọn; `-W error` biến warning thành lỗi để điều tra; `-B` tránh tạo bytecode mới. Một test pass chỉ chứng minh assertion tương ứng, chưa chứng minh thuật toán cải thiện speech thật.

Tự bổ sung test: input NaN sau khi tạo buffer; empty case list; method/config keys khác nhau; config chứa NaN; callback raise; hai case có độ dài khác nhau nhưng mỗi cặp hợp lệ. Đừng viết test “DSP luôn Improvement >0”: đó không phải bảo đảm của thuật toán.

## 9. Chặng F — từ raw rows tới báo cáo trung thực

**Raw rows** là kết quả gốc từng call. **Aggregation** là tổng hợp. **Macro average** ở đây là mỗi recording có trọng số bằng nhau. Không nối tất cả waveforms rồi tính một SNR; không cho recording có nhiều repeats hơn được trọng số lớn hơn.

Trong mỗi case/method: trung bình finite SNR metrics; median elapsed của calls `ok`. Sau đó macro-average các case values. Median là giá trị ở giữa sau khi sắp thứ tự, giảm ảnh hưởng một call bị máy ngắt quãng. Vẫn giữ raw times để biết độ dao động.

Ngoài bảng toàn bộ cases, cần **common complete cases**: chỉ so chất lượng trên tập cases mà tất cả methods có đủ repeats thành công và cả ba metrics hữu hạn. Nếu method A lỗi ở case khó, mean của A trên các case dễ không thể xếp hạng công bằng với B trên toàn bộ cases. Perfect/undefined cases cũng phải được đếm, không đổi thành điểm 0 hoặc âm thầm biến mất.

**File hiện có** `reporting.py`. Bản này xuất JSONL (mỗi dòng một JSON), CSV (bảng mở bằng spreadsheet) và JSON summary, đều dùng chế độ `x` để không ghi đè.

<!-- tutorial-file: src/speech_enhancement/evaluation/reporting.py -->
```python
"""Giữ raw rows; macro theo case, không coi repeats là recordings độc lập."""

from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import json
from pathlib import Path
from statistics import mean, median, pstdev

METRICS = ("input_snr_db", "output_snr_db", "snr_improvement_db")


def write_json_new(path: Path, value) -> None:
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def summarize(rows, method_ids, measured_runs):
    if type(measured_runs) is not int or measured_runs < 1:
        raise ValueError("measured_runs must be a positive integer.")
    if not method_ids or len(method_ids) != len(set(method_ids)):
        raise ValueError("method_ids must be nonempty and unique.")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row.case_id, row.method_id, row.run_index)
        if key in seen or row.method_id not in method_ids or row.run_index not in range(measured_runs):
            raise ValueError("Duplicate/unknown method or invalid run index in report rows.")
        seen.add(key)
        groups[(row.case_id, row.method_id)].append(row)
    case_ids = sorted({row.case_id for row in rows})
    complete = []
    for case_id in case_ids:
        if all(
            len(groups[(case_id, method)]) == measured_runs
            and {r.run_index for r in groups[(case_id, method)]} == set(range(measured_runs))
            and all(r.status == "ok" and all(getattr(r, metric).status == "finite"
                    for metric in METRICS) for r in groups[(case_id, method)])
            for method in method_ids
        ):
            complete.append(case_id)

    def table(selected_ids):
        answer = {}
        for method in method_ids:
            selected = [r for r in rows if r.method_id == method and r.case_id in selected_ids]
            item = {"n_expected_cases": len(selected_ids),
                    "n_cases": len({r.case_id for r in selected}),
                    "n_rows": len(selected),
                    "n_expected_rows": len(selected_ids) * measured_runs,
                    "n_missing_rows": len(selected_ids) * measured_runs - len(selected),
                    "timing_kind": selected[0].method_config.get("timing_kind", "enhance") if selected else None,
                    "execution_counts": dict(Counter(r.status for r in selected))}
            for metric in METRICS:
                per_case = []
                for case_id in selected_ids:
                    finite = [getattr(r, metric).value for r in groups[(case_id, method)]
                              if r.status == "ok" and getattr(r, metric).status == "finite"]
                    if finite:
                        per_case.append(mean(finite))
                item[metric] = {"macro_mean_db": mean(per_case) if per_case else None,
                                "case_population_std_db": pstdev(per_case) if per_case else None,
                                "minimum_case_db": min(per_case) if per_case else None,
                                "maximum_case_db": max(per_case) if per_case else None,
                                "n_finite_cases": len(per_case),
                                "row_status_counts": dict(Counter(getattr(r, metric).status
                                                                  for r in selected))}
            per_case_time, per_case_rtf = [], []
            for case_id in selected_ids:
                valid = [r for r in groups[(case_id, method)]
                         if r.status == "ok" and r.elapsed_seconds is not None]
                if valid:
                    per_case_time.append(median(r.elapsed_seconds for r in valid))
                    per_case_rtf.append(median(r.elapsed_seconds / (r.n_samples / r.sample_rate)
                                               for r in valid))
            item["elapsed_seconds"] = {"mean_of_case_medians": mean(per_case_time) if per_case_time else None,
                                       "minimum_case_median": min(per_case_time) if per_case_time else None,
                                       "maximum_case_median": max(per_case_time) if per_case_time else None,
                                       "n_cases": len(per_case_time)}
            item["rtf"] = {"mean_of_case_medians": mean(per_case_rtf) if per_case_rtf else None}
            answer[method] = item
        return answer

    # Group theo metadata, không dùng measured input SNR float làm khóa nhóm.
    buckets = defaultdict(set)
    for row in rows:
        label = json.dumps({"noise_type": row.case_metadata.get("noise_type"),
                            "requested_snr_db": row.case_metadata.get("requested_snr_db")},
                           sort_keys=True, allow_nan=False)
        buckets[label].add(row.case_id)
    def grouped(keys):
        buckets = defaultdict(set)
        for row in rows:
            label = json.dumps({key: row.case_metadata.get(key) for key in keys},
                               sort_keys=True, allow_nan=False)
            buckets[label].add(row.case_id)
        return {key: {"all_cases": table(sorted(ids)),
                      "common_complete_cases": table(sorted(ids.intersection(complete)))}
                for key, ids in sorted(buckets.items())}

    return {"n_cases": len(case_ids), "n_rows": len(rows),
            "all_cases": table(case_ids), "common_complete_case_ids": complete,
            "n_excluded_from_common": len(case_ids) - len(complete),
            "common_complete_cases": table(complete),
            "by_noise_and_requested_snr": {
                key: {"all_cases": table(sorted(ids)),
                      "common_complete_cases": table(sorted(ids.intersection(complete)))}
                for key, ids in sorted(buckets.items())},
            "by_requested_snr": grouped(("requested_snr_db",)),
            "by_noise_type": grouped(("noise_type",)),
            "aggregation": "mean finite calls within case; macro mean over cases; times median within case then macro mean",
            "uncertainty": "Population SD describes these cases only; no independence/CI claim for crops sharing sources.",
            "note": "Noisy copy time is not denoising latency; do not rank unpaired means."}


def write_reports(output_dir: Path, rows, method_ids, measured_runs):
    # Validate/serialize trước khi mở output để lỗi input không để lại nửa report.
    summary = summarize(rows, method_ids, measured_runs)
    payloads = [asdict(row) for row in rows]
    encoded_rows = [json.dumps(payload, ensure_ascii=False, allow_nan=False) for payload in payloads]
    destinations = [output_dir / name for name in ("rows.jsonl", "rows.csv", "summary.json")]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Report destinations must be new files.")
    with (output_dir / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for encoded in encoded_rows:
            stream.write(encoded + "\n")
    with (output_dir / "rows.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["case_id", "method_id", "run_index", "sample_rate", "n_samples",
                  "status", "error", "elapsed_seconds", "output_waveform_sha256", "method_config", "case_metadata"]
        fields += [f"{name}_{suffix}" for name in METRICS for suffix in ("value", "status")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for payload in payloads:
            flat = {key: payload[key] for key in fields if key in payload}
            for key in ("method_config", "case_metadata"):
                flat[key] = json.dumps(payload[key], ensure_ascii=False, allow_nan=False)
            for metric in METRICS:
                for suffix in ("value", "status"):
                    flat[f"{metric}_{suffix}"] = payload[metric][suffix]
            writer.writerow(flat)
    write_json_new(output_dir / "summary.json", summary)
    return summary
```

**RTF — Real-Time Factor** = elapsed seconds / audio duration seconds. Với audio 4 giây, xử lý 0,2 giây → RTF 0,05. Đây chỉ là ví dụ số học. RTF <1 của xử lý offline chưa chứng minh microphone streaming hoạt động: app hiện chưa có streaming, buffering, I/O latency hoặc deadline tests.

Thêm file test tổng hợp **sau chặng F**:

<!-- tutorial-file: tests/test_evaluation_reporting.py -->
```python
from dataclasses import replace
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.metrics import MetricValue
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark
from speech_enhancement.evaluation.reporting import summarize, write_reports


def sample_rows():
    class Identity:
        def enhance(self, audio, *, noise_reference=None):
            return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "identity")
    a = AudioBuffer(np.array([1, -1], np.float32), 16000)
    b = AudioBuffer(np.array([1.5, -.5], np.float32), 16000)
    cases = [BenchmarkCase(key, b, a) for key in ("a", "b")]
    return run_benchmark(cases, {"identity": Identity()}, method_configs={"identity": {}}, measured_runs=2)


def test_macro_case_first_and_failure_counts():
    rows = sample_rows()
    # Case a có 2 repeats = 0; case b chỉ 1 finite repeat = 10.
    # Mean theo 3 calls sẽ là 3.33; macro theo 2 cases phải là 5.
    rows[2] = replace(rows[2], snr_improvement_db=MetricValue(10., "finite"))
    rows[3] = replace(rows[3], status="error", elapsed_seconds=None,
                      snr_improvement_db=MetricValue(None, "not_computed"))
    result = summarize(rows, ["identity"], 2)
    assert result["all_cases"]["identity"]["snr_improvement_db"]["macro_mean_db"] == 5
    assert result["all_cases"]["identity"]["execution_counts"]["error"] == 1
    assert result["common_complete_case_ids"] == ["a"]


def test_perfect_not_zero_and_exclusive_serialization(tmp_path):
    rows = sample_rows()
    rows[0] = replace(rows[0], output_snr_db=MetricValue(None, "positive_infinity"),
                      snr_improvement_db=MetricValue(None, "nonfinite_operand"))
    write_reports(tmp_path, rows, ["identity"], 2)
    payload = json.loads((tmp_path / "rows.jsonl").read_text().splitlines()[0])
    assert payload["output_snr_db"] == {"value": None, "status": "positive_infinity"}
    with pytest.raises(FileExistsError):
        write_reports(tmp_path, rows, ["identity"], 2)


def test_paired_cases_missing_rows_and_population_spread():
    a = sample_rows()
    b = [replace(row, method_id="other") for row in a]
    b[-1] = replace(b[-1], status="error", elapsed_seconds=None)
    result = summarize(a + b, ["identity", "other"], 2)
    assert result["common_complete_case_ids"] == ["a"]
    missing = summarize(a + b[:-1], ["identity", "other"], 2)
    assert missing["all_cases"]["other"]["n_missing_rows"] == 1
    assert missing["all_cases"]["identity"]["output_snr_db"]["case_population_std_db"] == 0


def test_duplicate_report_rows_rejected_before_writing(tmp_path):
    rows = sample_rows()
    with pytest.raises(ValueError, match="Duplicate"):
        write_reports(tmp_path, rows + [rows[0]], ["identity"], 2)
    assert not list(tmp_path.iterdir())


def test_no_complete_cases_still_produces_honest_charts(tmp_path):
    from speech_enhancement.evaluation.charts import export_charts
    rows = [replace(row, status="error", elapsed_seconds=None) for row in sample_rows()]
    summary = summarize(rows, ["identity"], 2)
    export_charts(tmp_path, rows, ["identity"], summary)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4
    data = json.loads((tmp_path / "figures/data.json").read_text())
    assert data["common_complete_case_ids"] == []
```

Lệnh test lúc này:

```bash
python -B -m pytest -q tests/test_evaluation_runner.py tests/test_evaluation_reporting.py -W error
```

## 10. Chặng G — ghép dữ liệu M5 và methods thật

Tới đây runner không cần sửa khi thay Identity bằng DSP/neural. Script bên ngoài chịu trách nhiệm đọc manifest, kiểm tra WAV/hash, tạo instances và lưu cấu hình. **Hash SHA-256** là dấu vân tay bytes của file: so hash giúp phát hiện file khác bản đã ghi, không chứng minh nguồn gốc/licensing hoặc speaker identity.

`manifests/m5_pilot/` chỉ có metadata, không có audio. Dùng dataset root thật có `mixtures.jsonl`, `sources.jsonl`, `pairs/`. Chạy CLI `--verify-only` M5 trước khi ghép theo [handoff](m8_handoff.md). Trong script dưới, từng cặp clean/noisy còn được kiểm tra hash, mono, 16 kHz và length; không lén downmix/resample để giấu lỗi dữ liệu.

`noise_path` trong M5 là **scaled ground-truth component**: chỉ dùng data audit/training hoặc kiểm tra mixer. Không dùng làm manual profile trong benchmark. Manual profile là quan sát noise-only riêng trong cùng điều kiện; muốn đánh giá manual thì lập một experiment khác có provenance, không so lẫn với neural không nhận profile.

**File hiện có** `examples/evaluate_m5.py`. Đọc theo các function: `load_cases` chuẩn bị dữ liệu; `build_methods` tạo thuật toán; `main` ghép chúng. Không cần hiểu neural layers để viết runner.

<!-- tutorial-file: examples/evaluate_m5.py -->
```python
"""Benchmark waveform: default validation; final test cần config đã freeze + --final-test.

Chạy từ root bằng Conda speech-enhancement. Không train hoặc sửa source WAV.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

# Process CLI riêng: đặt trước mọi NumPy/Torch import. Không sửa môi trường hệ thống.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import soundfile as sf

from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark, waveform_sha256
from speech_enhancement.evaluation.reporting import write_json_new, write_reports
from speech_enhancement.methods.spectral_subtraction import SpectralSubtractionConfig, SpectralSubtractionDenoiser
from speech_enhancement.methods.wiener import WienerConfig, WienerDenoiser
from speech_enhancement.transforms.stft import STFTConfig
from speech_enhancement.noise.estimation import NoiseEstimationConfig


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes dataset root.")
    return path


def load_cases(root, split, limit):
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer.")
    mixtures = [r for r in read_jsonl(root / "mixtures.jsonl") if r["split"] == split]
    mixtures.sort(key=lambda row: row["case_id"])
    if len({r["case_id"] for r in mixtures}) != len(mixtures):
        raise ValueError("Duplicate case IDs in manifest.")
    if limit:
        mixtures = mixtures[:limit]
    if not mixtures:
        raise ValueError("No cases selected.")
    source_rows = read_jsonl(root / "sources.jsonl")
    sources = {r["source_id"]: r for r in source_rows}
    if len(sources) != len(source_rows):
        raise ValueError("Duplicate source IDs in manifest.")
    cases = []
    for row in mixtures:
        pair = {}
        for role in ("noisy", "clean"):
            path = inside(root, row[f"{role}_path"])
            if file_hash(path) != row[f"{role}_sha256"]:
                raise ValueError(f"Hash mismatch: {path}")
            info = sf.info(path)
            if (info.channels, info.samplerate, info.frames) != (1, 16000, row["n_samples"]):
                raise ValueError("Expected native mono 16 kHz WAV with manifest length.")
            if row["sample_rate"] != 16000:
                raise ValueError("Manifest sample rate mismatch.")
            pair[role] = load_wav(path, target_sample_rate=None)
        noise_source, clean_source = sources[row["noise_source_id"]], sources[row["clean_source_id"]]
        if noise_source["split"] != split or clean_source["split"] != split:
            raise ValueError("Source split mismatch.")
        metadata = dict(row)
        metadata["noise_type"], metadata["clean_group"] = noise_source["group_id"], clean_source["group_id"]
        # noise_path còn trong metadata để truy vết, tuyệt đối không load làm profile.
        cases.append(BenchmarkCase(row["case_id"], pair["noisy"], pair["clean"],
                                   noise_reference=None, metadata=metadata))
    return cases


class NoisyBaseline:
    """Copy input để làm baseline chất lượng; copy time không phải denoise speed."""
    def enhance(self, audio, *, noise_reference=None):
        return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "noisy")


def build_methods(checkpoint, options=None):
    options = options or {}
    if set(options) - {"stft", "noise_estimation", "spectral_subtraction", "wiener"}:
        raise ValueError("Unknown method configuration keys.")
    stft = STFTConfig(**options.get("stft", {}))
    noise = NoiseEstimationConfig(**options.get("noise_estimation", {}))
    subtraction = SpectralSubtractionConfig(stft=stft, noise=noise,
                                            **options.get("spectral_subtraction", {}))
    wiener = WienerConfig(stft=stft, noise=noise, **options.get("wiener", {}))
    methods = {"noisy": NoisyBaseline(),
               "spectral_subtraction": SpectralSubtractionDenoiser(subtraction),
               "wiener": WienerDenoiser(wiener)}
    configs = {"noisy": {"is_passthrough_baseline": True, "timing_kind": "copy_only"},
               "spectral_subtraction": subtraction.to_dict(), "wiener": wiener.to_dict()}
    if checkpoint is not None:
        import torch
        from speech_enhancement.methods.neural import NeuralSpectralMaskDenoiser
        torch.set_num_threads(1)
        method = NeuralSpectralMaskDenoiser(checkpoint, frame_batch_size=512)
        if method.features.stft.sample_rate != 16000 or method.features.stft != stft:
            raise ValueError("Benchmark requires the same 16 kHz STFT configuration.")
        metadata_path = checkpoint / "metadata.json"
        configs["neural_spectral_masking"] = {
            "checkpoint_metadata": json.loads(metadata_path.read_text(encoding="utf-8")),
            "metadata_sha256": file_hash(metadata_path),
            "weights_sha256": file_hash(checkpoint / "weights.pt"),
            "frame_batch_size": 512, "device": "cpu", "torch_num_threads": torch.get_num_threads(),
        }
        methods["neural_spectral_masking"] = method
    return methods, configs


def cpu_description():
    path = Path("/proc/cpuinfo")
    if path.exists():
        return next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                     if line.startswith("model name")), platform.processor())
    return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--limit", type=int, help="0 means all selected split")
    parser.add_argument("--warmup-runs", type=int)
    parser.add_argument("--measured-runs", type=int)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if config and config.get("schema") != "waveform-evaluation-v1":
        parser.error("Unknown evaluation config schema")
    if config.get("device", "cpu") != "cpu" or config.get("native_thread_request", 1) != 1:
        parser.error("This CPU protocol uses native thread request 1")
    for key, default in (("split", "validation"), ("limit", 3), ("warmup_runs", 0), ("measured_runs", 1)):
        if getattr(args, key) is None:
            setattr(args, key, config.get(key, default))
    for key in ("dataset_root", "checkpoint"):
        if getattr(args, key) is None and config.get(key):
            setattr(args, key, Path(config[key]))
    if args.dataset_root is None:
        parser.error("--dataset-root or config dataset_root is required")
    if type(args.limit) is not int or args.limit < 0 or type(args.warmup_runs) is not int or args.warmup_runs < 0 or type(args.measured_runs) is not int or args.measured_runs < 1:
        parser.error("Invalid limit/warm-up/repeat counts")
    if args.split == "test" and not (args.final_test and args.limit == 0 and args.checkpoint
                                     and args.warmup_runs == 1 and args.measured_runs == 5
                                     and args.config):
        parser.error("Test requires frozen full protocol: --config PATH --final-test, all cases, checkpoint, warmup 1/repeats 5")
    if args.final_test and args.split != "test":
        parser.error("--final-test is only for --split test")
    if args.final_test and not all(config.get(key) for key in
                                  ("expected_manifest_hashes", "expected_checkpoint_hashes",
                                   "method_parameters", "method_order")):
        parser.error("Final test config must freeze manifests/checkpoint/methods")

    root = args.dataset_root.resolve()
    manifest_hashes = {name: file_hash(root / name) for name in
                       ("mixtures.jsonl", "sources.jsonl", "run.json", "split_audit.json")}
    expected = config.get("expected_manifest_hashes")
    if expected and expected != manifest_hashes:
        raise ValueError("Dataset manifests differ from frozen config.")
    cases = load_cases(root, args.split, args.limit)
    if args.split == "test" and (len(cases) != 45 or Counter(
        case.metadata["requested_snr_db"] for case in cases
    ) != {0.: 15, 5.: 15, 10.: 15}):
        raise ValueError("Final pilot must contain all 45 cases with 15 per SNR.")
    setup_start = perf_counter()
    methods, configs = build_methods(args.checkpoint, config.get("method_parameters"))
    setup_seconds = perf_counter() - setup_start
    expected_checkpoint = config.get("expected_checkpoint_hashes")
    if expected_checkpoint:
        actual = {name: file_hash(args.checkpoint / name) for name in expected_checkpoint}
        if expected_checkpoint != actual:
            raise ValueError("Checkpoint differs from frozen config.")
    if config.get("method_order") and list(methods) != config["method_order"]:
        raise ValueError("Method order differs from frozen config.")
    output_parent = Path("results/evaluation")
    output_parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{args.split}-", dir=output_parent))
    selected = {}
    for case in cases:
        key = (case.metadata["noise_type"], case.metadata["requested_snr_db"])
        selected.setdefault(key, case.case_id)
    selected_ids = set(selected.values())
    captured = {}

    def capture(case, method_id, run_index, result):
        # Giữ run 0 của TẤT CẢ cases để audit, chỉ chọn previews bằng metadata.
        # Copy/I/O không nằm trong timer. Ghi WAV sau khi toàn bộ đo hoàn tất.
        if run_index == 0:
            captured[(case.case_id, method_id)] = AudioBuffer(
                result.audio.samples.copy(), result.audio.sample_rate
            )

    code_root = Path(__file__).resolve().parents[1]
    source_paths = [*code_root.glob("src/**/*.py"), *code_root.glob("examples/*.py"),
                    *code_root.glob("tests/*.py"), code_root / "pyproject.toml"]
    source_hashes = {str(path.relative_to(code_root)): file_hash(path) for path in source_paths}
    run_metadata = {
        "schema": "waveform-evaluation-run-v1", "status": "started", "argv": sys.argv[1:],
        "system_utc_started": datetime.now(timezone.utc).isoformat(),
        "protocol_prepared_client_date": config.get("prepared_client_date"),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "machine": platform.machine(), "processor": cpu_description(), "logical_cpu_count": os.cpu_count(),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
        "native_thread_requests": {key: os.environ[key] for key in
                                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "thread_note": "Environment requests do not prove every native pool used exactly one thread.",
        "dataset_root": str(root), "split": args.split, "manifest_hashes": manifest_hashes,
        "case_ids": [c.case_id for c in cases], "case_metadata": {c.case_id: dict(c.metadata) for c in cases},
        "method_order": list(methods), "method_configs": configs, "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs, "device": "cpu", "noise_reference": None,
        "setup_seconds_excluded": setup_seconds,
        "preview_case_ids": sorted(selected_ids), "preview_run_index": 0,
        "metric_policy": "full_recording_waveform_snr_no_alignment_no_normalization_v1",
        "timing_boundary": "enhance_only; exclude I/O/setup/copies/metrics/plots",
        "source_sha256": source_hashes, "git_revision": None,
        "revision_note": "Source hashes identify this uncommitted checkout; no commit is fabricated.",
        "frozen_config": config, "frozen_config_sha256": file_hash(args.config) if args.config else None,
    }
    write_json_new(output / "started.json", run_metadata)
    rows = run_benchmark(cases, methods, method_configs=configs,
                         warmup_runs=args.warmup_runs, measured_runs=args.measured_runs,
                         on_result=capture)
    if len(rows) != len(cases) * len(methods) * args.measured_runs:
        raise RuntimeError("Incomplete benchmark row count.")
    summary = write_reports(output, rows, list(methods), args.measured_runs)
    waveforms = output / "waveforms"
    waveforms.mkdir()
    output_index = []
    for number, case in enumerate(cases):
        for method in methods:
            audio = captured.get((case.case_id, method))
            if audio is None:
                continue
            path = waveforms / f"case-{number:03d}-{method}.wav"
            save_wav(path, audio)
            row = next(r for r in rows if (r.case_id, r.method_id, r.run_index) == (case.case_id, method, 0))
            if waveform_sha256(audio) != row.output_waveform_sha256:
                raise RuntimeError("Captured output differs from measured row.")
            output_index.append({"case_id": case.case_id, "method_id": method, "run_index": 0,
                                 "path": str(path.relative_to(output)), "file_sha256": file_hash(path),
                                 "waveform_sha256": row.output_waveform_sha256})
    write_json_new(output / "outputs.json", output_index)
    from speech_enhancement.evaluation.preview import export_previews
    from speech_enhancement.evaluation.charts import export_charts
    export_previews(output, cases, captured, sorted(selected_ids), list(methods))
    export_charts(output, rows, list(methods), summary)
    # Đối chiếu lại nguồn sau run; không tuyên bố thành công nếu source/input đã đổi.
    for case in cases:
        for role in ("clean", "noisy"):
            if file_hash(inside(root, case.metadata[f"{role}_path"])) != case.metadata[f"{role}_sha256"]:
                raise RuntimeError("Input WAV changed during benchmark.")
    if any(file_hash(code_root / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("Source code changed during benchmark.")
    if any(file_hash(root / name) != digest for name, digest in manifest_hashes.items()):
        raise RuntimeError("Manifest changed during benchmark.")
    if args.checkpoint is not None:
        neural_config = configs["neural_spectral_masking"]
        if (file_hash(args.checkpoint / "weights.pt") != neural_config["weights_sha256"]
                or file_hash(args.checkpoint / "metadata.json") != neural_config["metadata_sha256"]):
            raise RuntimeError("Checkpoint changed during benchmark.")
    run_metadata["status"] = "completed_with_failures" if any(r.status != "ok" for r in rows) else "completed"
    run_metadata["execution_counts"] = dict(Counter(r.status for r in rows))
    run_metadata["n_common_complete_cases"] = len(summary["common_complete_case_ids"])
    run_metadata["system_utc_completed"] = datetime.now(timezone.utc).isoformat()
    write_json_new(output / "run.json", run_metadata)
    print(output.resolve())
    print(run_metadata["execution_counts"])


if __name__ == "__main__":
    main()
```

Script mặc định không tạo neural instance nếu không có checkpoint: bạn phát triển được phần DSP khi máy chưa cài Torch. Khi final comparison, checkpoint là bắt buộc. Test guard trong CLI là nhắc quy trình, không thay việc hai người review protocol.

Native thread environment variables là yêu cầu tới thư viện tương ứng, không chứng minh mọi backend đều tuân thủ. Torch threads được đọc lại. Ghi thêm model CPU/RAM/power mode/background load trong phần phương pháp báo cáo nếu `platform.processor()` rỗng. Timing chỉ so trực tiếp trên cùng máy; không xếp hạng hai methods đo ở hai máy khác nhau.

## 11. Chặng H — plots và nghe đúng output đã đo

**Spectrogram** là hình biểu diễn độ lớn các thành phần tần số theo thời gian. Hình sạch hơn không tự chứng minh speech dễ hiểu hơn. Cần cùng amplitude range ở waveform và cùng reference/color range ở spectrogram. Không autoscale mỗi method rồi suy rằng màu sáng/tối là so sánh trực tiếp.

**File hiện có** `preview.py`. File này là reporting tùy chọn có Matplotlib; metrics/runner không import nó. Raw outputs giữ nguyên. Listening copies dùng **một gain chung** cho toàn bộ signals trong cùng case để tránh clipping khi nghe; gain đó không đi vào SNR.

<!-- tutorial-file: src/speech_enhancement/evaluation/preview.py -->
```python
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
```

`raw.wav` là tín hiệu dùng để đối chiếu metrics; `listening.wav` chỉ phục vụ phát audio. Một peak >1 có thể tồn tại trong raw FLOAT WAV; không clip để tính SNR. Spectrogram range cố định có thể bão hòa phần ngoài range; ghi rõ điều đó khi phân tích.

Chọn cases bằng metadata đã định trước; giữ nguyên cả khi method fail hoặc nghe tệ. Không thay case xấu bằng case đẹp. Khi nghe, lưu bảng nhận xét có case ID, người nghe, điều kiện tai nghe, thứ tự phát và nhận xét riêng về:

| Tiêu chí | Gợi ý ghi nhận |
| --- | --- |
| Noise còn lại | Còn liên tục, lốp bốp, hoặc xuất hiện musical noise? |
| Speech distortion | Âm đầu/cuối từ có mất? Giọng có bị mỏng, nghẹt, rung? |
| Intelligibility | Có dễ nhận biết nội dung lời nói hơn không? |
| Preference | Người nghe thích bản nào, có đánh đổi nào? |

Có thể che tên method và xáo thứ tự bằng seed lưu lại để giảm thiên kiến. Nếu chỉ hai thành viên nghe vài clips, gọi đó là **informal listening notes**, không gọi là MOS chuẩn hoặc perceptual study. Không có người nghe thì ghi “chưa thực hiện”, không biến GUI PlayingState thành bằng chứng nghe tốt.

## 12. Chặng I — chạy lần lượt, đừng nhảy thẳng vào final test

Sau khi tạo xong files, chạy lại hai nhóm tests của bạn. Tiếp đó kiểm tra dataset bằng CLI **đã có**:

```bash
python -B examples/m5_prepare_dataset.py --verify-only data/m5/2026-12-11-pilot
```

Chạy **script hiện có** trên validation trước, chưa cần ML:

```bash
python -B examples/evaluate_m5.py --dataset-root data/m5/2026-12-11-pilot --split validation --limit 3
```

Expected structure, không phải score đã được đo trong M8:

```text
results/evaluation/validation-<tên duy nhất>/
  started.json       # setup/protocol trước khi đo
  rows.jsonl         # 3 cases × 3 entries (Noisy + 2 DSP) × 1 repeat = 9 rows
  rows.csv
  summary.json
  previews/          # run 0, đúng các cases chọn trước
    index.json
    ...raw.wav / ...listening.wav / ...waveform.png / ...spectrogram.png
  run.json           # chỉ ghi khi hoàn tất reporting/previews
```

Thêm neural sau khi cài/check optional ML theo handoff:

```bash
python -B examples/evaluate_m5.py --dataset-root data/m5/2026-12-11-pilot --split validation --limit 3 --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002
```

Lúc này 3 × 4 × 1 = 12 raw rows. `Noisy` Improvement gần 0 khi input SNR hữu hạn. Không đặt expected score cho ba denoisers; có thể có Improvement âm. Kiểm tra một case bằng cách đọc `raw.wav` đã lưu và gọi `snr_db(clean, raw_output)` để đối chiếu row `run_index=0`, không chạy inference lần nữa để giả định output giống hệt.

Trước final run: kiểm tra model hash, manifest hash, configs, timer boundary, thử cố ý làm lỗi output/paths, và review bảng nhóm/counters. Cả hai chốt protocol bằng một file cấu hình/biên bản review có ngày và case IDs; script `started.json` giữ snapshot thực chạy. Bổ sung commit ID thật nếu đã có commit, không bịa một revision.

**Chỉ sau khi framework đã được review**, final command cho thành viên 2 thực hiện:

```bash
python -B examples/evaluate_m5.py --config configs/evaluation_pilot.json --final-test
```

Expected **row count**, không phải kết quả chất lượng: 45 × 4 × 5 = **900 rows**. Warm-up không tạo thêm rows. Raw rows vẫn đủ 900 khi từng method call lỗi vì runner giữ failure rows; lỗi đọc dữ liệu/setup/reporting có thể dừng toàn run, khi đó thiếu `run.json` hoàn tất. Không coi một folder dang dở là benchmark thành công. Chọn run mới để thử lại, giữ folder cũ phục vụ debug.

M8 ban đầu không chạy final command. Đợt triển khai sau M8 dùng [frozen config](../configs/evaluation_pilot.json); kết quả thực đo và giới hạn được ghi trong [evaluation_results.md](evaluation_results.md). Không retune theo test scores.

### Test tích hợp trước khi dùng speech thật

**File hiện có** file test sau khi hoàn thành G–H. Test tạo WAV/manifest giả trong `tmp_path`, không đụng dữ liệu M5 thật. Seed giữ noise giả ổn định; đoạn 4096 samples đủ dài cho DSP defaults. Optional neural test cần biến môi trường `M8_TUTORIAL_CHECKPOINT` trỏ tới folder checkpoint thật; thiếu thì pytest ghi `skipped`, không phải neural đã pass.

<!-- tutorial-file: tests/test_evaluation_integration.py -->
```python
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from speech_enhancement.audio import save_wav
from speech_enhancement.core.contracts import AudioBuffer
from speech_enhancement.evaluation.runner import run_benchmark


SCRIPT = Path(__file__).resolve().parents[1] / "examples/evaluate_m5.py"
spec = importlib.util.spec_from_file_location("tutorial_composition", SCRIPT)
composition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(composition)


def fake_dataset(root):
    root.mkdir()
    rng = np.random.default_rng(7)
    time = np.arange(4096) / 16000
    speech = (.1 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    speech[:1024] = 0  # Khoảng nghỉ để automatic estimator có noise-dominant frames.
    noisy = (speech + rng.normal(0, .03, time.size)).astype(np.float32)
    row = {"case_id": "validation-000000", "split": "validation", "requested_snr_db": 5.,
           "n_samples": len(speech), "sample_rate": 16000,
           "noise_source_id": "noise:fake", "clean_source_id": "clean:fake"}
    for role, samples in (("clean", speech), ("noisy", noisy)):
        path = root / f"{role}.wav"
        save_wav(path, AudioBuffer(samples, 16000))
        row[f"{role}_path"] = path.name
        row[f"{role}_sha256"] = composition.file_hash(path)
    # requested_snr_db là metadata giả để test schema/grouping, không claim mixer đạt 5 dB.
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    sources = [{"source_id": row[f"{role}_source_id"], "split": "validation", "group_id": role}
               for role in ("clean", "noise")]
    (root / "sources.jsonl").write_text("\n".join(map(json.dumps, sources)) + "\n", encoding="utf-8")
    for name in ("run.json", "split_audit.json"):
        (root / name).write_text("{}\n", encoding="utf-8")
    return row


def test_synthetic_actual_dsp_runner(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    cases = composition.load_cases(root, "validation", 0)
    methods, configs = composition.build_methods(None)
    rows = run_benchmark(cases, methods, method_configs=configs)
    assert len(rows) == 3 and all(row.status == "ok" for row in rows)
    assert rows[0].snr_improvement_db.value == pytest.approx(0, abs=1e-12)


def test_loader_rejects_corruption_and_path_escape(tmp_path):
    root = tmp_path / "data"
    row = fake_dataset(root)
    row["noisy_sha256"] = "0" * 64
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash mismatch"):
        composition.load_cases(root, "validation", 0)
    with pytest.raises(ValueError, match="escapes"):
        composition.inside(root, "../outside.wav")


@pytest.mark.parametrize("fault", ["stereo", "rate", "length"])
def test_loader_rejects_native_header_mismatch(tmp_path, fault):
    import soundfile as sf
    root = tmp_path / "data"
    row = fake_dataset(root)
    signal = np.ones((4096, 2) if fault == "stereo" else (4095 if fault == "length" else 4096,),
                     dtype=np.float32)
    sf.write(root / "noisy.wav", signal, 8000 if fault == "rate" else 16000, subtype="FLOAT")
    row["noisy_sha256"] = composition.file_hash(root / "noisy.wav")
    (root / "mixtures.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="native mono"):
        composition.load_cases(root, "validation", 0)


def test_metrics_runner_import_without_gui_or_torch():
    script = (
        "import sys; import speech_enhancement.evaluation.metrics; "
        "import speech_enhancement.evaluation.runner; "
        "assert 'torch' not in sys.modules; assert 'PySide6' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True, capture_output=True, text=True)


def test_cli_reports_previews_and_blocks_accidental_test(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    command = [sys.executable, "-B", str(SCRIPT), "--dataset-root", str(root)]
    completed = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    output = Path(completed.stdout.splitlines()[0])
    rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(row["status"] == "ok" for row in rows)
    assert json.loads((output / "run.json").read_text())["status"] == "completed"
    previews = json.loads((output / "previews/index.json").read_text())
    assert previews[0]["missing_methods"] == []
    assert len(list((output / "previews").glob("*-raw.wav"))) == 4
    assert len(list((output / "previews").glob("*.png"))) == 8
    rejected = subprocess.run(command + ["--split", "test"], cwd=tmp_path,
                              text=True, capture_output=True)
    assert rejected.returncode != 0 and "frozen full protocol" in rejected.stderr
    report_script = SCRIPT.with_name("evaluation_report.py")
    report = subprocess.run([sys.executable, "-B", str(report_script), "--run-dir", str(output)],
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    audited = json.loads(report.stdout)
    assert audited["passed"] and audited["n_saved_run0_wavs_checked"] == 3
    assert audited["n_rows_independently_recomputed"] == 3
    assert "1 cases / 3 measured rows" in (output / "report.md").read_text()


@pytest.mark.skipif(not os.environ.get("M8_TUTORIAL_CHECKPOINT"), reason="Optional checkpoint not supplied")
def test_optional_actual_neural_uses_same_runner(tmp_path):
    root = tmp_path / "data"
    fake_dataset(root)
    cases = composition.load_cases(root, "validation", 0)
    methods, configs = composition.build_methods(Path(os.environ["M8_TUTORIAL_CHECKPOINT"]))
    rows = run_benchmark(cases, methods, method_configs=configs, warmup_runs=1, measured_runs=2)
    assert len(rows) == 8 and all(row.status == "ok" for row in rows)
    assert {row.method_id for row in rows} == set(methods)
```

Chạy targeted tests sau khi tạo đủ files:

```bash
python -B -m pytest -q tests/test_evaluation_runner.py tests/test_evaluation_reporting.py tests/test_evaluation_integration.py -W error
```

Integration pass chỉ xác nhận modules ghép được và outputs hợp contract; không khẳng định DSP/neural tốt hơn noisy. Hãy thêm tests cho loader từ chối stereo/wrong rate/length và output callback/report failures khi phát triển tiếp.

## 13. Đọc báo cáo và viết kết luận

Thứ tự đọc: `run.json` → counts/statuses → common complete cases → bảng nhóm → raw rows lỗi/tệ → plots/listening. Mean không đủ nếu bỏ qua failure rate và case selection.

Báo cáo cuối tối thiểu cần:

1. **Phương pháp:** dataset/version/hashes, custom split, số cases/duration, method configs/checkpoint, CPU/threads/packages, timer và metric formula/status policy.
2. **Framework checks:** tests đã chạy và kết quả thật; phân biệt synthetic kiểm tra code với speech đánh giá hiệu năng.
3. **Chất lượng:** bảng Noisy/SS/Wiener/Neural với input/output SNR, Improvement; số finite/undefined/+infinity/failures, common-case count; không xếp hạng từ tập cases khác nhau.
4. **Theo điều kiện:** bảng hoặc plot theo requested SNR và noise label, cùng số cases; giữ Improvement âm.
5. **Thời gian:** mean của per-case medians, raw repeats hoặc khoảng min/max để thấy dao động, RTF; không xếp Noisy copy time như denoiser.
6. **Ví dụ và giới hạn:** các cases chọn trước, failures và worst Improvements dùng để phân tích sau tổng hợp (ghi rõ đó là lựa chọn sau khi xem kết quả); listening status và scope đúng thực tế.

Plot gợi ý: scatter per-case Improvement theo method (thấy cả điểm âm); grouped bars theo SNR/noise kèm n; boxplot raw/per-case latency kèm giải thích repeat unit. Không vẽ error bars mang nghĩa confidence interval nếu chưa có protocol thống kê phù hợp.

Pilot này chỉ có 45 test mixtures, hai noise source files ở test, custom split từ upstream **training**, không phải official MS-SNSD test. Filename grouping/hash audit giúp giảm một số leakage nhưng speaker/original-recording identity chưa xác minh; 45 cases không phải 45 người độc lập. Không dùng naive confidence interval coi các crops cùng nguồn là samples độc lập. Dataset nhỏ, noise coverage hẹp, giấy phép từng original source chưa ánh xạ đầy đủ: không suy rộng sang mọi môi trường/người nói.

M6 validation **mask MSE** đo lỗi mask trong training; waveform SNR đo residual trong miền thời gian; listening đo trải nghiệm nghe. Ba loại bằng chứng trả lời các câu hỏi khác nhau. Không dùng loss giảm để kết luận Neural thắng DSP.

## 14. Nếu gặp lỗi, kiểm tra đâu trước?

| Triệu chứng | Kiểm tra/giải thích |
| --- | --- |
| `ModuleNotFoundError` evaluation | Kiểm tra đã nhận checkout mới có Evaluation và chọn đúng interpreter/editable install chưa |
| Không có audio/checkpoint sau clone | Git ignore data/artifacts; nhận riêng hoặc tái tạo theo M5/M6, không sửa relative path để trỏ tới metadata thay audio |
| SNR Identity khác input | Có normalize, resample, crop, đổi gain hoặc dùng sai cặp clean/noisy không? |
| `null` trong JSON | Đọc status, không tự thay bằng 0; zero clean/perfect/error có ý nghĩa khác nhau |
| DSP không chạy tín hiệu 4 samples | Metric test có thể rất ngắn; DSP automatic cần đủ complete frames, dùng synthetic dài ít nhất 1024 samples ở defaults |
| Neural từ chối profile | Benchmark chung phải `noise_reference=None`, không gửi `noise_path` từ M5 |
| Method sau nhận input khác | Có mutation? Runner phải copy từng call và ghi invalid output, không chỉ copy một lần cho mọi methods |
| Timing lần đầu rất chậm | Constructor/checkpoint load có lọt vào timer không? Có warm-up, background load hoặc threads khác nhau không? |
| Mean đẹp nhưng nhiều failures | Xem all-case counters và common complete cases; không bỏ hàng lỗi |
| SoundFile/plot báo path đã tồn tại | Chọn run mới; không xóa/ghi đè kết quả cũ để làm lệnh chạy được |
| Hình sạch nhưng speech mất | SNR không đủ; xem speech residual, nghe clips chọn trước và ghi distortion |

## 15. Checklist bàn giao và tự kiểm tra

| Chặng | Thành viên 2 làm | Bằng chứng để thành viên 1 review |
| --- | --- | --- |
| A–C | Metrics/schemas/timer | Tính tay, edge statuses, fake clock; không cần real DSP |
| D–F | Generic runner/reporting | Identity/mocks, mutation/failure/repeat/snapshot/aggregation tests |
| G–H | Composition/data/preview | Validation run, hashes, đủ raw rows, đúng outputs đã đo |
| I | Freeze rồi chạy final | Protocol trước test, 900 rows/counters, configs/runtime, plots/listening status |
| Report | Giải thích kết quả | Phân biệt code correctness, measured quality và phạm vi suy rộng |

Source thật đã có: metrics/runner không kéo Qt/Torch; GUI dùng shared metrics/timing. Nút clean reference chỉ phục vụ phép đo, không đi vào inference. Quy trình integration/tests và giới hạn thực tế được ghi ở báo cáo triển khai. GUI không cần clean để denoise; reference metrics chỉ hiển thị khi có paired clean hợp lệ. Giữ core contract và algorithms hiện có.

Tự trả lời trước khi nhận phần Evaluation là “done”:

1. Vì sao SilentDenoiser có thể Improvement dương? Bạn cần thêm bằng chứng nào trước khi gọi nó tốt?
2. Một method lỗi ở 5 cases khó. Vì sao mean trên 40 cases còn lại không xếp hạng trực tiếp với method chạy đủ 45?
3. Vì sao `noise_path` không được truyền vào `noise_reference`, dù ta có sẵn file noise?
4. Vì sao 5 repeats không làm số lượng speech cases tăng gấp 5?

Đọc tutorial giúp hiểu implementation; tự trả lời câu hỏi và giải thích số liệu mới kiểm tra được mức độ nắm vững. Source/tests/benchmark hiện có và bằng chứng thực chạy được ghi ở [báo cáo kết quả](evaluation_results.md), tách khỏi ledger reference checks M8 ban đầu.
