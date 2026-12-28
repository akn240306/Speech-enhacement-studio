# M2 — Noise estimation và Spectral Subtraction

Ngày thực hiện: 2026-12-10. Chủ dự án duyệt kế hoạch cụ thể trước khi tạo source/chạy tests. M2 dùng environment M1; không cài thêm dependencies. M3 cần review và approval riêng.

Đây là bản ghi tại thời điểm M2. Sau approval tiếp theo, [phần DSP M3](m3_wiener.md) đã có Wiener/comparison demo; runner integration còn chờ Evaluation. Kết quả M2 bên dưới được giữ làm lịch sử verification.

## 1. Goal

Tạo denoiser đầu tiên, có thể được gọi từ Python, demo và benchmark runner sau này:

```text
AudioBuffer noisy ──→ STFT ──→ power + noise estimate ──→ amplitude gain
                              ↑                            ↓
AudioBuffer observed profile ─┘ optional          gain × noisy complex STFT
                                                           ↓
                                             iSTFT → EnhancementResult
```

Interface chung vẫn ở mức waveform. Noise estimator nhận STFT bên trong thuật toán, không biến STFT thành yêu cầu của `Denoiser`, GUI hoặc Evaluation.

## 2. Intuition and Theory

### Additive model và giới hạn phép trừ

Mô hình đầu vào: `x[n] = s[n] + v[n]`, trong đó x là noisy audio quan sát được, s là speech mong muốn, v là noise. Khi inference, ta chỉ có x và có thể có một observed noise profile; không có s/v chuẩn để thuật toán sử dụng.

STFT tuyến tính nên `X = S + V`, nhưng power không cộng chính xác từng ô:

```text
|X|² = |S|² + |V|² + 2 Re(S × conjugate(V))
```

Nếu speech và noise không tương quan, kỳ vọng của cross term có thể bằng 0. Điều này gợi ý trừ noise power trung bình để ước lượng speech power. Không được suy ra `|S|² = |X|² - |V|²` chính xác cho mọi frame/bin. Một noise estimate tốt vẫn không loại bỏ được cross term của từng realization.

### Complex spectrum, magnitude và power

- Complex spectrum X chứa cả magnitude và phase.
- Magnitude `|X|` là độ lớn, cùng bậc amplitude với waveform theo scaling STFT.
- Power ở M2 là `P = |X|²` theo magnitude-scaled STFT của M1.
- Đây không phải PSD đã hiệu chuẩn theo power/Hz; không chia tùy ý cho sample rate hoặc số FFT bins.

Ở M1, magnitude của DC trong frame toàn số 1 bằng 1. M2 dùng đúng convention đó cho cả noisy và profile. Khi Wiener được thêm ở M3, cần tiếp tục dùng power có cùng scaling hoặc quy đổi tường minh.

### Noise estimation

**Manual:** người dùng cung cấp đoạn noise-only quan sát được, cùng thang amplitude và điều kiện nhiễu. Estimator lấy `mean(|V_observed|², axis=time)` trên mọi frame đầy đủ của profile. Độ dài profile không cần bằng noisy audio.

**Automatic:** chỉ có noisy audio. Estimator xếp hạng frame theo energy của windowed waveform, chọn `ceil(low_energy_fraction × K)` frame thấp nhất, với K là số frame đầy đủ. Sau đó lấy trung bình power theo time.

Energy được xếp hạng bằng tổng power có trọng số từ one-sided FFT: DC có trọng số 1, các bins có đối tác tần số âm có trọng số 2; Nyquist của FFT chẵn có trọng số 1. Với cùng config, tổng này tỉ lệ với windowed time-domain energy theo Parseval. Không chỉ cộng unweighted one-sided bins. FFT lẻ không có Nyquist bin riêng.

Giả định automatic: recording có khoảng noise-dominant, noise tương đối stationary (đặc tính ít đổi trong recording), speech thường mạnh hơn noise-only intervals. Chọn các frame yếu nhất gây selection bias: noise power có thể bị ước lượng thấp. Speech yếu hoặc speech liên tục có thể bị chọn nhầm. Đây không phải voice activity detector (bộ phát hiện speech) đã được xác minh.

### Subtraction, floor và noisy phase

Với từng frequency k và frame t:

```text
P_out[k,t] = max(P_noisy[k,t] - alpha × P_noise[k], beta × P_noisy[k,t])
G[k,t] = sqrt(P_out[k,t] / P_noisy[k,t])    nếu P_noisy > 0
G[k,t] = 0                                nếu P_noisy = 0
X_modified[k,t] = G[k,t] × X_noisy[k,t]
```

- alpha mặc định 1.0, không âm: lượng noise power được trừ.
- beta mặc định 0.02, trong [0,1]: spectral floor tính theo **noisy power**, không phải noise estimate.
- Floor là mức tối thiểu cho power của ô STFT được sửa; không phải minimum amplitude của từng sample waveform.
- beta=0.02 tương ứng amplitude gain tối thiểu sqrt(0.02), khoảng 0.1414 ở ô có power dương; tương đương khoảng -16.99 dB gain.
- alpha=0 hoặc beta=1 cho identity gain tại ô có power dương.
- Không cộng epsilon cố định vào mọi ô. Chia có điều kiện xử lý đúng digital zero và giữ quy luật scaling.
- G thực và không âm nên giữ noisy phase tại ô có output khác 0; phase ở ô output 0 không xác định.

Mỗi gain nằm trong [0,1], nhưng không suy ra mọi sample output đều nhỏ hơn input tương ứng. iSTFT chồng-cộng các frames, và STFT tính lại trên output cũng không bắt buộc bằng từng ô X_modified do tính nhất quán của phép phân tích/tổng hợp có overlap.

Spectral floor tránh triệt hoàn toàn nhiều ô, nhưng vẫn giữ lại noise. Việc gain thay đổi rời rạc theo thời gian/tần số có thể tạo **musical noise**, nghe như các tone nhỏ bật/tắt. Noise estimate lẫn speech hoặc alpha lớn có thể làm mất speech. Baseline M2 tắt smoothing. Có thể bật [EMA gain theo thời gian](temporal_gain_smoothing.md) trong các lần chạy mới.

Nguồn nền tảng: [Boll, 1979 — Suppression of Acoustic Noise in Speech Using Spectral Subtraction](https://course.ece.cmu.edu/~ece491/homework/Boll79.pdf). Bài gốc trình bày magnitude subtraction và các bước xử lý residual noise. M2 là **baseline power-domain với noisy-power-relative floor của dự án**, không phải exact reproduction của toàn bộ bài gốc.

## 3. Design Decisions

### API và module boundaries

| Thành phần | Trách nhiệm |
| --- | --- |
| [noise/estimation.py](../src/speech_enhancement/noise/estimation.py) | NoiseEstimationConfig, NoiseEstimate, estimate_noise_power |
| [methods/spectral_subtraction.py](../src/speech_enhancement/methods/spectral_subtraction.py) | SpectralSubtractionConfig, gain calculation, waveform denoiser |
| [demo M2](../examples/m2_spectral_subtraction.py) | Load/generate observations, gọi denoiser, export WAV/plots/metadata |

Noise estimator được tách để Wiener dùng lại ở M3. Cả noise và methods dùng shared STFT utility M1; không import GUI, ML hoặc Evaluation. Package root vẫn chỉ nạp core. Mỗi lần enhance tự tính noise estimate từ input/profile lần đó, không giữ adaptive noise state giữa recordings.

`SpectralSubtractionDenoiser.enhance(audio, *, noise_reference=None)` trả EnhancementResult với method_id `spectral_subtraction`. Truyền profile chọn manual; không truyền chọn automatic. Không có argument clean/ground-truth noise. Không tự resample, normalize, clip hoặc căn chỉnh theo clean reference.

### Minimum-frame và silence policy

| Điều kiện | Hành vi |
| --- | --- |
| Manual | Cần >=1 frame đầy đủ trong profile, dùng tất cả frames đầy đủ |
| Automatic | Cần >=5 frames đầy đủ mặc định; chọn ceil(20% × K) |
| Automatic thiếu frames, input khác 0 | ValueError, hướng dẫn dùng manual profile |
| Audio toàn 0 | Trả bản sao zero, không estimate; diagnostics `skipped_silent_input` |
| Audio ngắn, có manual profile hợp lệ | STFT/iSTFT dùng padding metadata M1 và giữ số mẫu gốc |
| Profile sai rate/quá ngắn, kể cả input silent | Báo lỗi thay vì âm thầm bỏ qua profile không hợp lệ |

Ở default 512/128, profile 512 mẫu (32 ms) có một frame đầy đủ; noisy audio 1024 mẫu (64 ms) có 5 frames đầy đủ. Đây là minimum kỹ thuật, **không phải thời lượng noise/speech đủ tin cậy**. Các frames overlap nên cũng không phải 5 quan sát độc lập. Config window/hop khác có minimum sample count khác.

Standalone estimator vẫn yêu cầu đủ frames khi nhận STFT của silence. Shortcut cho digital silence nằm ở waveform denoiser. Very quiet nonzero audio không bị tự coi là silence.

### Diagnostics và provenance

EnhancementResult ghi configuration, estimator mode/status, số frames đầy đủ/được chọn, selected frame indices và warnings. Chỉ số frame thuộc STFT của noisy trong automatic, hoặc STFT của profile trong manual; không phải speech/noise ground-truth labels. Spectrum/noise arrays không đưa vào waveform contract.

Demo ghi nguồn WAV, sample rate/channels/số mẫu gốc, preprocessing về mono/target rate, seed/stream nếu synthetic, versions và config. Với profile cắt từ recording, caller vẫn cần lưu source/interval đã chọn; class AudioBuffer chưa có field provenance. Không thể tự xác nhận profile thực sự không chứa speech.

Processing time tiếp tục được đo bên ngoài enhance bằng helper do thành viên 2 phụ trách; M2 không tự tạo timing/metrics/runner implementation.

## 4. Implementation và cách sử dụng

Code có comment tiếng Việt tại các lựa chọn dễ nhầm: one-sided energy weights, axis averaging, broadcasting, power-vs-amplitude gain, zero-power và recording independence.

Sau khi kích hoạt environment `speech-enhancement` và ở repository root, ví dụ API chạy trên synthetic audio:

```python
import numpy as np

from speech_enhancement import AudioBuffer
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig,
    SpectralSubtractionDenoiser,
)

audio = AudioBuffer(
    (0.05 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32),
    sample_rate=16000,
)
denoiser = SpectralSubtractionDenoiser(SpectralSubtractionConfig(alpha=1.0, beta=0.02))
result = denoiser.enhance(audio)  # Automatic: chỉ nhận noisy audio.
```

Manual mode: `result = denoiser.enhance(audio, noise_reference=observed_profile)`, với observed_profile là AudioBuffer phù hợp, không normalize riêng. Clean reference chỉ dùng bên Evaluation sau khi đã có output.

Chạy demo synthetic, không cần dataset:

```bash
python -B examples/m2_spectral_subtraction.py --noise-mode automatic
python -B examples/m2_spectral_subtraction.py --noise-mode manual
```

Hai lệnh mặc định dùng cùng synthetic input seed=0: tone 500/1500 Hz trong khoảng 0.5–1.5 s, white noise std=0.05, tổng 2 s. Manual demo tạo **quan sát noise riêng bằng random stream khác**, không dùng lại noise component đã cộng vào mixture. Đây là mô phỏng quan sát độc lập cùng điều kiện, không phải noise ngoài đời.

Chạy trên WAV của mình, thay paths bằng file thật:

```bash
python -B examples/m2_spectral_subtraction.py --input /absolute/path/noisy.wav
python -B examples/m2_spectral_subtraction.py --input /absolute/path/noisy.wav --noise-mode manual --noise-reference /absolute/path/observed-noise.wav
```

Các đường `/absolute/path/...` là placeholder hướng dẫn, không phải file đã kiểm tra. CLI load/resample input và profile tường minh về cùng target rate, giữ metadata nguồn; thuật toán enhance không làm bước đó.

Tham số CLI: `--alpha`, `--beta`, `--low-energy-fraction`, `--min-valid-frames`, `--sample-rate`, `--seed`, `--output-dir`. Output directory chỉ được tạo mới. Default là thư mục unique dưới artifacts/m2. Không overwrite source data hoặc kết quả cũ.

Mỗi run xuất noisy.wav, enhanced.wav, waveform.png, spectrogram_noisy.png, spectrogram_enhanced.png, metadata.json; manual có thêm noise_reference.wav. Các spectrogram cùng reference=1 và color limits -100..0 dB. Đường enhanced-noisy trên waveform là **difference**, không phải error với clean reference.

## 5. Verification — kết quả thực tế

Đã thực sự chạy trong Python **3.12.16**, environment `/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement`. NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0, Matplotlib 3.11.2, pytest 9.2.0. Không cài thêm package.

Lệnh full suite thực tế, từ repository root:

```bash
env MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m2-tests PYTHONDONTWRITEBYTECODE=1 /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

**Kết quả cuối: 162 passed in 11.43s**, gồm 99 cases M1 và 63 cases mới. Trước đó, 55 algorithm/estimator cases đã pass riêng; full suite 160 pass trước khi bổ sung 2 common-scaling cases. Không có test failure trong các lần chạy này. Không coi elapsed time toàn test suite là processing time của denoiser.

| Nhóm kiểm tra mới | Bằng chứng thực chạy |
| --- | --- |
| Estimation | Manual mean tính tay; loại padding; ceil selection; stable ties; Parseval weights DC/Nyquist/FFT lẻ; minimum frames; silence; config/spectrum lỗi |
| Gain | Power formula/floor tính tay; căn bậc hai; zero-power; bounds; phase; parameter/shape/finite validation; overflow báo lỗi |
| Waveform contract | Manual với N=1,127,511,512,513,16001; finite float32, rate/length, không mutate/alias; zero profile identity; amplitude >1 không normalize |
| State/scaling | Reuse instance không kéo noise state; cùng scale input/profile 1e-12 hoặc 1e12 vẫn giữ output scaling; config 8 kHz khác default |
| Synthetic behavior | Noise tone được giảm khi có independent matching profile; automatic giảm noise energy ở pause của fixed fixture |
| Failure example | Continuous clean tone bị automatic estimator coi như noise và giảm mạnh; diagnostics cảnh báo assumption |
| CLI | Hai modes synthetic; WAV PCM16 stereo48k→mono16k và profile44.1k→16k; ghi source metadata; không sửa input; không overwrite output; invalid arguments |

Hai demo standalone đã chạy bằng interpreter của environment, với MPLCONFIGDIR ở `/tmp` và bytecode writing tắt:

| Run | Noisy/output samples | Estimator source: frames hợp lệ / được chọn |
| --- | --- | --- |
| `artifacts/m2/automatic-l3utm3gq` | 32000 / 32000, 16 kHz | Noisy: 247 / 50 |
| `artifacts/m2/manual-xvz88esu` | 32000 / 32000, 16 kHz | Independent profile: 122 / 122 |

Các paths trên là artifacts local, bị Git ignore; không cần đưa vào repository để chạy lại demo. Các PNG đã được mở trực tiếp để kiểm tra axes/labels/scales và waveform difference. WAV được xuất thành công; CLI tests đọc lại kiểm tra rate/shape/finite. Chưa nghe audio bằng playback.

Checks bổ sung đã thực chạy: `python -B -m pip --no-cache-dir check` báo **No broken requirements found**; 109 Conda package name/version/build vẫn khớp explicit spec; fresh core import không nạp SciPy/Matplotlib/Qt/PyTorch, import DSP không nạp Matplotlib/Qt/PyTorch.

**Chưa kiểm chứng:** chất lượng trên bản ghi speech thật, subjective listening, SNR/SNR Improvement benchmark, processing-time comparisons, GUI playback và Wiener. Các synthetic checks không thay thế Evaluation Framework hoặc chứng minh cải thiện speech quality tổng quát. Chưa tái tạo môi trường trên máy thành viên 2.

## 6. Key Takeaways

1. Denoiser vẫn nhận/trả waveform; STFT là chi tiết bên trong method.
2. Noise profile là quan sát, không phải ground truth của recording cần xử lý.
3. Average power không phải square của average magnitude; đơn vị/scaling phải khớp.
4. Căn bậc hai chuyển tỉ lệ power thành amplitude gain.
5. Padding cần cho reconstruction nhưng không phải dữ liệu noise để estimate.
6. Output hữu hạn và giảm amplitude không chứng minh speech tốt hơn. Automatic có thể xóa tín hiệu mong muốn khi giả định sai.

## 7. Knowledge Check

1. Nếu P_noisy=4, P_noise=3, alpha=2 và beta=0.02, P_out và amplitude gain là bao nhiêu? Vì sao không dùng trực tiếp P_out/P_noisy để nhân complex STFT?
2. Vì sao boundary frames vẫn cần cho reconstruction nhưng bị loại khỏi noise estimation? Điều gì xảy ra nếu coi zero padding như đoạn noise quan sát được?
3. Nếu recording chỉ có một tone liên tục, không có noise, vì sao automatic estimator vẫn có thể làm hỏng nó? Manual profile phù hợp có thể thay đổi điều gì?

## 8. Next Step

Sau review và approval riêng: M3 thêm Wiener dùng chung noise estimator/STFT, rồi tích hợp hai DSP instances với Evaluation của thành viên 2. M4 GUI MVP vẫn đứng trước dataset/ML training. M2 không triển khai Wiener, registry, GUI hoặc ML; không commit/push GitHub.
