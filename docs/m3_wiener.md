# M3 — Wiener và so sánh hai DSP methods

Ngày thực hiện: 2026-12-10. Chủ dự án đã duyệt Wiener, tests và demo so sánh; không cài thêm dependencies. **Phần DSP Engine và demo đã triển khai; tích hợp benchmark runner thật còn chờ Evaluation của thành viên 2.** Không xem demo là bằng chứng runner/metrics đã hoàn thành. M4 chưa được triển khai.

Đây là bản ghi cuối M3. Sau approval tiếp theo, [GUI M4](m4_gui.md) đã triển khai; chủ dự án duyệt engine/GUI/ML trước và ghép Evaluation sau. Kết quả M3 bên dưới được giữ làm lịch sử verification.

## 1. Goal

Thêm strategy thứ hai theo waveform contract v0.1:

```text
AudioBuffer noisy ──→ shared STFT ──→ noisy power ──→ estimated speech power
                           │              ↑                  ↓
optional observed profile → shared noise estimator       Wiener gain
                                                            ↓
                               noisy complex STFT × gain → shared iSTFT
                                                            ↓
                                                   EnhancementResult
```

Wiener và Spectral Subtraction dùng cùng STFT configuration, noise estimator và inference signature. Chúng không import nhau. GUI hoặc runner sau này vẫn chỉ cần gọi enhance; không phải biết spectrum bên trong method.

## 2. Intuition and Theory

### Giữ nhiều ở vùng signal mạnh, giảm nhiều ở vùng noise mạnh

Wiener gain biểu diễn tỷ lệ signal power so với tổng signal/noise power. Nếu signal mạnh hơn noise rất nhiều thì gain gần 1. Nếu noise chiếm ưu thế thì gain gần 0.

Nguồn lý thuyết: [MIT — Random Signals and Linear Systems, mục 12.4.3](https://ocw.mit.edu/courses/hst-582j-biomedical-signal-and-image-processing-spring-2007/486d9caf4d80df83da4a5959b4a1d40e_ch12_randsys.pdf), đặc biệt công thức 12.75. Với additive noise không tương quan với desired signal và các giả định stationary phù hợp, Wiener lý tưởng dùng signal/noise spectra để tìm linear estimate có mean squared error nhỏ nhất. Không cần biết chính xác waveform sạch, nhưng cần biết các thống kê thích hợp.

### Vì sao gain có dạng tỷ lệ power?

Xét một ô tần số với X=S+V. Gọi Phi_s/Phi_n là true expected powers của signal/noise không tương quan. Với gain thực g:

```text
estimate = g × X
error = (g - 1) × S + g × V
J(g) = E[|error|²] = (g - 1)² × Phi_s + g² × Phi_n
```

Lấy đạo hàm theo g và cho bằng 0 cho `g = Phi_s / (Phi_s + Phi_n)` khi mẫu số dương. Đây đã là **amplitude gain** để nhân complex spectrum; không lấy căn bậc hai thêm.

Điều kiện của kết quả này rất quan trọng: true powers, các giả định thống kê và bài toán linear estimation. Nó không chứng minh rằng mọi implementation có tên Wiener đều tối ưu trên mọi speech recording.

### Practical plug-in approximation của M3

**Plug-in approximation** nghĩa là thay đại lượng thống kê chưa biết trong công thức bằng ước lượng có thể tính được. M3 dùng:

```text
P_noisy = |X_noisy|²
P_noise_hat = estimator dùng chung của M2
P_speech_hat = max(P_noisy - P_noise_hat, 0)
G_raw = P_speech_hat / (P_speech_hat + P_noise_hat)
```

P_speech_hat được tính từ noisy/profile, không phải clean speech. Nó có thể sai do cross term, sai noise estimate hoặc speech contamination. Clipping tại 0 bảo đảm power không âm, không sửa được những sai lệch đó.

Power giữ convention magnitude-scaled STFT M1/M2, không phải PSD đã hiệu chuẩn theo power/Hz. Nếu cùng một hệ số chuyển đổi power→PSD áp dụng cho cả tử/mẫu tại từng frequency thì hệ số đó triệt tiêu trong tỷ lệ; không tự gắn đơn vị power/Hz cho các arrays hiện tại.

Baseline Wiener tắt temporal smoothing. Các lần chạy mới có thể bật [EMA gain theo thời gian](temporal_gain_smoothing.md). Instantaneous periodogram-like power có variance cao; noise estimator cũng kế thừa assumptions/selection bias M2. Gain còn phụ thuộc dữ liệu và có floor, nên toàn pipeline không phải fixed LTI Wiener lý tưởng với true stationary spectra. Không claim MMSE optimality hoặc quality improvement tổng quát.

### Gain floor và zero-power policy

- Default amplitude gain floor là sqrt(0.02), khoảng 0.1414213562.
- Với P_noisy>0: G=max(G_raw, gain_floor).
- Với P_noisy=0: G=0; output của ô đó cũng bằng 0, kể cả profile có power dương.
- Nếu cả signal/noise powers bằng 0, không thực hiện phép chia 0/0.
- Không cộng epsilon cố định vào toàn spectrum, không normalize/clip waveform.

Implementation dùng `max(P_noisy, P_noise_hat)` cho mẫu số. Đại lượng này bằng `max(P_noisy-P_noise_hat,0)+P_noise_hat` trong toán học; cách viết tránh cộng các số power lớn. Gain nằm trong [0,1]. Sau đó nhân G vào complex STFT và dùng iSTFT M1 để bỏ đúng phần padding.

Phase noisy được giữ tại ô output khác 0. Phase tại ô zero không xác định. Không suy ra mọi sample waveform đều giảm biên độ tương ứng, hoặc STFT tính lại trên output phải bằng chính xác spectrum đã sửa, do reconstruction có overlapping frames.

### Khác Spectral Subtraction M2 ở đâu?

Đặt r=max(1-P_noise/P_noisy,0) tại ô có P_noisy>0. Khi alpha=1 và hai methods dùng cùng amplitude floor f:

```text
G_subtraction = max(sqrt(r), f), với beta=f²
G_wiener = max(r, f)
```

Ví dụ P_noisy=4, P_noise=1, floor chưa tác động: subtraction gain=sqrt(3/4)≈0.8660; Wiener gain=3/4=0.75. Wiener giảm mạnh hơn ở ô này. Điều đó có thể giảm noise và cũng có thể làm mất speech; không kết luận method nào tốt hơn chỉ từ gain.

Một điểm dễ nhầm: P_speech_hat=3 trong ví dụ không có nghĩa Wiener output power phải bằng 3. Output power tại ô là `G² × P_noisy = 2.25`. Mục tiêu của lý thuyết Wiener là giảm estimation error, không phải ép output power bằng signal power estimate.

## 3. Design Decisions

Source chính: [methods/wiener.py](../src/speech_enhancement/methods/wiener.py).

| Thành phần | Lựa chọn |
| --- | --- |
| Config | WienerConfig(stft, noise, gain_floor); frozen, validate khi khởi tạo |
| Default STFT | 16 kHz, n_fft=512, win_length=512, hop_length=128; giữ conventions M1 |
| Noise estimation | Manual/automatic dùng nguyên estimator M2 |
| Signal power | Nonnegative noisy-minus-noise, theo từng frame |
| Smoothing | Không có trong baseline; ghi rõ trong config snapshot |
| Gain floor | Amplitude domain, configurable trong [0,1] |
| Interface | enhance(audio, *, noise_reference=None) → EnhancementResult |
| Method ID | wiener |
| Result | Waveform + JSON-compatible diagnostics/config/mode/frame selection/warnings |
| Timing | Đo bên ngoài enhance bởi helper Evaluation sau này |

Minimum-frame và silence policy giống M2: manual cần >=1 complete profile frame, automatic cần >=5 complete noisy frames mặc định; nonzero short automatic báo lỗi hướng dẫn manual. Digital silence trả zero copy, không estimate; profile nếu được cung cấp vẫn phải hợp lệ. Không tự resample trong enhance. Một instance có thể tái sử dụng nhưng không giữ noise state giữa recordings.

M3 chỉ thêm Wiener; không refactor noise estimator, Spectral Subtraction hoặc STFT M1/M2. Chưa cần base class hay framework chung cho các methods. Package root/core không nạp SciPy/Matplotlib/Qt/PyTorch; riêng Wiener không import Spectral Subtraction, GUI hoặc ML.

### Fair setup cho demo so sánh

[Demo M3](../examples/m3_compare_dsp.py) tạo instances ở composition layer, rồi gọi cùng vòng lặp enhance cho cả hai. Demo dùng:

- Cùng object noisy và optional observed profile, cùng sample rate/length/amplitude.
- Cùng STFTConfig và NoiseEstimationConfig.
- Spectral Subtraction alpha=1, beta=f²; Wiener gain_floor=f.
- Default f=sqrt(0.02); không normalize/shift riêng từng output.
- Cùng reference=1 và color scale -100..0 dB cho mọi spectrogram.
- Không có clean waveform, SNR hoặc per-method timing trong inference/demo.

Automatic vẫn estimate riêng ở mỗi call để mỗi strategy độc lập; common tests đối chiếu selection diagnostics phải giống nhau trên cùng input/config. Không truyền một STFT/noise spectrum bắt buộc vào waveform interface chỉ để chia sẻ kết quả tính toán.

## 4. Implementation và cách sử dụng

| File | Trách nhiệm |
| --- | --- |
| [methods/wiener.py](../src/speech_enhancement/methods/wiener.py) | Config, wiener_gain, WienerDenoiser; comments tại các bước power/gain/zero handling |
| [test_wiener.py](../tests/test_wiener.py) | Hand calculations, scalar theoretical MSE, numerical extremes, synthetic behavior |
| [test_dsp_contracts.py](../tests/test_dsp_contracts.py) | Common waveform/rate/length/mutation/error checks và shared call loop cho hai strategies |
| [m3_compare_dsp.py](../examples/m3_compare_dsp.py) | So sánh trên shared input, WAV/plots/metadata; không phải benchmark runner |
| [test_m3_demo.py](../tests/test_m3_demo.py) | CLI export/preprocessing/provenance/no-overwrite/error paths |

Ví dụ Python dùng synthetic observations, không cần dataset:

```python
import numpy as np

from speech_enhancement import AudioBuffer
from speech_enhancement.core.contracts import Denoiser
from speech_enhancement.methods.spectral_subtraction import SpectralSubtractionDenoiser
from speech_enhancement.methods.wiener import WienerDenoiser

noisy = AudioBuffer(
    (0.05 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32),
    sample_rate=16000,
)
methods: dict[str, Denoiser] = {
    "spectral_subtraction": SpectralSubtractionDenoiser(),
    "wiener": WienerDenoiser(),
}
outputs = {
    method_id: method.enhance(noisy, noise_reference=None)
    for method_id, method in methods.items()
}
```

Manual mode dùng cùng `noise_reference=observed_profile` cho hai methods. Runner sau này giữ clean reference để tính metrics; không truyền case/clean/ground-truth noise vào enhance.

Sau khi kích hoạt Conda environment speech-enhancement và ở repository root:

```bash
python -B examples/m3_compare_dsp.py --noise-mode automatic
python -B examples/m3_compare_dsp.py --noise-mode manual
```

Demo mặc định tạo synthetic tone bursts 500/1500 Hz từ 0.5–1.5 s, noise std=0.05, tổng 2 s, seed=0. Manual tạo observation độc lập bằng random stream khác; không dùng lại noise component đã cộng vào input. Hai modes dùng cùng noisy waveform. Đây không phải speech thật.

Với WAV của mình, thay các placeholders bằng đường dẫn thật:

```bash
python -B examples/m3_compare_dsp.py --input /absolute/path/noisy.wav
python -B examples/m3_compare_dsp.py --input /absolute/path/noisy.wav --noise-mode manual --noise-reference /absolute/path/observed-noise.wav
```

Các paths placeholder trên không phải tệp đã chạy. CLI preprocessing tường minh input/profile về cùng target sample rate, giữ metadata nguồn; enhance chỉ nhận audio đã chuẩn bị. Các knobs gồm --gain-floor, --low-energy-fraction, --min-valid-frames, --sample-rate, --seed, --output-dir. Không dùng --gain-floor thay cho beta của M2: CLI tự chuyển beta=f².

Mỗi run tạo thư mục mới dưới artifacts/m3, hoặc --output-dir chưa tồn tại. Xuất noisy.wav, spectral_subtraction.wav, wiener.wav, waveform.png, ba spectrogram và metadata.json; manual thêm noise_reference.wav. Existing directory/source data không bị overwrite. Một lỗi processing làm demo dừng và báo lỗi; xử lý failures thành benchmark rows vẫn thuộc runner Evaluation, chưa được thay thế bằng script này.

### Tích hợp Evaluation khi thành viên 2 cung cấp runner

Giữ runner độc lập với concrete algorithms. Script/app tạo hai instances cùng explicit config, lưu snapshots bằng config.to_dict(), rồi chuyển mapping ID→Denoiser vào runner theo [team handoff](team_handoff.md). Runner chỉ gọi enhance trên case.noisy/optional observed profile. Các tests M3 hiện tại kiểm tra interface gọi chung; chưa kiểm tra BenchmarkCase/BenchmarkRow, metrics, fake-clock timing hoặc aggregation.

## 5. Verification — kết quả thực tế

Targeted algorithm/common-contract suite: **56 passed in 0.62s**. Targeted demo suite: **6 passed in 8.76s**. Chỉ chạy full regression một lần cuối mốc sau khi code hoàn tất: **224 passed in 19.27s**, gồm 162 cases cũ và 62 cases mới. Không có test failure trong ba lần chạy này. Elapsed time suite không phải processing time của thuật toán.

Commands thực chạy từ repository root, trong Python của Conda environment speech-enhancement:

```bash
/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error tests/test_wiener.py tests/test_dsp_contracts.py
env MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m3-tests PYTHONDONTWRITEBYTECODE=1 /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error tests/test_m3_demo.py
env MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m3-tests PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

Full suite biến warnings thành errors cả trong pytest và các subprocess CLI. Các file core/contracts.py, audio.py, transforms/stft.py, noise/estimation.py và methods/spectral_subtraction.py có SHA-256 trước/sau giống nhau: M3 không sửa các engine files M1/M2 này.

Hai demos standalone automatic/manual đã chạy, export WAV/PNG/metadata. Đã mở waveform và một số spectrogram của cả hai modes. Đã đọc lại các WAV thực tế để xác nhận mono FLOAT, 16 kHz, 32000 mẫu cho cả noisy và hai outputs. Input hai modes giống hệt nhau; selection diagnostics hai algorithms trong mỗi run cũng giống nhau:

| Run local | Nguồn estimator | Frames hợp lệ / chọn |
| --- | --- | --- |
| artifacts/m3/automatic-zle_ehr9 | Noisy audio | 247 / 50 |
| artifacts/m3/manual-xx51nlwy | Independent observed profile | 122 / 122 |

Artifacts bị Git ignore; có thể chạy lại demo để tạo run mới. Không commit/push hoặc tải dataset.

Runtime/import checks thực chạy: Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0, Matplotlib 3.11.2, pytest 9.2.0. `pip check` báo No broken requirements found. 109 Conda package name/version/build vẫn khớp explicit spec. Fresh core import nhẹ; import Wiener không nạp Spectral Subtraction/Matplotlib/Qt/PyTorch.

Đã kiểm tra mathematical reference, zero-power, floor/shape/type/nonfinite cases, finite extreme power ratios, noisy phase, short/silent waveform, nonmutation/nonaliasing, rate/length, impulse alignment, amplitude>1, common scaling 1e-12/1e12, recording independence, alternate 8 kHz config và synthetic success/failure examples. Continuous clean tone bị automatic estimator attenuate mạnh là failure case đã kiểm thử, không phải quality improvement.

**Chưa kiểm chứng:** benchmark runner/metrics/timing integration thật, speech dataset quality, subjective listening, GUI playback, package tái tạo trên máy thành viên 2. Không suy ra chất lượng speech từ tests pass hoặc waveform có amplitude thấp hơn. Không có số SNR/SNR improvement/processing-time comparison được báo cáo tại M3.

## 6. Key Takeaways

1. Wiener gain là tỷ lệ power nhưng dùng trực tiếp để nhân amplitude; không lấy sqrt thêm.
2. Estimated speech power không phải clean reference và không nhất thiết bằng output power.
3. True-spectra Wiener optimality khác practical data-dependent gain với estimated spectra và floor.
4. Cùng observations/config/floor giúp so sánh rõ hơn; mạnh tay hơn không đồng nghĩa speech tốt hơn.
5. Contract tests gọi được hai methods không chứng minh Evaluation runner đã implement hoặc verified.

## 7. Knowledge Check

1. P_noisy=4, P_noise=1 và floor chưa tác động: Wiener gain bao nhiêu, output power bao nhiêu? Vì sao không lấy sqrt của Wiener gain?
2. Với cùng noise estimate và floor, Wiener có thể giảm nhiều ô phổ mạnh hơn Spectral Subtraction. Vì sao điều đó vẫn có thể làm speech quality tệ hơn?
3. Tests M3 gọi chung hai methods đã pass. Còn cần kiểm tra gì khi ghép chúng với benchmark runner thật của thành viên 2, đặc biệt về clean reference và timing boundary?

## 8. Next Step

Review phần DSP M3 và tích hợp runner khi module Evaluation có mặt. Tiêu chí runner chạy cả hai DSP methods vẫn **pending**, không bị đổi thành đã hoàn thành nhờ demo. M4 GUI MVP chỉ bắt đầu sau approval riêng; GUI vẫn đứng trước dataset/ML training trong roadmap. Không tạo registry/GUI/ML ở M3.
