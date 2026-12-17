# M1 — Audio fundamentals và STFT pipeline

Ngày thực hiện: 2026-11-30. M1 được chủ dự án duyệt trước khi tạo source, cài editable package và chạy tests/demo. M2 chưa bắt đầu.

Đây là bản ghi tại thời điểm M1. Cập nhật tiếp theo ngày 2026-12-10: [M2 đã triển khai](m2_spectral_subtraction.md); kết quả M1 bên dưới được giữ làm lịch sử verification.

## 1. Goal

Xây nền xử lý audio để DSP methods, ML và Evaluation có thể dùng chung:

```text
WAV → giải mã float32 → mono → resample nếu cần → AudioBuffer
    → STFT → complex spectrum + metadata → iSTFT → AudioBuffer
    → WAV FLOAT / waveform / spectrogram
```

Mục tiêu là bảo toàn tín hiệu qua STFT/iSTFT và giữ đúng độ dài, sample rate, alignment. M1 chưa thực hiện noise estimation hoặc denoising. Noise của input vẫn được khôi phục cùng tín hiệu.

## 2. Intuition and Theory

### Audio là dãy mẫu có thang thời gian

AudioBuffer giữ samples shape (N,) và sample_rate. Thời lượng theo quy ước sample count là N/sample_rate. Đổi con số sample_rate mà giữ nguyên samples sẽ thay đổi cách diễn giải thời gian, không phải resampling.

SoundFile giải mã PCM sang float32 theo quy ước của thư viện. Đây là chuyển dạng dữ liệu; loader không chia audio cho peak riêng của recording.

### Chuyển mono

SoundFile được đọc với always_2d=True, tạo shape (N, channels). Lấy trung bình theo chiều channels rồi trả (N,). Trung bình được cộng bằng float64, sau đó cast float32.

Hai kênh ngược pha có thể triệt tiêu. Đây là hệ quả của mean policy đã chọn, không phải chương trình tự quyết định kênh nào chứa speech tốt hơn. Stereo/channel-selection nâng cao chưa triển khai.

### Resampling

resample_poly lọc thông thấp FIR rồi thay đổi mật độ mẫu bằng polyphase processing. Tỉ lệ up/down được rút gọn bằng gcd của hai sample rates.

- Window thiết kế FIR: Kaiser beta=5.0.
- Boundary extension: constant zero.
- Output length: ceil(N * target_rate / source_rate).
- Không normalize hoặc clip output. Filtering có thể overshoot và có transient ở biên.
- Nếu sample rate không đổi, vẫn trả bản sao để output không chia sẻ array với input.

Ví dụ lý thuyết: 6 kHz ở input 16 kHz có thể alias thành 2 kHz khi chỉ bỏ xen kẽ mẫu xuống 8 kHz. Test M1 so sánh kết quả có FIR với cách bỏ mẫu trực tiếp, đo ở phần giữa tín hiệu để tránh boundary transient.

### STFT và reconstruction

STFT chia tín hiệu thành các đoạn có chồng lấn, nhân Hann window rồi FFT từng đoạn:

```text
input (N,) → spectrum (frequency bins, time frames)
```

Với FFT 512 mẫu và audio thực, one-sided spectrum có 512/2+1=257 bins. Khoảng cách bin là 16000/512=31.25 Hz; khoảng cách tâm frame là 128/16000=8 ms.

iSTFT dùng inverse FFT và cửa sổ tổng hợp tương ứng (dual window), rồi chồng-cộng các frame. Nó không chỉ ghép nối các đoạn IFFT. SciPy tính canonical dual window và wrapper kiểm tra invertibility.

Thời điểm frame theo convention SciPy có thể âm hoặc vượt biên recording. Giữ các frame biên này để reconstruction; không bỏ chúng khỏi dữ liệu phân tích chỉ vì chúng nằm ngoài miền hiển thị.

## 3. Design Decisions

### Contracts v0.1

Source: [core/contracts.py](../src/speech_enhancement/core/contracts.py).

- AudioBuffer: mono float32, nonempty, finite; sample_rate nguyên dương, không nhận bool.
- Constructor không tự peak-normalize/cast một input sai dtype để che lỗi.
- Frozen dataclass không làm array bất biến. Public processing functions gọi validate_audio_buffer để kiểm tra lại, và không mutate input.
- EnhancementResult: audio, method_id và JSON-compatible diagnostics. Không có elapsed time tự đo bởi method.
- Denoiser giữ nguyên signature đã chốt, không có clean hoặc ground-truth noise.

Chi tiết engineering được bổ sung: dataclasses chứa NumPy arrays dùng eq=False để không sinh phép so sánh == dễ gây lỗi ambiguous truth value. So sánh samples bằng np.testing hoặc np.array_equal. Fields và inference signature của contract v0.1 không đổi.

Protocol mô tả interface cho type checking, không tự kiểm chứng hành vi và không được dùng như runtime validator bằng isinstance. M1 chưa thêm runtime_checkable hoặc denoiser implementation.

### WAV output an toàn

Source: [audio.py](../src/speech_enhancement/audio.py).

- load_wav mặc định về mono 16 kHz; target_sample_rate=None giữ sample rate gốc.
- Chỉ nhận WAV-family content: WAV, WAVEX, RF64; không tin riêng extension.
- save_wav dùng format WAV, subtype FLOAT. Giá trị float32 vượt +/-1 vẫn được giữ; chưa có PCM16 export option.
- File được mở exclusive bằng xb. Nếu đã tồn tại thì FileExistsError, không truncate/overwrite.
- I/O failure có thể để lại một tệp ghi dở mới tạo; lỗi được truyền lên caller, không được xem là output thành công. Chưa triển khai transaction/atomic export cho sự cố disk.

### STFT conventions

Source: [transforms/stft.py](../src/speech_enhancement/transforms/stft.py).

| Tham số | Lựa chọn thực thi |
| --- | --- |
| Default sample_rate | 16000 Hz |
| n_fft / win_length / hop_length | 512 / 512 / 128 |
| Window | scipy.signal.windows.hann(..., sym=False), periodic Hann |
| FFT mode | onesided |
| Scaling | magnitude |
| phase_shift | 0 |
| Detrending | Không trừ mean từng frame |
| Boundary padding | zeros |
| Dtype phân tích | float64/complex128; waveform output float32 |

Config None lấy sample rate từ AudioBuffer và giữ default FFT/window/hop. Nếu truyền explicit config có sample rate khác audio thì báo lỗi; utility không tự resample.

STFTResult lưu spectrum, config, original_length, analysis_length. Audio ngắn hơn window được pad zero bên phải đến win_length. Inverse khôi phục analysis_length rồi bỏ đúng phần thêm để trả original_length. Do SciPy có minimum length cho cả forward/inverse, không gọi trực tiếp inverse k1=1 cho tín hiệu một mẫu.

frequencies và times cung cấp trục đúng convention. valid_frame_mask chỉ đánh dấu frame nằm trọn trong original audio, loại frame chạm padding; M2 có thể dùng nó khi chọn noise-estimation candidates. Tín hiệu ngắn hơn window có thể không có frame fully observed dù vẫn reconstruction được.

### Visualization

Source: [visualization.py](../src/speech_enhancement/visualization.py).

- plot_waveform vẽ amplitudes gốc, optional comparison và difference; yêu cầu cùng sample rate/length.
- plot_spectrogram dùng 20 log10(|STFT|/reference), reference mặc định 1.
- Màu mặc định -100 đến 0 dB re 1; không peak-normalize mỗi hình.
- Floor chỉ phục vụ hiển thị; spectrum và waveform không bị thay đổi.
- Không gọi hình này là calibrated PSD hoặc dBFS.
- Matplotlib chỉ được import khi dùng visualization, không import từ package root/core.

## 4. Implementation và cách sử dụng

### Cài editable package sau khi đã có Conda environment

Từ repository root:

```bash
source /home/anh-kiet-nguyen/anaconda3/etc/profile.d/conda.sh
conda activate /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement
python -m pip --no-cache-dir install --no-deps --no-build-isolation -e .
```

Editable nghĩa là Python trỏ tới source trong repository, nên sửa .py không cần cài lại mỗi lần. Lệnh dùng các build tools đã có; không tải thêm dependencies. Conda explicit spec chỉ ghi bộ thư viện nền; local editable project được cài bằng bước riêng này.

### Ví dụ API

```python
from speech_enhancement.audio import load_wav, save_wav
from speech_enhancement.transforms.stft import STFTConfig, stft, istft

# Thay YOUR_RECORDING.wav bằng recording thật. Ví dụ này không được chạy trên dữ liệu cá nhân.
audio = load_wav("YOUR_RECORDING.wav", target_sample_rate=16000)
result = stft(audio, STFTConfig(sample_rate=16000))
reconstructed = istft(result)
save_wav("artifacts/my_new_output/reconstructed.wav", reconstructed)
```

Các methods STFT ở milestone sau có thể tạo processed_spectrum rồi gọi istft(result, spectrum=processed_spectrum). Shape phải khớp và dữ liệu phải complex, finite. Interface Denoiser bên ngoài vẫn là waveform.

### Demo chạy ngay bằng synthetic signal

```bash
MPLBACKEND=Agg python examples/m1_audio_pipeline.py
```

Mặc định tạo hai tones 480/1920 Hz với envelope và noise seed=0, dài 2 s, 16 kHz. Đây không phải speech dataset. Tự tạo một output directory mới dưới artifacts/m1/run-*:

- reconstructed.wav
- waveform.png
- spectrogram.png
- metadata.json: source, STFT config, lengths/shapes, reconstruction errors và versions.

Có thể truyền --input với WAV thật; loader chuyển mono/resample và report ghi sample rate/channels/subtype gốc. --output-dir phải là đường dẫn mới, không tồn tại. --sample-rate, --duration, --seed là configurable; duration/seed dùng cho synthetic input.

## 5. Verification — kết quả thực tế

Môi trường: Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0, Matplotlib 3.11.2, pytest 9.2.0.

Command đã chạy, từ repository root:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m1-matplotlib \
  /home/anh-kiet-nguyen/anaconda3/bin/conda run \
  --prefix /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement \
  --no-capture-output python -B -m pytest -q -W error
```

**99 passed in 3.98s** ở lượt cuối. -W error chuyển Python warnings thành lỗi test; đây không phải benchmark tốc độ ứng dụng.

Sau editable install, pip check báo No broken requirements found; một Python process mới xác nhận package root/core không nạp SciPy/Matplotlib/Qt/ML. Toàn bộ 109 Conda package builds vẫn khớp explicit spec ban đầu; chỉ thêm local editable project, không thay phiên bản thư viện nền. Kiểm tra tài liệu cuối xác nhận 13 Python source files parse được và 31 local file/anchor links hợp lệ theo headings.

Phạm vi:

- Contracts: dtype/shape/finite/sample rate; frozen fields; revalidation; JSON diagnostics.
- I/O: float WAV giữ cả values vượt +/-1; không overwrite; stereo mean; antiphase cancellation; empty/non-WAV rejection.
- Resampling: output length/dtype/rate và không mutate input; 1 kHz passband amplitude trong 0.005; alias từ 6 kHz xuống 2 kHz suy giảm ít nhất 30 dB so với bỏ xen kẽ mẫu, theo fixture 16 -> 8 kHz và bỏ 50 ms ở mỗi biên.
- Reconstruction: silence, seeded random, tone, impulse đầu/cuối; lengths 1,127,255,256,511,512,513,16000,16001; mục tiêu atol=1e-6, rtol=0 trên fixtures biên độ <=1.
- Axes/scaling: 257 bins, 31.25 Hz/bin, 8 ms/frame, valid-frame mask, DC magnitude.
- Invalid spectrum/config; modified spectrum inverse; visualization không thay amplitudes; silence plot không NaN/Inf.
- CLI: synthetic input và PCM16 stereo 48 kHz -> mono 16 kHz; paths có spaces; từ chối output directory có sẵn.

Demo mặc định đã chạy và mở hai PNG để kiểm tra trực tiếp:

```text
artifacts/m1/run-bej93h3l/
```

| Đại lượng thực đo của demo | Giá trị |
| --- | --- |
| Input/output | 32000 samples, 16000 Hz, 2 s |
| Spectrum shape | (257, 253) |
| Fully observed frames | 247 |
| Max absolute error sau cast float32 | 0.0 |
| RMS error sau cast float32 | 0.0 |

Sai số 0.0 là kết quả so sánh hai arrays float32 trong run này; không chứng minh phép biến đổi số học chính xác tuyệt đối ở mọi độ chính xác/configuration. Các frame biên làm T lớn hơn phép chia đơn giản N/hop.

Ảnh được xem trực tiếp: waveform input/reconstruction chồng khớp, difference bằng 0 ở độ chính xác đã báo; spectrogram có hai dải tones phù hợp và noise nền, nhãn/trục/colorbar đọc được. Không dùng ảnh để thay thế numerical tests.

Chưa có: subjective speech listening test, tests trên recording người dùng, noise estimation/denoising, GUI, ML hoặc performance comparison. File WAV synthetic đã tạo để người dùng có thể nghe; chưa tuyên bố đã nghe bằng thiết bị audio.

## 6. Key Takeaways

- Giữ sample rate cùng waveform; đừng nhầm đổi metadata với resampling.
- STFTResult giữ đủ metadata để inverse trả đúng original length, kể cả một mẫu.
- Padding không phải noise quan sát được; valid_frame_mask phân biệt hai loại frame.
- Dùng cùng scaling/window/phase conventions giữa analysis và synthesis.
- Round-trip tốt chứng minh phần nền bảo toàn tín hiệu, chưa chứng minh chất lượng khử nhiễu.

## 7. Knowledge Check

1. Với n_fft=512 và input thực, tại sao có 257 one-sided frequency bins?
2. Với audio chỉ một mẫu, tại sao cần nhớ original_length thay vì trả toàn bộ inverse output?
3. Reconstruction error bằng 0 có chứng minh ứng dụng đã giảm noise không? Vì sao?

## 8. Next Step

M2 sẽ xây noise estimation và Spectral Subtraction trên nền này sau khi chủ dự án phản hồi/duyệt. Thành viên 2 có thể import shared core để triển khai Evaluation theo [team handoff](team_handoff.md), với approval thực thi tương ứng; chưa có metric/runner implementation trong M1.

Nguồn đối chiếu: [SciPy ShortTimeFFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html), [resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html), [SoundFile](https://python-soundfile.readthedocs.io/). Khi thực hiện đã đọc source SciPy 1.18.1/SoundFile 0.14.0 đang cài; một số trang docs online vẫn ghi version khác.
