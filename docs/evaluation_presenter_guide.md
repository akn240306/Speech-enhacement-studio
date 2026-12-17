# Hiểu và bảo vệ phần Evaluation — tài liệu cho người thuyết trình

Ngày biên soạn: 2026-12-13. Đọc cùng [kết quả thực đo](evaluation_results.md), [kịch bản/slide](evaluation_presentation.md), [tutorial/code walkthrough](evaluation_tutorial.md) và [prompt học cùng GPT](evaluation_gpt_tutor_prompt.md).

Mục tiêu là giải thích được **nhóm đo cái gì, đo thế nào, con số nói được gì và chưa nói được gì**. Không cần học thuộc toàn bộ source. Cần tự tính được ví dụ nhỏ, lần theo một case thật trong raw rows và trả lời đúng giới hạn.

## 1. Đọc theo đường nào?

| Lượt | Việc làm | Tự kiểm tra |
|---|---|---|
| 1 | Đọc mục 2–5, làm bài tính tay | Tự suy ra SNR và giải thích vì sao silent output có thể Improvement dương |
| 2 | Đọc protocol và báo cáo thật | Chỉ ra split, số cases, methods, metric, repeat unit và máy đo |
| 3 | Mở code theo mục 8 | Lần theo noisy → enhance → metrics; chứng minh clean không vào inference |
| 4 | Tập kịch bản 7–10 phút | Nói được mỗi hình đo gì, mỗi điểm là gì, đơn vị và giới hạn |
| 5 | Nhờ người/GPT hỏi mục 10 | Trả lời trước, rồi mới xem gợi ý; sửa phần chưa hiểu |

Thời lượng học tùy nền tảng. Việc đọc hết file chưa chứng minh đã nắm vững; hãy dùng bài tập và câu hỏi để kiểm tra.

## 2. Bài toán và các từ cần hiểu

**Speech enhancement** ở đây là nhận audio có lời nói lẫn nhiễu, tạo một waveform gần clean speech hơn. Ứng dụng hiện xử lý một buffer/file offline, chưa phải microphone streaming.

| Từ | Nghĩa trong project |
|---|---|
| Waveform | Dãy biên độ tín hiệu theo thời gian |
| Sample | Một phần tử trong dãy đó |
| Sample rate | Số samples/giây; 64.000 samples ở 16.000 Hz dài 4 giây |
| Clean `s` | Tín hiệu tham chiếu mong muốn giữ lại |
| Noise `v` | Thành phần nhiễu dùng khi tạo mixture có kiểm soát |
| Noisy `x=s+v` | Tín hiệu đưa vào denoiser |
| Enhanced `y` | Tín hiệu thuật toán trả về |
| Reference | Tín hiệu mốc để tính phép đo; ở đây là clean đúng cặp |
| Baseline | Mốc so sánh; Noisy cho biết trước khi lọc đạt mức nào |
| Case | Một cặp noisy/clean cụ thể với metadata nguồn/SNR/split |
| Runner | Vòng lặp tự gọi methods trên cùng cases và ghi từng lượt đo |
| Protocol | Quy định dữ liệu, cấu hình, phép đo và tổng hợp trước thí nghiệm |
| Residual/error | `s-y`: chứa cả noise còn lại lẫn speech distortion |
| Leakage | Thông tin từ tập đánh giá lọt vào bước học/chọn cấu hình, làm kết quả quá lạc quan |

Điều cần phân biệt: `AudioBuffer` là gói dữ liệu; `Denoiser.enhance` là hàm xử lý; `EnhancementResult` chứa waveform đầu ra và thông tin xử lý. `BenchmarkRow` là kết quả **một measured call**, không phải một recording mới độc lập.

## 3. SNR — tự suy ra công thức và kiểm tra bằng tay

Với clean `s` và tín hiệu cần đánh giá `z`:

\[
E_s=\sum_n s[n]^2,\qquad E_e=\sum_n(s[n]-z[n])^2,
\]
\[
\mathrm{SNR}(s,z)=10\log_{10}\frac{E_s}{E_e}.
\]

`n` là chỉ số sample. Tổng bình phương ở đây là năng lượng dạng số của một đoạn rời rạc, không phải số joule đã hiệu chuẩn. Vì đang lấy tỉ số hai đại lượng cùng kiểu, SNR không có đơn vị vật lý; biểu diễn theo dB.

Tại sao 10 chứ không phải 20? Công thức đang dùng năng lượng đã bình phương. Với một tỉ số biên độ tương ứng, `10 log10(A²/B²)=20 log10(A/B)`; không nhân 20 thêm lần nữa vào energy ratio.

Ví dụ **giả để tính tay**, không phải kết quả speech test:

```text
s = [1, -1, 1, -1]
v = [.5, .5, -.5, -.5]
x = s + v
sum(s²) = 4
sum((s-x)²) = sum(v²) = 1
Input SNR = 10 log10(4/1) = 6.0206 dB
```

Tăng noise amplitude gấp đôi → energy noise gấp bốn → input SNR thành 0 dB. Không cần nghe file để biết đáp án toán học. Dãy 4 samples chỉ dùng kiểm tra metric; DSP automatic có yêu cầu độ dài riêng nên không dùng ví dụ này làm input chạy DSP.

Trong benchmark:

```text
Input SNR       = SNR(clean, noisy)
Output SNR      = SNR(clean, enhanced)
SNR Improvement = Output SNR - Input SNR
```

Với cùng clean khác zero và các SNR hữu hạn:

\[
\Delta\mathrm{SNR}=10\log_{10}\frac{\sum(s-x)^2}{\sum(s-y)^2}.
\]

Improvement 3.0103 dB nghĩa là residual energy giảm hai lần theo định nghĩa này. Residual gồm cả noise và speech distortion, nên không nói “noise riêng giảm hai lần” nếu chưa có phép phân rã phù hợp.

### Những điều kiện không được bỏ qua

GUI có bước chuẩn bị noisy/clean bằng cùng mono/resampling utility, công bố format trước/sau; SNR tính trên hai buffers đã chuẩn bị. Benchmark M5 vẫn yêu cầu WAV native mono/16 kHz và đúng hashes từ manifest. Đây là preprocessing ngoài metric, không phải tự align/normalize bên trong công thức. Xem [reference loading](clean_reference_loading.md).

- Cùng recording, sample rate, length và alignment: sample thứ n phải ứng với cùng thời điểm. Đúng shape/rate chưa tự chứng minh đúng recording/alignment.
- Không tự normalize/gain-match/shift/crop trước metric. Nếu làm, bạn đang đổi câu hỏi đánh giá.
- Cast cả hai arrays sang float64 **trước subtraction**, rồi mới tính năng lượng. Đổi dtype sau khi phép trừ float32 đã overflow không sửa được lỗi trước đó.
- Đây là **full-recording waveform SNR**, không phải SI-SNR, segmental SNR hoặc active-speech-only SNR. Khoảng nghỉ vẫn được tính.

### Trường hợp đặc biệt

| Điều kiện | Kết quả |
|---|---|
| Clean energy >0, residual energy >0 | Số dB hữu hạn, có thể âm |
| Clean energy >0, residual energy =0 | `value=None`, `status=positive_infinity` |
| Clean energy =0 | `value=None`, `status=undefined_reference`, kể cả hai tín hiệu đều zero |
| Operand SNR không hữu hạn | Improvement `None`, `nonfinite_operand` |
| Call lỗi/chưa tính | `not_computed`, không biến thành 0 |

Trong JSON, Python `None` trở thành `null`; status giữ ý nghĩa. Không cộng epsilon tùy ý để tạo một điểm finite cho perfect reconstruction/silence. Không lấy `inf-inf` làm Improvement.

## 4. Vì sao SNR tăng vẫn có thể nghe rất tệ?

Giả sử thuật toán trả **toàn zeros**. Khi clean khác zero, residual bằng clean, nên output SNR luôn **0 dB**. Nếu input SNR là -6.02 dB, Improvement thành +6.02 dB dù speech đã bị xóa hết.

Vì vậy, phát biểu đúng là: “Output gần clean hơn theo squared waveform error trên protocol này.” Chưa được đổi thành “dễ hiểu hơn”, “giữ giọng tự nhiên hơn” hoặc “người nghe thích hơn”.

Độ dễ hiểu, chất lượng cảm nhận và waveform fidelity là những câu hỏi khác nhau. Bài báo MS-SNSD cũng thảo luận cả phép đo objective và subjective, không coi một metric đủ thay thế mọi bằng chứng. [Reddy et al., Interspeech 2019](https://www.isca-archive.org/interspeech_2019/reddy19_interspeech.html).

Project cung cấp waveform/spectrogram và listening copies để phân tích thêm. Chưa có người nghe thực hiện protocol thì trạng thái là **chưa listening study**, không tự ghi MOS hoặc nhận xét âm thanh do suy đoán từ hình.

## 5. Ba thuật toán được so sánh là gì?

| Method | Ý tưởng | Assumption/giới hạn cần nói |
|---|---|---|
| Spectral Subtraction | Ước lượng noise power rồi trừ khỏi noisy power, có floor để tránh âm/triệt quá mức | Noise estimate sai có thể để sót noise hoặc xóa speech |
| Wiener baseline | Dùng noisy power và noise estimate để suy ra signal power không âm, từ đó tạo gain | Đây là plug-in approximation, không phải bộ Wiener lý tưởng biết true spectra |
| Tiny Neural Masking | MLP nhận noisy log-magnitude context, dự đoán amplitude mask và áp vào noisy complex STFT | Phụ thuộc dữ liệu train/target/model nhỏ; dùng noisy phase, không bảo đảm generalization |

**STFT** chia waveform thành các cửa sổ ngắn để theo dõi spectrum theo thời gian; **iSTFT** dựng lại waveform. Cả ba dùng utility/config chung: 16 kHz, FFT/window 512 samples =32 ms, hop 128 samples =8 ms, 257 one-sided frequency bins. [SciPy ShortTimeFFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html).

Automatic noise estimation chọn khoảng 20% complete frames có energy thấp nhất, yêu cầu ít nhất 5 complete frames ở defaults. Energy thấp không bảo đảm noise-only: speech nhẹ có thể bị lẫn, noise thay đổi nhanh có thể không được đại diện. Manual profile là quan sát noise-only riêng; benchmark chung này không dùng manual vì neural không nhận profile.

Neural có context 5 frames, input dimension 1285, hai hidden layers 128 và output 257, tổng 214.273 parameters. Training normalization chỉ fit train; validation chọn checkpoint epoch 2. Inference dùng weights/stats đã lưu và `inference_mode`, không cập nhật weights. Inference mode tắt autograd; code còn gọi `model.eval()` riêng. [PyTorch inference_mode](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html).

Target IRM dùng `sqrt(P_clean/(P_clean+P_noise))`, both-zero được quy định 0. Đây là adaptation sang STFT và tiny MLP của project, không tái hiện toàn bộ paper dùng Gammatone và cấu hình mạng khác. [Wang, Narayanan & Wang 2014, Eq. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4293540/).

Mask MSE giảm trong validation không tự kéo theo waveform SNR tăng ở test: target/loss/miền đo khác nhau, phase và reconstruction vẫn ảnh hưởng, và dữ liệu test có điều kiện khác. Nếu một method thắng/thua ở bảng thật, lấy bảng làm kết quả, không sửa test để ép narrative.

## 6. Protocol — thuộc được những quy định nào?

1. **Dữ liệu:** custom pilot M5, 45 test mixtures dài 4 giây, requested SNR 0/5/10 dB, 15 cases/mức. Đây là custom split từ upstream training, không phải official MS-SNSD test.
2. **Methods:** Noisy baseline + ba denoisers, cùng case list. DSP defaults và checkpoint đã chọn bằng validation được freeze trong `configs/evaluation_pilot.json` trước test.
3. **Inference:** chỉ noisy và `noise_reference=None`. Clean nằm ngoài denoiser, dùng cho metrics. `noise_path` chỉ là metadata ground-truth component, không được load làm observed profile.
4. **Timing:** cùng máy CPU, native thread request 1, Torch threads 1; constructor/checkpoint load ở ngoài timer.
5. **Repeats:** mỗi case/method có 1 warm-up không ghi row và 5 measured calls có rows. 45×4×5=900 rows; vẫn chỉ 45 speech cases.
6. **Tổng hợp:** metrics mean trong case trước rồi macro mean theo cases; thời gian median repeats trong case rồi mean các case medians.
7. **Failures:** giữ hàng lỗi và statuses; không âm thầm bỏ case khó. Báo common complete cases khi so sánh paired.
8. **Minh họa:** chọn một case/noise label×SNR từ metadata trước scores. Worst/best sau scores chỉ là phân tích hậu nghiệm, phải ghi rõ cách chọn.

**Freeze** là ghi lại rồi giữ nguyên protocol trước khi mở test scores. Cấu hình, hashes, case IDs, source hashes và versions nằm trong run metadata. Nếu đổi sau khi xem test, kết quả mới là exploratory trên test đã được sử dụng, không còn là một lần test độc lập mới.

## 7. Đọc bảng/biểu đồ thế nào?

Mở [evaluation_results.md](evaluation_results.md), thực hiện theo thứ tự:

1. Đọc split, số cases, máy đo và method configs. Xác nhận đó là test report, không nhầm validation smoke.
2. Đọc execution/finite/undefined/failure counts trước mean. Nếu số cases khác nhau, unpaired means có thể thiên lệch.
3. So output SNR và Improvement với Noisy; giữ giá trị âm. Noisy Improvement phải bằng 0 khi input hữu hạn.
4. Xem từng noise/SNR group: mean tổng có thể che method tệ ở một nhóm.
5. Đọc scatter: mỗi điểm là một case mean qua repeats. Điểm âm nghĩa là residual energy lớn hơn noisy theo metric; hình thoi đen là macro mean.
6. Đọc latency: mỗi giá trị là median repeats của một case. Baseline copy bị loại khỏi so sánh tốc độ denoise.
7. Xem case minh họa/worst cases, rồi đọc limits trước khi viết kết luận.

### Macro mean và SD

Trung bình SNR dB qua cases khác với gộp toàn bộ waveforms rồi tính một SNR, hoặc lấy log của mean energy ratios. Ví dụ hai ratios 1 và 10 cho mean dB =5, còn `10log10((1+10)/2)` khoảng 7.4 dB. Project chọn macro mean dB để mỗi case có trọng số bằng nhau; không âm thầm đổi aggregation.

SD trong report là **population standard deviation của case means trong tập pilot**, mô tả độ phân tán. Nó không phải confidence interval (CI — khoảng ước lượng thống kê cần giả định phù hợp cách lấy mẫu). Ở đây chưa xây CI. Năm repeats chủ yếu để đo timing ổn định hơn; cùng một case được chạy lại không tạo thêm thông tin độc lập về generalization.

### RTF

`RTF = elapsed_seconds / audio_duration_seconds`. Ví dụ số học: audio 4 giây xử lý 0.02 giây → RTF 0.005. Dùng **số thực trong report** khi thuyết trình, không dùng ví dụ này như kết quả.

RTF <1 cho thấy xử lý offline nhanh hơn độ dài đoạn audio trong điều kiện đo. Chưa chứng minh streaming real-time: còn buffering, scheduling/deadlines, I/O và future context. Mạng hiện dùng context có frames tương lai và STFT cửa sổ có biên, không tuyên bố causal streaming.

GUI đo một call với background GUI workload, không có benchmark warm-up/repeat protocol. Dùng cùng timer boundary không bắt buộc con số GUI bằng mean case-median trong benchmark. Để so tốc độ, dùng bảng benchmark cùng điều kiện.

## 8. Nối kiến thức với code và bằng chứng

| Muốn chứng minh | Mở file/function |
|---|---|
| Metric formula/statuses | [metrics.py](../src/speech_enhancement/evaluation/metrics.py): `snr_db`, `snr_improvement` |
| Kiểu dữ liệu case/row | [schemas.py](../src/speech_enhancement/evaluation/schemas.py) |
| Clean không vào inference | [runner.py](../src/speech_enhancement/evaluation/runner.py): call `measure_enhancement(denoiser, x, noise_reference=profile)` |
| Boundary thời gian | [timing.py](../src/speech_enhancement/processing/timing.py) |
| Không truyền cùng mutable array cho mọi method | `private_copy` và input mutation check trong runner |
| Repeats, errors và output hash | `run_benchmark`, `waveform_sha256` |
| Case-first aggregation | [reporting.py](../src/speech_enhancement/evaluation/reporting.py): `summarize` |
| Model/config/data nào được chạy | [evaluate_m5.py](../examples/evaluate_m5.py), [frozen config](../configs/evaluation_pilot.json), `run.json` |
| Không inference thêm để tạo “đáp án” | [evaluation_report.py](../examples/evaluation_report.py): readback raw WAV, independent dot-product SNR |
| GUI chỉ dùng clean cho metrics | [window.py](../src/speech_enhancement/gui/window.py), [service.py](../src/speech_enhancement/processing/service.py) |
| Tests thật ở đâu | `tests/test_evaluation_runner.py`, `test_evaluation_reporting.py`, `test_evaluation_integration.py`, `test_evaluation_gui.py` |

Hash waveform gắn row với decoded samples; hash file kiểm tra bytes của WAV. Hai WAV có cùng samples nhưng header/container khác có thể có file hash khác; đó là lý do có cả hai loại. Hash không chứng minh source/speaker identity hay giấy phép.

## 9. Giới hạn cần chủ động hiểu

- **Pilot nhỏ:** 45 mixtures, chỉ hai noise source files ở test. Mỗi noise label chỉ được đại diện bởi một file; 19 car cases không phải 19 car recordings độc lập. Xem số source IDs/groups thực dùng trong report; không gọi 45 cases là 45 người.
- **Identity chưa đủ bằng chứng:** group theo filename giúp tránh một số chia chéo, nhưng speaker/original-recording identities chưa được xác minh đầy đủ. Không tuyên bố đã chứng minh speaker-independent generalization.
- **Không có MOS/STOI/PESQ:** SNR/timing/plots là các bằng chứng hiện có; chưa nghiên cứu cảm nhận của người nghe.
- **Một cấu hình cho mỗi method:** không đại diện cho mọi classical DSP hoặc neural network; không tuyên bố “deep learning luôn thắng DSP”.
- **Một máy, thứ tự methods cố định:** timing còn chịu scheduling/cache/load/power; không có significance test hoặc cam kết latency trên mọi máy.
- **Noisy phase:** masks không dự đoán clean phase; mất/méo speech vẫn có thể xảy ra.
- **Licensing/provenance:** MIT code license không tự là giấy phép của mọi source audio; mapping từng original file hiện chưa đầy đủ. [MS-SNSD upstream](https://github.com/microsoft/MS-SNSD).

Phân biệt **kết quả đo được**, **giải thích có thể đúng** và **điều chưa được kiểm tra**. Nếu neural kém ở một case, có thể liên quan training/domain/target nhưng bảng SNR đơn lẻ chưa xác định nguyên nhân; không biến phỏng đoán thành kết luận nhân quả.

## 10. Bộ câu hỏi phản biện và cách lập luận

**Các mốc số liệu của run hiện tại:** Wiener +1.054 dB, SS +0.660 dB, Neural +0.265 dB mean Improvement; Neural có 13/45 cases âm. Test có 43 clean source IDs/9 filename groups; car 19 cases, typing 26. Các ô noise×SNR chỉ có 4–11 cases, không cân bằng factorial và không cùng utterance ở mọi SNR: breakdown mô tả subsets, không chứng minh tác động nhân quả riêng của SNR/noise type.

### 1. “Tại sao cần Noisy baseline?”
Để biết chất lượng trước khi lọc. Output SNR cao/thấp chỉ có ý nghĩa cải thiện khi đối chiếu cùng input/reference. Noisy Improvement bằng 0 là sanity check; copy time không xếp như denoiser speed.

### 2. “Ground-truth noise có sẵn, sao không dùng để estimate noise?”
Vì inference thực tế không có component noise đã tách. Dùng nó sẽ tạo oracle experiment khác với bài toán ứng dụng. Benchmark hiện chỉ dùng noisy; noise component thuộc data/training/reference audit.

### 3. “Clean reference có lọt vào model không?”
Chỉ ra call site trong runner/GUI: enhance nhận noisy và optional observed profile; clean được dùng sau đó để tính metrics. Spy tests kiểm tra arguments. Constructor cũng không được giữ clean cho từng case.

### 4. “Noise profile có phải file noise của mixer không?”
Không. Profile là quan sát noise-only riêng cùng điều kiện/scaling. Ground-truth component được biết do ta tạo mixture, nên không giả làm quan sát thật. Benchmark chung không dùng manual profile.

### 5. “SNR âm có phải lỗi code?”
Không. Error energy lớn hơn clean energy thì ratio <1 nên log âm. Identity/case tính tay và finite statuses giúp phân biệt số âm hợp lệ với lỗi tính toán.

### 6. “Cứ tắt tiếng thì noise hết, vậy score có tốt không?”
Silent output có output SNR 0 dB khi clean khác zero. Nó có thể Improvement dương trên input SNR âm nhưng mất toàn bộ speech. Đó là counterexample cho suy luận SNR tăng = nghe tốt.

### 7. “Vì sao không normalize mỗi output trước khi đo?”
Vì gain sai cũng là một phần waveform error. Normalize riêng đổi phép đánh giá và có thể che distortion. Listening copies có common gain riêng, không đi vào metrics.

### 8. “Sao không dùng SI-SNR/STOI/PESQ?”
Phạm vi đã chốt là full-recording waveform SNR và timing; nó có định nghĩa minh bạch, kiểm tra bằng tay được và nhạy scaling/alignment. SI-SNR trả lời câu hỏi có bỏ qua global scale, còn các perceptual metrics bổ sung khía cạnh khác. Không nói SNR thay thế chúng; thêm metric cần implementation/protocol riêng và ghi rõ thay đổi.

### 9. “Sao model loss giảm mà SNR không nhất thiết tốt hơn?”
Loss là MSE giữa predicted mask và IRM target ở feature domain; SNR là residual waveform sau áp mask/noisy phase/iSTFT trên dữ liệu khác. Mục tiêu, trọng số và generalization khác nhau. Phải đo, không suy từ loss.

### 10. “Wiener không phải tối ưu à?”
Optimality phụ thuộc giả định và biết/ước lượng đúng các thống kê cần thiết. Code này dùng instantaneous plug-in estimates và floor, nên gọi practical Wiener baseline; không nhận true signal/noise spectra.

### 11. “Cùng STFT có làm so sánh bất công với neural không?”
Đây là thiết kế kiểm soát representation/reconstruction để so ba implementations trong project. Không phải benchmark toàn bộ lĩnh vực. Một model waveform hoặc STFT khác là experiment khác cần protocol riêng.

### 12. “Vì sao chọn test 45 cases?”
Đó là pilot đã chuẩn bị trong ngân sách project, cân bằng 15 cases/mức SNR. Thuận tiện không đồng nghĩa đủ đại diện. Báo giới hạn nguồn noise/group identities và không suy rộng quá dữ liệu.

### 13. “Chứng minh không leakage như thế nào?”
Nêu bằng chứng cụ thể: group/member/path/byte-hash/decoded-hash audits, train-only normalization, validation chọn checkpoint, test không dùng chọn cấu hình. Đồng thời thừa nhận chưa xác minh đầy đủ speaker/original-recording identity hoặc near-duplicates; không nói đã loại mọi leakage.

### 14. “45×5=225 samples độc lập cho mỗi method chứ?”
Không. Đó là 225 calls trên 45 cases; repeats dùng chủ yếu cho timing. Cùng source/crops còn có thể phụ thuộc, nên không tăng n độc lập hoặc confidence bằng cách nhân repeats.

### 15. “Tại sao median trước rồi mean?”
Median giảm tác động một repeat bị scheduling gián đoạn. Mean các case medians cho mỗi recording trọng số như nhau. Raw times vẫn được giữ; đây là lựa chọn protocol, không phải công thức duy nhất.

### 16. “Thời gian có tính đọc WAV/load model không?”
Không trong enhance-only. Nó gồm các bước bên trong enhance như STFT/noise estimation/forward/iSTFT. Setup time ghi riêng; không gọi enhance-only là end-to-end app startup latency.

### 17. “RTF <1 tức là real-time?”
Chưa. Nó mô tả tốc độ offline ở điều kiện đo. Streaming còn cần causal/buffering/deadline/I/O checks; model context hiện dùng frames tương lai.

### 18. “Một method lỗi ở case khó, bỏ case đó rồi lấy mean được không?”
Phải giữ failure counts. Mean trên các tập khác nhau có thể thiên lệch. Báo common complete cases cho paired comparison và vẫn báo coverage của tập gốc.

### 19. “Mean cao hơn có statistically significant không?”
Report chưa có hypothesis test hoặc CI phù hợp cấu trúc phụ thuộc nguồn. SD là mô tả, không significance. Chỉ phát biểu chênh lệch đo được trong pilot; cần thiết kế thống kê/phạm vi dữ liệu khác để suy rộng.

### 20. “Biểu đồ đẹp có chứng minh nghe tốt?”
Không. Nó hỗ trợ kiểm tra waveform/spectral structure; cùng axes/color scale để tránh gây hiểu nhầm. Listening cần người nghe/protocol và dữ liệu ghi nhận thực tế.

### 21. “Có chọn toàn clips đẹp không?”
Preview cases được chọn bằng metadata trước scores, một case/noise×SNR. Worst/best là phân tích hậu nghiệm, ghi rõ nhãn; không thay preview xấu để tạo ấn tượng đẹp.

### 22. “Hàm metric tự test chính nó thì có đáng tin?”
Tests có đáp án tính tay, fake clock và negative mocks độc lập. Audit còn đọc WAV output đã lưu và tính lại bằng dot products/log-ratio, so hash với measured row; không chạy inference lần nữa để tạo expected output.

### 23. “Không có clean trong app thực tế thì tính SNR ở đâu?”
App vẫn denoise và đo thời gian. Reference SNR chỉ có khi người dùng nạp clean hợp lệ; không bịa clean estimate rồi gọi là ground-truth SNR. Các phương pháp no-reference quality là một scope khác.

### 24. “Ai làm phần nào? Bạn có hiểu code được hỗ trợ bởi GPT không?”
Trình bày đúng công việc thực tế: code Evaluation được triển khai với hỗ trợ của coding assistant theo specification nhóm; người trình bày cần giải thích/kiểm chứng và phân tích kết quả. Nếu chưa trực tiếp implement một phần, không nhận là tự viết từ đầu. Dùng walkthrough và tự chạy checks để nắm chắc ranh giới và bằng chứng.

### 25. “Demo GUI Neural tăng hơn 5 dB, sao mean test chỉ tăng 0.265 dB?”
GUI smoke dùng **một validation case** (`validation-000000`, +5.359 dB); final report dùng **45 test cases** và noise sources khác. Đó là hai tập khác nhau và demo chỉ chứng minh workflow. Không chọn một clip tốt để thay kết luận toàn test; giữ cả 13 neural cases âm.

### 26. “Metric full-recording có bị ảnh hưởng bởi khoảng nghỉ không?”
Có. Toàn bộ samples, gồm cả pauses, tham gia năng lượng. Giảm noise trong pauses có thể góp vào score mà chưa chứng minh speech active dễ hiểu hơn. Đây là phạm vi metric đã công bố; active-speech masking hoặc perceptual metrics sẽ là một protocol bổ sung, không âm thầm thêm sau khi xem test.

### 27. “Output nhỏ hơn, vậy chắc sạch hơn?”
Không. Worst neural case `test-000008` có RMS output/clean khoảng 0.813 nhưng SNR từ 10.000 xuống 5.949 dB, residual energy tăng khoảng 2.542 lần. Projection gain lên clean khoảng 0.703 chỉ là diagnostic hình học; không dùng để gain-match rồi sửa scores hoặc gọi nó là phần trăm speech còn lại. Xem case_diagnostics.json và hình hậu nghiệm trong report.

### 28. “Dự đoán đúng IRM thì có khôi phục clean hoàn hảo không?”
Không bảo đảm. Target là `sqrt(Ps/(Ps+Pv))`, còn complex mixture `X=S+V` có phase/cross-term. Ví dụ **một ô thời gian–tần số giả để tính tay**: S=1, V=-0.5 nên X=0.5; IRM=sqrt(1/1.25)≈0.8944. Dù dự đoán đúng mask, output mask×X≈0.4472, chưa bằng S=1. Mask bị giới hạn 0–1 cũng không thể khuếch đại X=0.5 lên 1. Đây là giới hạn của target/masking trong ví dụ, không chứng minh nguyên nhân của 13 cases âm. Training MSE và waveform error vì thế cần đo riêng.

## 11. Tự kiểm tra trước buổi bảo vệ

Không mở đáp án ở lượt đầu:

1. Tính tay Input SNR cho clean energy 8 và noise energy 2. Khi noise amplitude tăng 2 lần, kết quả mới là gì?
2. Input -5 dB, output 0 dB, Improvement +5 dB: hãy dựng một thuật toán có thể đạt điều đó nhưng vô dụng với speech.
3. Hai recordings lần lượt có 2 và 8 valid repeats. Vì sao mean theo 10 calls khác macro theo hai recordings?
4. Chọn một case từ report, tìm đủ row/run index/output WAV/hash, tự tính lại metric.
5. Chỉ ra vị trí bắt đầu/kết thúc timer và ba loại chi phí bị loại.
6. Một clean cùng rate/length nhưng lệch 128 samples: có hợp lệ về semantic alignment không? Có nên tự shift để nâng score không?
7. Chọn một bảng breakdown thật: mô tả thứ hạng, n và giới hạn bằng ba câu, không dùng từ “luôn luôn”.
8. Nêu hai bằng chứng giảm leakage và hai điều còn chưa xác minh.

Mức sẵn sàng đề xuất: tự giải được bài tính tay; tìm đúng bằng chứng trong code/raw files; giải thích được số thật với n/units; trả lời được giới hạn mà không tự thêm kết quả. Nếu chưa làm được, ôn lại phần tương ứng trước khi học thuộc lời thuyết trình.
