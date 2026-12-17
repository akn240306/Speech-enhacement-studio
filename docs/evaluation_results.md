# Evaluation — kết quả đo thực tế

Ngày trình bày dữ liệu: 2026-12-13.

Run: `test-6ex3hn1g`; split **test**; **45 cases / 900 measured rows**.

## 1. Protocol và phạm vi

Cùng noisy WAV cho Noisy baseline, Spectral Subtraction, Wiener và Neural; noise_reference=None. CPU, native thread request 1/Torch threads 1, 1 warm-up và 5 measured calls/case/method. Defaults DSP và checkpoint epoch 2 được freeze trước khi đo test, không retune theo kết quả.

Máy đo: **AMD Ryzen AI 9 365 w/ Radeon 880M**, Linux-7.0.0-48-generic-x86_64-with-glibc2.43; Python 3.12.16.

SNR là full-recording waveform fidelity: 10 log10(sum(clean²)/sum((clean-output)²)). Không normalize/gain-match/crop/shift/VAD. Trung bình metrics trong case trước, sau đó macro-average cases. Timing: median 5 calls trong case, rồi trung bình các case medians; không gồm đọc WAV, load model, copies, metrics hoặc plots. Noisy copy time không phải denoise latency.

## 2. Bảng tổng hợp

| Method | Input SNR dB | Output SNR dB | Improvement dB | SD Improvement giữa cases | Mean case-median ms | RTF | OK rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| noisy | 5.000 | 5.000 | 0.000 | 0.000 | copy-only | copy-only | 225 |
| spectral_subtraction | 5.000 | 5.660 | 0.660 | 0.409 | 11.205 | 0.00280 | 225 |
| wiener | 5.000 | 6.054 | 1.054 | 0.648 | 11.096 | 0.00277 | 225 |
| neural_spectral_masking | 5.000 | 5.265 | 0.265 | 1.299 | 13.113 | 0.00328 | 225 |

Common complete cases: **45/45**. Execution counts: `{'ok': 900}`. Missing/nonfinite/failure counts đầy đủ trong summary.json; bảng này không được dùng để xếp hạng unpaired means khi coverage khác nhau.

SD là độ phân tán mô tả của case means trong pilot, không phải confidence interval hoặc chứng cứ significance.

Trong phép đo này, thứ tự **mean waveform SNR Improvement** là: wiener > spectral_subtraction > neural_spectral_masking. Đây là thứ tự theo metric/split đã chọn; không đồng nghĩa thứ tự intelligibility hoặc mọi môi trường.

## 3. Theo điều kiện nhiễu

### Theo requested SNR

| Điều kiện | n common cases | spectral_subtraction | wiener | neural_spectral_masking |
|---|---:|---:|---:|---:|
| `{"requested_snr_db": 0.0}` | 15 | 0.669 | 1.079 | 0.924 |
| `{"requested_snr_db": 5.0}` | 15 | 0.550 | 0.888 | 0.732 |
| `{"requested_snr_db": 10.0}` | 15 | 0.760 | 1.195 | -0.862 |


Các số ở bảng trên là **mean SNR Improvement (dB)**.

### Theo noise label

| Điều kiện | n common cases | spectral_subtraction | wiener | neural_spectral_masking |
|---|---:|---:|---:|---:|
| `{"noise_type": "car"}` | 19 | 1.011 | 1.615 | -0.525 |
| `{"noise_type": "typing"}` | 26 | 0.403 | 0.644 | 0.842 |

Các số ở bảng trên là **mean SNR Improvement (dB)**.

### Theo noise label × requested SNR

| Điều kiện | n common cases | spectral_subtraction | wiener | neural_spectral_masking |
|---|---:|---:|---:|---:|
| `{"noise_type": "car", "requested_snr_db": 0.0}` | 9 | 0.899 | 1.446 | 0.343 |
| `{"noise_type": "car", "requested_snr_db": 10.0}` | 6 | 1.157 | 1.823 | -2.005 |
| `{"noise_type": "car", "requested_snr_db": 5.0}` | 4 | 1.045 | 1.682 | -0.257 |
| `{"noise_type": "typing", "requested_snr_db": 0.0}` | 6 | 0.323 | 0.529 | 1.797 |
| `{"noise_type": "typing", "requested_snr_db": 10.0}` | 9 | 0.496 | 0.776 | -0.100 |
| `{"noise_type": "typing", "requested_snr_db": 5.0}` | 11 | 0.370 | 0.600 | 1.092 |

Các số ở bảng trên là **mean SNR Improvement (dB)**.


**Chú ý thiết kế nhóm:** car có 19 cases, typing có 26; từng ô noise×SNR chỉ có 4–11 cases. Đây không phải thiết kế factorial cân bằng hoặc cùng một utterance ở mọi SNR. Breakdown là mô tả các subsets hiện có, không cô lập tác động nhân quả của noise type hay SNR.

## 4. Phân tích từng case

| Method | Cases Improvement >0 | Cases Improvement <0 | Worst case / dB | Best case / dB |
|---|---:|---:|---|---|
| spectral_subtraction | 45 | 0 | test-000040 / 0.030 | test-000026 / 1.548 |
| wiener | 45 | 0 | test-000040 / 0.053 | test-000026 / 2.459 |
| neural_spectral_masking | 32 | 13 | test-000008 / -4.051 | test-000039 / 2.378 |

Worst/best được chọn **sau khi xem kết quả**, chỉ để phân tích lỗi. Preview cases được chọn từ metadata trước scores (một case/noise×SNR); không thay case vì output tệ.


### Case study hậu nghiệm: neural worst case

`test-000008`, car noise, input SNR 10.000 dB → neural output SNR 5.949 dB, Improvement **-4.051 dB**. Residual energy tăng khoảng **2.542 lần** so với noisy input. Output RMS chỉ bằng **0.813× clean RMS**, trong khi noisy RMS khoảng 1.048× clean RMS. Audio nhỏ hơn không tự chứng minh gần clean hơn.

Projection gain `dot(clean,output)/dot(clean,clean)` khoảng **0.703** ở neural (noisy khoảng 0.999). Đây là diagnostic hình học của waveform; không phải gain-match dùng để sửa scores, không phân rã được true residual noise và speech distortion. Kết quả gợi ý cần xem attenuation và waveform mismatch; chưa xác định nguyên nhân training/model bằng một case. Chi tiết công thức và số đầy đủ ở `case_diagnostics.json` của evidence bundle.

![Posthoc neural worst case: cùng axes và scaling](assets/evaluation/test-6ex3hn1g/neural_worst_posthoc_waveforms.png)

Case được chọn sau scores để phân tích lỗi, không thay thế bộ previews chọn trước. Không có thêm inference, không thay config/model hoặc benchmark metrics.

## 5. Hình và audio

![Mỗi điểm là một case, hình thoi đen là macro mean; giữ cả điểm âm.](assets/evaluation/test-6ex3hn1g/improvement_cases.png)

Mỗi điểm là một case, hình thoi đen là macro mean; giữ cả điểm âm.

![Output SNR theo requested input SNR, có Noisy baseline.](assets/evaluation/test-6ex3hn1g/output_snr_by_input_ordered.png)

Output SNR theo requested input SNR, có Noisy baseline.

![Output SNR theo noise label.](assets/evaluation/test-6ex3hn1g/output_snr_by_noise.png)

Output SNR theo noise label.

![Mỗi giá trị timing là median các repeats trong một case; bỏ copy baseline.](assets/evaluation/test-6ex3hn1g/latency_cases.png)

Mỗi giá trị timing là median các repeats trong một case; bỏ copy baseline.

Audio run 0 của mọi case/method có trong `waveforms/`, được map bởi `outputs.json`. `previews/index.json` chứa các cases chọn trước, file stems và common listening gain. Raw WAV giữ nguyên scaling cho audit; listening copies dùng chung gain trong case, không dùng để tính metric.

**Chưa có subjective listening/MOS study.** Không tự kết luận speech dễ hiểu hoặc ít khó chịu hơn chỉ từ SNR/plots.

## 6. Audit độc lập

Đã readback **180 WAV outputs**, kiểm file/decoded hashes và tính SNR lại bằng dot products float64 cho **900 rows** có cùng output hash. Sai khác lớn nhất: **3.91e-14 dB**. Không chạy inference lại để tạo đáp án.

## 7. Giới hạn và phát biểu được phép

Custom pilot lấy từ upstream training, không phải official MS-SNSD test. 45 mixtures chỉ dùng 43 clean source IDs, 9 filename groups và 2 noise source files: ['noise:Car_1', 'noise:Typing_5']. Speaker/original-recording identity và per-file license mapping chưa được xác minh đầy đủ. Crops/cases có thể phụ thuộc cùng nguồn; không xem số mixtures là số người độc lập.

Timing đo trên một máy, một fixed method order; còn ảnh hưởng cache/scheduling/power/background load. Native thread env variables là requests; Torch thread count được đọc lại. RTF thấp là bằng chứng chi phí offline ở đây, chưa chứng minh streaming real-time.

Training mask MSE khác waveform SNR. Đây là ba baselines cụ thể, không đại diện cho toàn bộ DSP hoặc deep learning. Giữ cả negative Improvements và không retrain/retune để làm bảng test đẹp hơn.

## 8. Tái lập

```bash
python -B examples/evaluate_m5.py --config configs/evaluation_pilot.json --final-test
python -B examples/evaluation_report.py --run-dir RESULTS_DIRECTORY
```

Thay RESULTS_DIRECTORY bằng folder mới thực tế được CLI in ra. Run mới có thể khác timing; chỉ kỳ vọng tái lập numerical outputs trong runtime tương thích. run.json/facts.json/audit.json và frozen config ghi đủ hashes/versions/protocol.
