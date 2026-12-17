# Nội dung slide và kịch bản Evaluation — 7–10 phút

Ngày: 2026-12-13. Số liệu duy nhất dùng trong bài: **final test run `test-6ex3hn1g`**. Đọc [hướng dẫn hiểu/phản biện](evaluation_presenter_guide.md) trước khi tập nói; [báo cáo đầy đủ](evaluation_results.md) và [evidence bundle](../manifests/evaluation_pilot/test-6ex3hn1g/) dùng để tra lại.

Đây là nội dung và speaker notes bằng Markdown, không phải file PowerPoint. Khi chuyển thành slides, mỗi slide chỉ giữ các ý ngắn và hình/bảng được chỉ ra; phần “Lời nói” để tập giải thích. Không cần đưa toàn bộ source lên slide.

## Slide 1 — Evaluation trả lời câu hỏi gì? (40–50 giây)

**Trên slide:**

- Cải thiện waveform so với noisy input đến mức nào?
- Chi phí xử lý trên cùng CPU là bao nhiêu?
- Kết quả có công bằng, tái lập và có giới hạn gì?
- Noisy baseline / Spectral Subtraction / Wiener / Tiny Neural Masking.

**Lời nói:**

“Sau khi có ba phương pháp khử nhiễu và GUI, nhóm cần một phép so sánh thống nhất. Phần Evaluation gọi các phương pháp trên cùng noisy recordings, dùng clean đúng cặp để tính waveform SNR và đo thời gian xử lý. Nhóm đánh giá cả cải thiện lẫn trường hợp làm tệ đi. SNR ở đây đo mức gần clean theo sai số waveform; nhóm không đồng nhất nó với chất lượng cảm nhận của người nghe.”

**Nếu được hỏi:** Noisy là mốc trước khi lọc, không phải một denoising method; thời gian copy của baseline không được xếp hạng như tốc độ lọc.

## Slide 2 — Data và cách tránh so sánh thiếu công bằng (60–70 giây)

**Trên slide:**

| Thành phần | Quy định |
|---|---|
| Pilot M5 | 210 train / 45 validation / 45 test mixtures |
| Final Evaluation | 45 test cases, mỗi case 4 s/16 kHz mono |
| Requested SNR | 0, 5, 10 dB; 15 cases/mức |
| Nguồn thực dùng ở test | 43 clean source IDs, 9 filename groups; Car_1 và Typing_5 |
| Inference | Chỉ noisy; noise_reference=None |

**Lời nói:**

“Đây là custom pilot từ dữ liệu upstream training của MS-SNSD, không phải official MS-SNSD test. Final set gồm 45 mixtures, cân bằng theo ba mức requested SNR. Cả ba methods nhận đúng cùng input. Clean chỉ vào phép đo, còn noise component biết từ mixer không được dùng làm profile cho inference. Model và normalization được học từ train, checkpoint epoch 2 được chọn bằng validation và giữ nguyên khi đo test.”

“Group/hashes đã được audit, nhưng speaker và original-recording identity chưa được xác minh đầy đủ. Vì vậy nhóm không gọi 45 cases là 45 người độc lập hay tuyên bố đã chứng minh speaker-independent generalization.”

## Slide 3 — Đo cái gì và đo ở đâu? (60–75 giây)

**Trên slide:**

\[
\mathrm{SNR}(s,z)=10\log_{10}\frac{\sum s^2}{\sum(s-z)^2},\qquad
\Delta\mathrm{SNR}=\mathrm{SNR}_{out}-\mathrm{SNR}_{in}.
\]

```text
Đọc/validate/copy/load model
→ [ TIMER: denoiser.enhance(noisy) ]
→ validate output → metrics → plots/report
```

- Full-recording waveform SNR; không normalize/align/crop ngầm.
- CPU, thread request 1/Torch threads 1.
- 1 warm-up + 5 measured calls/case/method.
- Median times trong case → mean giữa cases; RTF = time/duration.

**Lời nói:**

“Residual clean trừ output chứa cả noise còn lại và speech bị làm méo. Nhóm không normalize riêng hoặc tự dịch thời gian để tăng score. Tính toán năng lượng dùng float64, và silence/perfect/error có statuses riêng thay vì ép thành điểm 0.”

“Timer chỉ bao quanh enhance nên gồm STFT, noise estimation hoặc model forward và iSTFT; không gồm đọc WAV, load model hay vẽ. Mỗi case có năm lượt đo sau warm-up. Nhóm lấy median trong case rồi trung bình giữa các cases. Như vậy 900 rows vẫn chỉ tương ứng 45 speech cases, không phải 900 recordings độc lập.”

## Slide 4 — Framework đã được kiểm tra thế nào? (40–55 giây)

**Trên slide:**

- Tính tay: noise energy = clean energy/4 → SNR 6.0206 dB.
- Identity: Improvement 0; mocks kiểm tra failure/mutation/output sai.
- Fake clock: kiểm tra timer không dựa vào sleep/speed threshold.
- Full production suite: **444 passed**, warnings thành errors.
- Final run: **900/900 OK**, common complete cases **45/45**.
- Audit: readback **180 WAVs**, đối chiếu đủ **900 rows**, max difference **3.91×10⁻¹⁴ dB**.

**Lời nói:**

“Nhóm kiểm tra framework trước khi dùng scores để kết luận: có ví dụ tính tay, Identity, các methods giả cố ý trả output sai hoặc raise lỗi, và fake clock. Sau khi tích hợp, full suite có 444 tests pass. Với final run, cả 900 lượt đều thành công. Một audit riêng đọc WAV output đã lưu, kiểm hash và tính lại SNR bằng dot products float64; sai khác tối đa khoảng 3.91 nhân 10 mũ trừ 14 dB. Audit không chạy inference thêm để giả định output giống lần đo.”

**Phân biệt:** Tests pass chứng minh các checks tương ứng, không tự chứng minh một denoiser nghe hay. Bảng test-set mới là bằng chứng cho metric được đo.

## Slide 5 — Kết quả tổng hợp: neural không mặc định thắng (60–75 giây)

**Trên slide:**

| Method | Output SNR dB | Improvement dB | Cases Improvement âm | Mean case-median time |
|---|---:|---:|---:|---:|
| Noisy | 5.000 | 0.000 | 0 | copy-only |
| Spectral Subtraction | 5.660 | +0.660 | 0/45 | 11.205 ms |
| Wiener | 6.054 | +1.054 | 0/45 | 11.096 ms |
| Neural | 5.265 | +0.265 | 13/45 | 13.113 ms |

![Per-case Improvement](assets/evaluation/test-6ex3hn1g/improvement_cases.png)

**Lời nói:**

“Input SNR trung bình là 5 dB. Trong pilot này, Wiener có mean waveform SNR Improvement cao nhất, khoảng 1.054 dB; Spectral Subtraction khoảng 0.660 dB và Neural khoảng 0.265 dB. Hai DSP methods cải thiện ở cả 45 cases, còn Neural có 13 cases giảm SNR. Scatter cho thấy độ phân tán và các điểm âm, tránh để mean che các trường hợp thất bại.”

“Thời gian xử lý hai DSP methods đều khoảng 11 ms cho recording 4 giây, Neural khoảng 13 ms trên máy này. Nhóm không coi chênh lệch khoảng 0.1 ms giữa hai DSP là bằng chứng khác biệt tốc độ có ý nghĩa thống kê. Đây là một máy và protocol cụ thể.”

**Không nói:** “Wiener luôn tốt nhất”, “neural thất bại nói chung”, hoặc “RTF thấp nên app đã real-time streaming”.

## Slide 6 — Vì sao cần breakdown và case study? (70–85 giây)

**Trên slide:**

| Nhóm | n | SS Improvement | Wiener | Neural |
|---|---:|---:|---:|---:|
| Input 0 dB | 15 | +0.669 | +1.079 | +0.924 |
| Input 5 dB | 15 | +0.550 | +0.888 | +0.732 |
| Input 10 dB | 15 | +0.760 | +1.195 | -0.862 |
| Car | 19 | +1.011 | +1.615 | -0.525 |
| Typing | 26 | +0.403 | +0.644 | +0.842 |

![Output SNR theo input SNR](assets/evaluation/test-6ex3hn1g/output_snr_by_input_ordered.png)

**Lời nói:**

“Mean tổng chưa cho thấy hết: Neural cải thiện ở nhóm 0 và 5 dB nhưng mean Improvement âm ở nhóm 10 dB; nhóm car và typing cũng khác nhau. Các ô noise×SNR có số cases không đều và không phải cùng một utterance ở mọi SNR. Vì vậy đây là mô tả subsets, chưa cô lập tác động nhân quả của noise type hay SNR.”

“Ví dụ worst case của Neural là test-000008 với car noise: input 10 dB, output khoảng 5.949 dB, Improvement -4.051 dB. Residual energy tăng khoảng 2.542 lần dù output RMS nhỏ hơn. Điều đó cho thấy làm audio nhỏ đi chưa chắc làm waveform gần clean hơn. Nhóm giữ case này để phân tích, không thay bằng demo đẹp.”

Nếu thiếu thời gian, chuyển hình worst-case waveforms sang appendix. Case được chọn **sau scores**, phải ghi nhãn hậu nghiệm.

## Slide 7 — Kết luận và giới hạn (50–65 giây)

**Trên slide:**

- Đã có benchmark chung + shared metrics/timing trong GUI.
- Wiener cao nhất theo mean waveform SNR Improvement trong pilot này.
- Neural có cả gains và degradations; không suy từ training loss sang test quality.
- Giới hạn: pilot nhỏ, hai noise sources, identities chưa đủ xác minh, một máy/fixed order.
- Chưa MOS/STOI/PESQ/listening study; chưa real-time streaming.

**Lời nói:**

“Kết luận của nhóm có phạm vi rõ: với 45 cases, configs và metric đã freeze, Wiener cho mean waveform SNR Improvement cao nhất. Neural model nhỏ đã tích hợp và chạy được nhưng chưa vượt DSP trong phép đo này; loss validation giảm không thay thế final waveform evaluation.”

“Điểm nhóm hoàn thiện là một workflow đánh giá truy vết được từ data/config đến raw rows và outputs, có tests và giữ kết quả âm. Để kết luận rộng hơn cần dữ liệu và source identities tốt hơn, thêm điều kiện noise, perceptual metrics và protocol người nghe; đó là phần chưa thực hiện.”

## Demo GUI tùy thời lượng — 30–45 giây

Mở một **validation** noisy WAV và clean đúng cặp, chạy một method rồi chỉ Input/Output SNR, Improvement và enhance-only time. Bỏ clean: app vẫn denoise, SNR tham chiếu không được tính. Đổi tham số: kết quả/metrics cũ mất hiệu lực.

Nếu không chạy live, có thể dùng [screenshot GUI validation](assets/evaluation/test-6ex3hn1g/gui-validation-neural.png); số trong đó thuộc validation-000000, không phải final test mean.

Nói rõ: “Đây là demo workflow trên một recording validation. Kết luận so sánh dùng final report 45 test cases, không dùng một clip demo để xếp hạng.” Không chạy lại 900 calls trực tiếp nếu thời gian trình bày ngắn.

## Appendix A — Các câu trả lời ngắn cần sẵn sàng

| Câu hỏi | Ý trả lời cốt lõi |
|---|---|
| Sao SNR tăng chưa đủ chứng minh nghe tốt? | Silent output có output SNR 0 dB; trên input SNR âm nó có thể Improvement dương nhưng xóa speech |
| Clean có đi vào model không? | Chỉ noisy/profile đi qua enhance; clean dùng sau inference cho metrics |
| Sao không dùng noise_path làm profile? | Đó là ground-truth component của mixer, không phải quan sát thực tế độc lập |
| Có leakage không? | Có split/group/hash audits, train-only stats và validation model selection; identities/near-duplicates chưa đủ bằng chứng để tuyên bố loại mọi leakage |
| Neural kém vì sao? | Quan sát là scores thấp hơn trong pilot; các giả thuyết training/domain/target/phase cần thêm thí nghiệm, không suy nguyên nhân duy nhất từ bảng |
| Chênh lệch có significant không? | Chưa có test thống kê/CI phù hợp phụ thuộc nguồn; SD chỉ mô tả |
| Có real-time không? | Hiện offline; RTF thấp không kiểm chứng streaming/buffering/deadline |
| Ai làm phần code? | Nêu đúng quá trình hỗ trợ coding assistant; người trình bày chịu trách nhiệm hiểu/kiểm chứng và giải thích kết quả, không nhận tự viết phần chưa làm |

## Appendix B — Worst case hậu nghiệm

![Worst case theo neural Improvement, giữ nguyên scaling](assets/evaluation/test-6ex3hn1g/neural_worst_posthoc_waveforms.png)

`test-000008`: output RMS Neural/clean ≈0.813; projection gain lên clean ≈0.703. Đây là diagnostics waveform, không gain-match và không tách được noise/distortion theo nghĩa vật lý. Không sửa scores sau khi nhìn hình.

## Trước khi trình bày

1. Tập nói một lần chỉ nhìn slides; lần hai để người khác/GPT hỏi phản biện.
2. Mở sẵn report, facts, audit và một case raw row để tra bằng chứng.
3. Thuộc units/n/split, phân biệt 45 cases với 900 calls và Noisy với denoisers.
4. Đánh dấu phần chưa hiểu để học lại, không thuộc một câu trả lời vượt bằng chứng.
