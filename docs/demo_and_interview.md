# Demo và trình bày dự án — nói đúng việc đã làm

Tài liệu M8 gốc 2026-12-11; cập nhật theo Evaluation thực đo ngày 2026-12-13. Xem [speaker notes Evaluation](evaluation_presentation.md) và [báo cáo test](evaluation_results.md). Dùng cùng [README](../README.md), [M8 handoff](m8_handoff.md) và [tutorial Evaluation](evaluation_tutorial.md).

## 1. Demo 3–5 phút

Chuẩn bị trước environment đã verified, một noisy WAV validation (không dùng test để chọn cấu hình), và checkpoint folder có `weights.pt` + `metadata.json`. Demo bằng cùng WAV cho ba methods; không chọn một file khác thuận lợi cho mỗi method.

| Thời gian gợi ý | Thao tác/nội dung | Điều có thể kết luận |
| --- | --- | --- |
| 0:00–0:30 | Nêu bài toán: xử lý speech offline, DSP vs lightweight ML | Phạm vi ứng dụng, chưa real-time streaming |
| 0:30–1:15 | Mở app, load noisy WAV, nhìn rate/waveform/spectrogram | I/O/preprocessing/GUI hoạt động |
| 1:15–2:15 | Chạy Spectral Subtraction rồi Wiener, cùng config/noise mode | Hai DSP methods qua cùng interface/workflow |
| 2:15–3:15 | Chọn Neural, chọn checkpoint folder, chạy/export | Model trained có thể reload và tích hợp vào GUI |
| 3:15–4:00 | Nghe đoạn chọn trước nếu có audio; nói rõ trade-offs nghe được | Nhận xét informal của người nghe, chưa study chuẩn |
| 4:00–5:00 | Mở kiến trúc và final Evaluation report | Contracts, 45 test cases, scores/limits thực đo |

Chạy app trong env đã activate:

```bash
speech-enhancement-studio
```

GUI factory/checkpoint load ở worker; preview/export dùng output waveform. Đổi method/checkpoint/config khiến output cũ mất hiệu lực; cần chạy lại trước export. Output path phải mới, không ghi đè WAV nguồn.

Automatic estimator chọn các frames năng lượng thấp, giả định có khoảng nghỉ noise-dominant và noise gần ổn định. Nếu input không phù hợp, có thể cắt mất speech. Manual mode cần noise-only observation riêng cùng môi trường/scaling; không lấy ground-truth component từ M5. Neural không nhận manual profile.

Nếu máy demo thiếu Torch/checkpoint, trình bày DSP workflow và giải thích neural optional; không giả output neural đã chạy. Nếu backend không phát tiếng, vẫn có thể kiểm tra WAV export/plots nhưng ghi playback chưa kiểm chứng trên máy đó. Không sửa Python hệ thống tại chỗ để cứu demo.

## 2. Giải thích kiến trúc bằng ngôn ngữ đơn giản

**Strategy Pattern** ở đây: mỗi denoiser là một cách xử lý khác nhau nhưng đều có cùng hàm `enhance`. GUI/runner chỉ gọi hàm chung đó. **Registry** là bảng tra tên method sang factory/tham số; **factory** tạo instance khi cần.

```text
noisy AudioBuffer
  → denoiser.enhance(noisy, noise_reference=None)
  → EnhancementResult(audio, method_id, diagnostics)
```

Clean chỉ đi vào Evaluation metrics hoặc supervised training; không phải điều kiện để chạy denoising thực tế. STFT là representation nội bộ dùng chung cho ba methods hiện tại. Wavelet tương lai có thể xử lý coefficients bên trong rồi trả waveform, không cần đổi runner hoặc GUI theo loại transform.

**STFT** chia waveform thành các cửa sổ thời gian và xem thành phần tần số trong mỗi cửa sổ; **iSTFT** dựng lại waveform. Starting config 16 kHz, FFT/window 512 samples (32 ms), hop 128 samples (8 ms), không có nghĩa ứng dụng đã đáp ứng real-time deadline.

## 3. Các câu hỏi phỏng vấn thường gặp

| Câu hỏi | Cách trả lời dựa trên code hiện tại |
| --- | --- |
| Spectral Subtraction và Wiener khác nhau gì? | Subtraction trừ estimated noise power rồi áp floor; Wiener dùng estimated signal/noise powers để tạo gain. Cả hai dùng noisy phase/shared STFT; estimator có assumptions, không bảo đảm mọi case tốt hơn |
| Neural model làm gì? | Tiny MLP dùng 5-frame log-magnitude context, predict 257-bin amplitude mask; nhân mask vào noisy complex STFT rồi iSTFT. Hai hidden layers 128, tổng 214.273 parameters |
| Training target/normalization? | IRM từ paired components trong train, mask MSE; normalization fit train-only, lưu vào checkpoint; validation chọn epoch 2. Đây là adaptation STFT, không tuyên bố tái hiện toàn bộ paper IRM |
| Vì sao cần checkpoint metadata? | Weights chỉ có tham số học được; metadata còn quy định STFT/features/stats/model. Sai preprocessing có thể chạy được nhưng cho kết quả không đúng model đã train |
| Làm sao tránh leakage? | Split/group trước crops/features; train-only stats; validation cho model selection; test dành cho final comparison. Pilot filename groups chưa xác minh speaker/original-recording identity, không khẳng định đã loại mọi leakage |
| Neural có thắng DSP không? | Trong pilot test hiện tại: Wiener +1.054 dB, SS +0.660 dB, Neural +0.265 dB mean Improvement; Neural có 13 cases âm. Chưa perceptual/listening comparison; không suy từ loss |
| Làm sao Evaluation độc lập với engine? | Synthetic data/Identity/mocks kiểm metric, timer, runner; composition truyền actual denoisers vào cùng interface sau |
| Một SNR tốt chứng minh nghe tốt? | Không. Silent output có thể Improvement dương khi input SNR âm. Cần distortion analysis và listening cùng protocol |
| App có real-time không? | Chưa: đang offline whole-buffer processing. RTF thấp nếu đo được chỉ là một chỉ dấu chi phí, chưa chứng minh streaming |
| Làm gì để tái lập? | Environment manifests/locks, config/seed/splits/hashes/checkpoint/raw results; xác nhận runtime trên máy mới. Seed không bảo đảm mọi platform bitwise giống nhau |

## 4. Mô tả kết quả và vai trò nhóm

Có thể viết ở trạng thái hiện tại:

> Xây dựng ứng dụng Python/PySide6 xử lý speech offline với Spectral Subtraction, Wiener Filtering và tiny MLP spectral masking. Thiết kế waveform contracts/registry, data pipeline có manifests/split audit và tích hợp trained checkpoint vào GUI. Triển khai shared waveform Evaluation, benchmark trên 45 pilot test cases, independent WAV audit và optional GUI reference metrics/timing; chuẩn bị tài liệu để thành viên thứ hai kiểm chứng/phân tích/thuyết trình.

Nếu nêu tests: latest production suite **444 passed in 98.19s**. **M7 383 passed** và M8 reference checks là các ledgers lịch sử riêng, không thay actual final test scores. Nếu nêu training, ghi validation **mask MSE** 0.156888 → 0.123924 trên pilot, không đổi tên thành “accuracy”, SNR gain hoặc speech-quality score.

Thành viên 1 phụ trách DSP/ML/GUI/tích hợp; Evaluation implementation được hoàn thiện với coding assistant theo approval nhóm. Thành viên 2 hiện học/kiểm chứng/phân tích và trình bày kết quả. Mô tả đúng quá trình thực tế và mức đóng góp, không nhận tự viết từ đầu phần chưa làm.

Giới hạn cần nói khi được hỏi: pilot nhỏ/custom split, noise coverage hẹp, speaker identity/source mapping chưa xác minh đầy đủ, CPU model nhỏ, waveform Evaluation chỉ trên pilot; chưa listening study/real-time/đa nền tảng. Chọn giới hạn liên quan câu hỏi, không đọc một danh sách cảnh báo trong luồng demo.

## 5. Trình bày Evaluation đã thực hiện

Dùng [report](evaluation_results.md) và [speaker notes](evaluation_presentation.md), dựa trên raw rows: cùng cases, input/output SNR + Improvement, finite/failure counts, mean của per-case median times/RTF, breakdown và cases minh họa. Giữ kết quả âm và thất bại. Chỉ nói method A tốt hơn B trong điều kiện/split/metrics thực đo, kèm quy mô và giới hạn.
