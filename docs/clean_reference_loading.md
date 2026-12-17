# Nạp clean reference từ dataset khác

## Lỗi đã sửa

GUI trước đây chuyển noisy WAV về mono/16 kHz nhưng yêu cầu clean WAV gốc đã có đúng format/length đó. Một cặp cùng 44,1 kHz, mono, 882.000 samples/20 giây vì vậy bị từ chối: noisy đã thành 16 kHz/320.000 samples, còn clean vẫn được kiểm tra ở format gốc.

`load_reference_for_studio` hiện dùng cùng `audio.load_wav` để chuyển clean về mono và sample rate của input đang mở, **sau đó** mới kiểm tra số samples. Trong GUI hiện tại, target là 16 kHz. Nguồn gốc và format sau chuẩn bị được hiển thị ngay dưới nút chọn clean; đường dẫn đầy đủ ở tooltip.

## Cách dùng

1. Đóng/mở lại app để nạp source mới.
2. Mở noisy WAV như bình thường.
3. Chọn clean WAV đúng recording và cùng đoạn thời gian; có thể chọn trước hoặc sau khi khử nhiễu.
4. Kiểm tra dòng “Nguồn” và “Sau chuẩn bị”; các SNR được đo trên waveform **sau preprocessing**, không phải tự động trên sample rate gốc.

Ví dụ cặp 44,1 kHz/20 giây: cả noisy và clean được chuyển thành mono/16 kHz, 320.000 samples, vẫn dài 20 giây. File WAV trên đĩa không bị ghi lại.

Chuyển mono dùng mean channels, resampling dùng utility polyphase FIR hiện có; không thêm peak normalization, không chỉ đổi nhãn sample rate và không lấy cách mỗi k mẫu để thay lọc chống aliasing.

## Điều kiện vẫn giữ nguyên

- Không tự cắt, thêm mẫu hoặc dịch waveform để làm hai tín hiệu khớp nhau. Kể cả chỉ lệch một sample sau chuyển đổi, loader vẫn báo lỗi rõ ràng.
- Lỗi length ghi thông số input đã load, clean gốc, clean sau chuẩn bị, chênh số samples và mili giây. Hai file thực sự khác duration/crop cần được kiểm tra lại nguồn/cặp tương ứng.
- Cùng rate/length chưa chứng minh đúng recording hoặc semantic alignment. App không tự chọn clean thay người dùng.
- Không đổi gain/normalize riêng trước SNR. Clean vẫn chỉ phục vụ metrics, không đi vào denoiser.
- Nạp/bỏ clean không chạy lại denoising hoặc thay enhanced waveform; reference bị từ chối sẽ xóa metrics tham chiếu cũ.

## GUI khác benchmark ở đâu?

GUI nhận WAV người dùng nên có bước preprocessing được công bố. Benchmark M5 nhận **dataset đã chuẩn bị/freeze**: loader trong `examples/evaluate_m5.py` vẫn đòi native mono/16 kHz, đúng length và hashes trong manifest. Metrics cũng vẫn từ chối rate/length mismatch. Fix này không đổi công thức SNR, model/DSP hoặc dữ liệu/kết quả benchmark đã lưu.

## Kiểm tra

Tests: [reference loader](../tests/test_reference_loading.py), [Evaluation GUI](../tests/test_evaluation_gui.py), cùng audio/service/GUI regressions liên quan. Bao gồm 44,1/48/22,05/8/16 kHz, stereo, giữ biên độ >1 với WAV FLOAT, không sửa nguồn, không tự align và từ chối length mismatch sau resampling.

Cặp `5.wav` người dùng cung cấp đã được kiểm tra trực tiếp bằng GUI offscreen với Wiener: cả hai về 16 kHz/320.000 samples/20 giây, SNR hiển thị thành công, nạp clean không rerun inference và hashes hai WAV gốc giữ nguyên. Đây là regression smoke cho cặp người dùng, không phải một benchmark dataset hoặc listening study mới.
