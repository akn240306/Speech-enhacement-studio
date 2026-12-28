# Làm mượt gain theo thời gian bằng EMA

Spectral Subtraction và Wiener Filtering có thể làm mượt **amplitude gain** theo thời gian trước khi nhân với phổ phức của tín hiệu nhiễu. Cả hai mặc định dùng `temporal_smoothing = 0.0` và tái lập đầu ra waveform trước khi có EMA.

## Công thức

Với ô tần số `k` và khung STFT `t`, gọi `G[k,t]` là gain thực đã qua sàn của phương pháp. Đặt `λ = temporal_smoothing`.

```text
G_smooth[k,0] = G[k,0]
G_smooth[k,t] = λ * G_smooth[k,t-1] + (1 - λ) * G[k,t]   (t >= 1)
S_hat[k,t] = G_smooth[k,t] * X[k,t]
```

Mỗi hàng tần số có một chuỗi EMA riêng, theo thứ tự khung thời gian. Khung đầu dùng gain gốc nên mỗi bản ghi có điểm khởi đầu riêng. Dự án giữ toàn bộ khung STFT, kể cả khung biên, rồi dùng iSTFT chung. Hai công thức gain và sàn giữ nguyên. Ở một ô có `X = 0`, gain làm mượt có thể còn khác 0 do khung trước, nhưng tích với `X` vẫn bằng 0.

Ví dụ, với `λ = 0.7`, gain `[0, 0, 0.8, 0, 0.6, 0]` thành `[0, 0, 0.24, 0.168, 0.2976, 0.20832]`. Giá trị tại khung kế tiếp lấy **gain đã làm mượt** của khung trước.

Trong khoảng `[0, 1)`, λ lớn hơn khiến gain phản ứng chậm hơn. Cách này có thể giảm các tone nhiễu rời rạc nghe bật tắt (*musical noise*), nhưng cũng có thể làm yếu đầu âm tiết hoặc kéo dài nhiễu tồn dư. Đánh giá sự đánh đổi trên validation bằng SNR và nghe thử. EMA không bảo đảm cải thiện SNR hoặc chất lượng cảm nhận.

## GUI và Python

Chọn **Spectral Subtraction** hoặc **Wiener**, đặt **Temporal smoothing (EMA)** từ **0 đến 0,99**, rồi chạy lại. GUI giữ giá trị riêng theo phương pháp trong phiên hiện tại. Khi sửa tham số, ứng dụng vô hiệu kết quả cũ như với các tham số DSP khác. Có thể dùng EMA với cả ước lượng nhiễu tự động và profile thủ công. Neural IRM và Neural Complex dùng tham số checkpoint riêng.

```python
from speech_enhancement.methods.spectral_subtraction import (
    SpectralSubtractionConfig,
    SpectralSubtractionDenoiser,
)
from speech_enhancement.methods.wiener import WienerConfig, WienerDenoiser

subtraction = SpectralSubtractionDenoiser(
    SpectralSubtractionConfig(alpha=3.0, beta=0.01, temporal_smoothing=0.7)
)
wiener = WienerDenoiser(WienerConfig(gain_floor=0.1, temporal_smoothing=0.5))
```

Config Python, CLI và cấu hình benchmark nhận `0 <= temporal_smoothing < 1`. Mặc định là 0 khi bỏ trường. Snapshot mới của cả hai phương pháp ghi hệ số dưới dạng số. Snapshot Wiener lịch sử có thể ghi `"temporal_smoothing": "none"` để mô tả chế độ tắt.

## Các lệnh CLI và cấu hình đánh giá

Các ví dụ dưới đây dùng một thư mục output mới:

```bash
python -B examples/m2_spectral_subtraction.py --temporal-smoothing 0.7 --output-dir artifacts/m2-ema
python -B examples/m3_compare_dsp.py --subtraction-temporal-smoothing 0.7 --wiener-temporal-smoothing 0.5 --output-dir artifacts/m3-ema
```

Trong config mới cho `examples/evaluate_m5.py`, đặt hệ số trong `method_parameters`. Các phương pháp giữ cấu hình độc lập:

```json
{
  "schema": "waveform-evaluation-v1",
  "dataset_root": "data/m5/2026-12-11-pilot",
  "split": "validation",
  "method_parameters": {
    "spectral_subtraction": {"alpha": 3.0, "beta": 0.01, "temporal_smoothing": 0.7},
    "wiener": {"gain_floor": 0.1, "temporal_smoothing": 0.5}
  }
}
```

Lưu thành một file config mới rồi chạy `python -B examples/evaluate_m5.py --config PATH_TO_CONFIG`. Runner ghi hệ số trong cấu hình phương pháp và metadata run. Để tái lập cấu hình cũ, dùng file frozen hiện có. Các file không có trường EMA sẽ dùng 0.

## Tích hợp với tuner mở rộng trên máy local

```bash
python -B examples/expanded_dsp_tune.py --val-manifest data/ms_snsd_expanded_v1/manifests/validation_manifest.jsonl --output-dir artifacts/dsp_tuning_ema --temporal-smoothing 0 0.3 0.5 0.7 0.9
```

Bỏ cờ để giữ grid cũ gồm **60** cấu hình Spectral Subtraction và **15** cấu hình Wiener, đều tắt EMA. Lệnh ví dụ đánh giá **300** và **75** cấu hình. Cả hai grid dùng cùng tập hệ số ứng viên, rồi mỗi phương pháp chọn hệ số riêng. Grid chỉ nhận manifest thuộc validation.

Tuner dùng lại STFT, noise estimate và gain gốc trước khi thử từng λ. Nếu máy local có đường tối ưu riêng, import `temporal_gain_smoothing` từ `speech_enhancement.methods.gain_smoothing`. Gọi hàm với mảng `(frequency, frame)` sau công thức gain và sàn của phương pháp. Áp dụng EMA cho cả bản ghi trước khi nhân phổ và iSTFT. Với hệ số 0, giữ nguyên mảng gain gốc trong đường xử lý. Kiểm tra với denoiser chính trên cùng input và STFT config. Tuner kiểm tra waveform ở sai số tuyệt đối **1e-6** và input/output/improvement SNR ở **1e-6 dB**.

Khi dùng kết quả tuning, lấy `temporal_smoothing` cùng các tham số đã chọn trong `best_spectral_subtraction.json` và `best_wiener.json`. Biểu đồ tuner giữ EMA ở giá trị tốt nhất của mỗi phương pháp khi vẽ đường theo các tham số khác. Hàm xuất frozen benchmark của pipeline mở rộng lưu hệ số trong `methods.<id>.temporal_smoothing`. Nếu dùng runner M5, chuyển hệ số vào `method_parameters` như ví dụ trên, rồi lưu một config mới nếu cần chạy protocol test.
