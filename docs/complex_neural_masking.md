# Complex Neural Spectral Masking

Complex Neural Spectral Masking là phương pháp tùy chọn có ID `neural_complex_masking`. Đây là một baseline lấy cảm hứng từ **complex ratio masking** và **signal approximation**, với kiến trúc, đặc trưng và quy trình huấn luyện riêng của project.

## Công thức và bản chất

Với mỗi ô thời gian–tần số, STFT tuyến tính cho ta `X = S + V`, với `X` là phổ phức của bản thu nhiễu, `S` là phổ tiếng nói sạch và `V` là phổ nhiễu đã chỉnh mức khi tạo cặp WAV. MLP dự đoán phần thực `a` và phần ảo `b` của mask `M = a + jb`. Nếu `X = c + jd`, ước lượng phổ sạch là

```text
S_hat = M * X = (a*c - b*d) + j*(a*d + b*c)
```

Độ lớn `|M|` quyết định lượng suy giảm hoặc khuếch đại. Góc của `M` quyết định lượng xoay pha. Ví dụ, `M = 1 + 0j` giữ nguyên hệ số phổ, `2 + 0j` nhân đôi độ lớn và `0 + 1j` xoay pha 90°. Lớp cuối tuyến tính cho phép giá trị âm, giá trị độ lớn trên 1 và góc pha khác 0.

DC (0 Hz) và Nyquist (8 kHz) là hai hệ số thực của STFT một phía cho waveform thực. Sau phép nhân, phần ảo của hai ô này được đặt bằng 0 trong training, validation và inference.

## Đặc trưng và kích thước tensor

Dùng STFT/iSTFT chung của Studio: 16 kHz, khung và FFT 512 mẫu, bước dịch 128 mẫu, periodic Hann, phổ một phía 257 ô, giữ quy ước magnitude scaling, pha và đệm biên.

| Bước | Kích thước |
| --- | --- |
| Ghép theo thứ tự `[log(max(abs(X), 1e-7)), real(X), imag(X)]` | 771 giá trị mỗi khung |
| Chuẩn hóa từng chiều bằng mean/std từ tập train, sàn std `1e-4` | 771 giá trị mỗi khung |
| Ghép 5 khung theo thời gian từ `t-2` đến `t+2` | `(B, 3855)` |
| MLP tuyến tính 3855 → 128 → 128 → 514, ReLU ở hai lớp ẩn | `(B, 514)`, 576.386 tham số |
| Tách mask thành nửa thực và nửa ảo | Hai tensor `(B, 257)` |

Ở đầu và cuối file, lặp lại khung biên trong chính file đó. Bước nhân mask sử dụng các hệ số STFT gốc ở dạng float32 thực/ảo trước chuẩn hóa. Inference xử lý theo batch và lấy context trên toàn bộ khung của file, kể cả ở ranh giới giữa hai batch.

## Complex Signal Approximation

Tối ưu sai số của **phổ sạch ước lượng**, tính trung bình theo các ô trong batch:

```text
L = mean(|S_hat - S|²)
  = mean((real(S_hat) - real(S))² + (imag(S_hat) - imag(S))²)
```

Công thức huấn luyện không cần chia `S/X`, nên tránh tạo mask mục tiêu rất lớn khi `X` gần 0. Khi `X = 0`, mọi mask hữu hạn đều cho `S_hat = 0`, nên mô hình không thể dựng lại phần tiếng nói đã mất ở ô đó. Loss áp dụng sau khi đưa DC và Nyquist về trục thực. Validation lấy MSE trung bình trong từng bản ghi rồi lấy trung bình các bản ghi. Giá trị CSA MSE đo sai số phổ phức, còn MSE của IRM đo sai số mask. Mỗi loss chỉ hữu ích trong quy trình huấn luyện tương ứng.

## Huấn luyện và checkpoint

Chạy từ root với môi trường CPU ML đã cài theo [M6](m6_neural_masking.md). Dùng dataset M5 đã xác minh hiện có. Mặc định dùng Adam, learning rate `1e-3`, batch 256, tối đa 10 epoch, patience 3, seed 0, 4 luồng CPU, ngân sách 900 giây sau khi chuẩn bị dữ liệu. Chỉ đọc WAV train/validation. Loader dùng chung kiểm tra manifest, hash, split, sample rate, độ dài và quan hệ `noisy = clean + scaled_noise`. Giữ checkpoint ở epoch hoàn chỉnh có validation CSA MSE thấp nhất. Dùng một thư mục output mới.

```bash
python -B examples/train_complex.py \
  --dataset-root data/m5/2026-12-11-pilot \
  --output-dir artifacts/complex-masking/pilot-01
```

CLI in `selected_checkpoint`; kết quả, hash và lịch sử cũng có trong `run.json` và `history.jsonl`. Checkpoint gồm `weights.pt` chứa `state_dict` và `metadata.json` có schema `complex-neural-spectral-mask-v1`, kiến trúc, cấu hình STFT, thứ tự đặc trưng/context/mask, thống kê chuẩn hóa, công thức loss, provenance và SHA-256 của weights. Loader kiểm tra schema, cấu hình và hash trước khi nạp tensor. Checkpoint IRM dùng schema riêng.

## Lọc một WAV và dùng trong GUI

```bash
COMPLEX_CHECKPOINT=$(python -c 'import json; from pathlib import Path; p = Path("artifacts/complex-masking/pilot-01"); print(p / json.loads((p / "run.json").read_text())["selected_checkpoint"])')

python -B examples/denoise_complex.py \
  --checkpoint "$COMPLEX_CHECKPOINT" \
  --input data/m5/2026-12-11-pilot/pairs/validation/validation-000000_noisy.wav \
  --output artifacts/complex-masking/pilot-01/preview.wav
```

CLI chuẩn bị WAV mono 16 kHz rồi chạy denoiser. Denoiser nhận waveform đã chuẩn bị và trả đúng sample rate và số mẫu của waveform đó. CLI cũng ghi JSON với hash và diagnostics.

Trong GUI, mở WAV, chọn **Complex Neural Spectral Masking**, chọn thư mục checkpoint chứa cả hai file rồi chạy. Có thể nghe và xuất WAV theo quy trình sẵn có. Clean reference chỉ cần khi đo metric, còn manual noise reference không áp dụng cho phương pháp này. Thiếu PyTorch hoặc checkpoint complex vẫn dùng được DSP.

## Benchmark

Dùng cùng WAV nhiễu cho mọi phương pháp. Runner đo SNR waveform và thời gian của `enhance`; clean reference chỉ đi vào phép tính metric. Lệnh sau chạy tất cả case validation, kèm noisy baseline, hai DSP, IRM và complex. Bỏ `--checkpoint` nếu chỉ có checkpoint complex và muốn đối chiếu với hai DSP.

```bash
python -B examples/evaluate_m5.py \
  --dataset-root data/m5/2026-12-11-pilot \
  --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002 \
  --complex-checkpoint "$COMPLEX_CHECKPOINT" \
  --split validation --limit 0 --warmup-runs 1 --measured-runs 5
```

Với final pilot test, freeze một config mới trước khi xem điểm test. Lệnh dưới đây kế thừa protocol và hash đã freeze của dataset/IRM trong config gốc, sau đó thêm đường dẫn, hash và thứ tự phương pháp mới. File đích phải chưa tồn tại.

```bash
python - "$COMPLEX_CHECKPOINT" <<'PYCODE'
import hashlib
import json
from pathlib import Path
import sys

checkpoint = Path(sys.argv[1])
config = json.loads(Path("configs/evaluation_pilot.json").read_text(encoding="utf-8"))
config["complex_checkpoint"] = str(checkpoint)
config["expected_complex_checkpoint_hashes"] = {
    name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
    for name in ("weights.pt", "metadata.json")
}
config["method_order"].append("neural_complex_masking")
with Path("configs/evaluation_complex_pilot_local.json").open("x", encoding="utf-8") as stream:
    json.dump(config, stream, indent=2)
    stream.write("\n")
PYCODE

python -B examples/evaluate_m5.py --config configs/evaluation_complex_pilot_local.json --final-test
```

Runner kiểm tra config, hash và đủ 45 case pilot trước khi chạy final test. Kiểm tra số dòng thành công và số case có đầy đủ kết quả trước khi so sánh. Các bảng kết quả cũ thuộc benchmark đã freeze của ba phương pháp trước đây.

## Giới hạn

Mask không bị chặn độ lớn, nên có thể khuếch đại cả phần nhiễu. Lỗi số học như giá trị vô hạn hoặc NaN làm quá trình dừng với lỗi. CSA MSE là mục tiêu training trong miền phổ, nên cải thiện loss không đủ để kết luận lời rõ hơn hoặc chất lượng nghe tốt hơn. Test tổng hợp kiểm tra chức năng và luồng dữ liệu. Muốn so sánh chất lượng, cần huấn luyện trên M5 pilot thật và chạy benchmark đã freeze trên các phương pháp cùng điều kiện.
