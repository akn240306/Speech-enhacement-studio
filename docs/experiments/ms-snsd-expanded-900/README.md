# Benchmark Speech Enhancement Studio trên MS-SNSD

Đây là thí nghiệm mở rộng trên WAV tiếng nói và nhiễu từ MS-SNSD. Mỗi cặp dùng cùng đoạn clean và một đoạn nhiễu đã chỉnh mức. Các bảng dưới đây mô tả độ trung thực waveform và chi phí xử lý trên CPU trong thí nghiệm.

## Dữ liệu

- **600 train, 150 validation, 150 test**. Mỗi mẫu dài 4 giây, mono 16 kHz. Mỗi tập có bốn loại nhiễu, với mức SNR đầu vào 0, 5 và 10 dB.
- Chia nhóm trước khi cắt mẫu, dùng tiền tố tên file cho clean speech và nhãn loại nhiễu cho noise. Kiểm tra nhóm, đường dẫn, hash WAV và hash mẫu giải mã giữa các tập. Danh tính người nói và đối chiếu từng recording gốc chưa được xác minh.
- Nguồn lấy từ hai thư mục training của archive. Tập test 150 mẫu là split tự tạo của dự án. Các thư mục test chính thức của MS-SNSD được giữ ngoài thí nghiệm.
- Test có 140 file clean, 9 nhóm tên file và 4 file nhiễu. Các mẫu cùng nguồn có thể phụ thuộc nhau.

Revision MS-SNSD `fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742`. SHA-256 của ZIP dùng trong lần chạy `609cc0ddc0bb87e6b7fa44e289612978b168ea8d2f1e7a94487ac2b42c93ce25`. [Nguồn Microsoft](https://github.com/microsoft/MS-SNSD/tree/fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742)

## Chọn checkpoint

| Model | Tham số | Epoch đã train | Epoch chọn | Validation MSE ban đầu | Validation MSE tốt nhất | Lý do dừng |
|---|---:|---:|---:|---:|---:|---|
| IRM | 214,273 | 5 | 2 | 0.15284 | 0.117938 | early_stopping |
| Complex | 576,386 | 3 | 2 | 1.2605e-05 | 1.55009e-06 | time_budget |

Mỗi model chọn epoch theo validation loss của chính nó. IRM đo sai số mask, còn Complex đo sai số phổ phức sau khi áp mask. Hai cột loss có ý nghĩa khác nhau.

![Train và validation loss theo epoch](figures/training_validation_loss.png)

## Kết quả trên 150 mẫu test

CPU đo: AMD EPYC 9V74 80-Core Processor. Mỗi phương pháp dùng cùng WAV nhiễu, 1 lượt làm nóng và 5 lượt đo mỗi ca. Thời gian chỉ tính bước xử lý, gồm STFT và iSTFT của phương pháp. Đọc WAV, nạp model và tính metric nằm ngoài thời gian đo.

| Phương pháp | SNR đầu ra (dB) | Cải thiện SNR (dB) | Thời gian trung bình theo ca (ms) | Ca có SNR giảm |
|---|---:|---:|---:|---:|
| Noisy | 5.000 | +0.000 | — | 0 |
| Spectral Subtraction | 5.998 | +0.998 | 32.54 | 0 |
| Wiener | 6.502 | +1.502 | 31.88 | 0 |
| IRM | 9.539 | +4.539 | 35.21 | 0 |
| Complex | 9.726 | +4.726 | 65.28 | 1 |

Benchmark hoàn thành **3.750 lượt đo và 150/150 ca đầy đủ**. Audit độc lập đọc lại **750 WAV** và tính SNR cho toàn bộ lượt đo. Sai khác lớn nhất so với bảng gốc là **4e-14 dB**.

Mức cải thiện là SNR đầu ra trừ SNR đầu vào. Giá trị âm cho thấy đầu ra xa bản sạch hơn theo metric waveform. Các kết quả này chưa đo độ dễ hiểu của lời nói hoặc cảm nhận người nghe.

### Theo mức SNR đầu vào

| SNR đầu vào (dB) | Spectral Subtraction | Wiener | IRM | Complex |
|---|---:|---:|---:|---:|
| 0 | +1.109 | +1.689 | +5.758 | +6.459 |
| 5 | +0.861 | +1.303 | +4.224 | +4.571 |
| 10 | +1.023 | +1.513 | +3.635 | +3.148 |

Các ô theo mức SNR là cải thiện SNR trung bình (dB).

Trên 150 ca này, Complex cải thiện SNR trung bình hơn IRM khoảng **0,19 dB**,
với thời gian xử lý khoảng **1,85 lần**. IRM đạt kết quả SNR trung bình cao hơn
trong nhóm đầu vào 10 dB. Đây là chênh lệch mô tả trên tập test và máy Cloud
đã dùng, chưa có kiểm định ý nghĩa thống kê.

![SNR đầu ra theo SNR đầu vào](figures/output_snr_by_input.png)

![SNR theo loại nhiễu](figures/output_snr_by_noise.png)

![Mức cải thiện SNR từng ca](figures/improvement_cases.png)

![Thời gian xử lý](figures/latency_cases.png)

## File dùng cho báo cáo

- [Số đo từng lượt](rows.csv), [thống kê](summary.json) và [audit WAV](audit.json). CSV giữ
  chỉ số, thời gian, khóa từng lượt và hash waveform. Cấu hình phương pháp và metadata
  chi tiết của từng ca nằm trong `run.json`.
- [Training IRM](training_irm.json), [training Complex](training_complex.json) và [metadata benchmark](run.json).
- [Cấu hình tạo dữ liệu](../../../configs/m5_expanded.json) và [cấu hình test đã freeze](../../../configs/evaluation_expanded_900.json).
- Bộ demo chọn từ validation theo loại nhiễu và SNR trước khi có scores. ZIP nguồn, các WAV và checkpoint được lưu riêng khỏi bằng chứng trên GitHub.

## Tái lập thí nghiệm

Từ root repo, với môi trường PyTorch CPU và ZIP Microsoft ở đúng revision ở trên:

```bash
python -B examples/m5_prepare_dataset.py --archive MS-SNSD-fe61c4b.zip --config configs/m5_expanded.json --output-dir data/m5/expanded-900
python -B examples/m6_train.py --dataset-root data/m5/expanded-900 --config configs/m6_pilot.json --output-dir artifacts/m6/expanded-900
python -B examples/train_complex.py --dataset-root data/m5/expanded-900 --output-dir artifacts/complex-masking/expanded-900
python -B examples/evaluate_m5.py --config configs/evaluation_expanded_900.json --final-test
```

Config test trên khóa chính xác manifests và checkpoint của lần chạy công bố. Nếu train lại và hash thay đổi, lưu config mới với checkpoint đã chọn trước khi chạy test. Giữ config công bố để đối chiếu số liệu.
