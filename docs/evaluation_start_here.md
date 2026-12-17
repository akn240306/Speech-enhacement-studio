# Bắt đầu ở đây — phần Evaluation để thuyết trình

Ngày chuẩn bị: 2026-12-13. Bạn có thể đọc/tập nói trước, chưa cần cài Python hoặc chạy lại thí nghiệm.

## 1. Bốn tài liệu chính

1. [Presenter guide](evaluation_presenter_guide.md): hiểu thuật ngữ/công thức/protocol/code, 28 câu hỏi phản biện và bài tự kiểm tra.
2. [Results](evaluation_results.md): số liệu thật, hình, case tốt/tệ, audit và giới hạn.
3. [Presentation](evaluation_presentation.md): nội dung slides/speaker notes cho 7–10 phút, có appendix để trả lời sâu.
4. [GPT tutor prompt](evaluation_gpt_tutor_prompt.md): gửi cùng ba files trên cho GPT, học từng chặng và yêu cầu nó chờ bạn trả lời trước khi chấm.

Không học thuộc lời nói trước khi hiểu: hãy tự tính ví dụ SNR nhỏ, đọc một case thật trong raw rows và giải thích vì sao một số kết luận chưa được bằng chứng hỗ trợ.

## 2. Những con số phải phân biệt

Final **test** run `test-6ex3hn1g`: 45 cases ×4 entries ×5 measured calls =900 rows, không phải 900 recordings độc lập. Cả 900 calls OK; 45 common complete cases. Noisy input SNR trung bình 5 dB.

| Method | Mean SNR Improvement | Cases Improvement âm |
|---|---:|---:|
| Spectral Subtraction | +0.660 dB | 0/45 |
| Wiener | +1.054 dB | 0/45 |
| Neural | +0.265 dB | 13/45 |

Không đổi thành “Wiener luôn hay hơn” hoặc “neural thất bại nói chung”. Đây là waveform fidelity trên pilot/config cụ thể, chưa có listening study/MOS/STOI/PESQ. Một clip GUI validation có thể rất tốt nhưng không thay mean test 45 cases.

Full production suite: 444 tests pass. Independent audit: đọc lại 180 WAV outputs, đối chiếu đủ 900 rows, sai khác tối đa 3.91e-14 dB. Tests kiểm correctness; test-set scores đánh giá metric trên dữ liệu; hai loại bằng chứng khác nhau.

## 3. Bằng chứng để tra khi được hỏi

- [Evidence bundle](../manifests/evaluation_pilot/test-6ex3hn1g/): `facts.json`, `summary.json`, `audit.json`, `run.json`, `rows.csv`, `rows.jsonl`, frozen config và supplementary diagnostics.
- [Frozen config](../configs/evaluation_pilot.json): data/checkpoint hashes, methods, CPU và repeat protocol.
- [Code walkthrough](evaluation_tutorial.md): snapshot source hiện có, từ metrics tới runner/reporting/integration tests.
- [Team specification](team_handoff.md): waveform interfaces và ranh giới ground truth.
- [M8 handoff cập nhật](m8_handoff.md#9-cập-nhật-evaluation-sau-m8--2026-12-13): commands thực chạy, failures/fixes và phạm vi verification.

Nói đúng vai trò: Evaluation implementation được hoàn thiện với coding assistant theo specification/approval nhóm; người trình bày cần hiểu và kiểm chứng, không nhận tự viết từ đầu phần chưa làm.

## 4. Nếu nhận bản ZIP đọc/thuyết trình

Giải nén, mở file này và các tài liệu liên kết. Bundle có code/tests/configs/docs/figures và metadata; **không có raw audio, trained weights, Conda environment, secrets hoặc Git history**. Để đọc/GPT giảng không cần những phần đó. Nếu muốn chạy lại inference/audit audio, nhận dataset/checkpoint/run WAVs riêng theo [handoff](m8_handoff.md).

Khi gửi GPT, ưu tiên ba tài liệu chính + prompt; chỉ gửi thêm source/raw rows theo câu hỏi cần đào sâu. Không mặc định model có thể mở ZIP, nghe audio chưa đính kèm hoặc tự biết files chỉ được nhắc tên.
