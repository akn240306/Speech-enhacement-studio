# M5 — Dataset pipeline từ MS-SNSD ZIP local

Ngày triển khai: **2026-12-11**, sau approval M5 và chỉ dẫn dùng ZIP đã có. Đây là pipeline dữ liệu cho supervised learning, chưa training model và chưa triển khai Evaluation Framework.

## 1. Goal — đầu ra của M5

Từ `MS-SNSD-master.zip`, tạo một subset có nguồn rõ, chia train/validation/test trước khi cắt đoạn, trộn clean speech với noise ở SNR xác định và xuất paired WAV. “Paired” nghĩa là clean/noisy tương ứng chính xác cùng đoạn thời gian và cùng scaling.

Không download dữ liệu, không giải nén toàn bộ ZIP, không chạy Python scripts trong archive. ZIP gốc chỉ được mở để đọc. Subset raw giữ nguyên bytes, outputs dùng thư mục mới và từ chối overwrite.

## 2. Intuition/Theory — tạo bài học có đáp án cho model

Khi training, ta biết speech sạch `s` và noise `v` vì chính ta trộn chúng. Mixture là `x = s + a*v`. Model M6 sẽ nhận `x`; clean/scaled-noise dùng xây targets trong training. Khi inference với recording thật, chỉ có noisy audio, không có những đáp án này.

**Công suất** ở đây là trung bình bình phương mẫu:

\[
P_s=\operatorname{mean}(s^2),\quad P_v=\operatorname{mean}(v^2),\quad
\mathrm{SNR}_{dB}=10\log_{10}\frac{P_s}{a^2P_v}.
\]

Muốn đạt SNR `r`, chọn:

\[
a=\sqrt{P_s/P_v}\;10^{-r/20}.
\]

SNR 0 dB: clean/noise có công suất bằng nhau. 10 dB: công suất clean gấp 10 lần noise. Đo trên **toàn bộ crop**, kể cả khoảng nghỉ; không dùng speech activity detector (VAD), không trừ mean và không thêm epsilon vào nguồn im lặng. Đây không phải active-speech SNR.

Để có headroom — khoảng trống biên độ trước mức 1 — đặt `g=min(1, 0.95/max_peak)` với `max_peak` lấy trên cả clean, scaled noise và mixture. Xuất `g*s`, `g*a*v`, và tổng của hai buffers float32 đó. Cùng `g` giữ SNR và quan hệ additive; không clip hoặc normalize từng thành phần riêng.

## 3. Design decisions — protocol thực sự được dùng

### 3.1 Inventory và provenance

**Inventory** là danh sách file; **provenance** là thông tin file đến từ đâu, phiên bản nào và đã qua xử lý gì.

| Thư mục trong ZIP | Số WAV từ central directory |
|---|---:|
| `clean_train` | 23.075 |
| `clean_test` | 1.100 |
| `noise_train` | 128 |
| `noise_test` | 51 |

Toàn archive có **24.354 WAV** trong bốn thư mục trên. Inventory đầy đủ ghi member/size/CRC/group; không có nghĩa đã decode và audit waveform của toàn bộ 24.354 files. Chỉ selected sources được decode, hash bytes và hash audio mono 16 kHz.

- ZIP SHA-256: `361c40eba8787b396ad442f9e350b058ae90d47074f3da4242887413d806ddd1`.
- ZIP comment: `fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742`. Dùng làm revision hint; không xem comment là chữ ký xác thực nội dung. Hash local mới xác định chính xác archive đã dùng.
- README trong ZIP không khớp một số tên thư mục thực. Loader dựa trên inventory, không đoán từ README.
- Không gọi `extractall`; từ chối member có traversal/absolute path/symlink/duplicate name. Chỉ ghi các WAV đã chọn và README/LICENSE evidence.

Nguồn chính thức: [MS-SNSD tại revision tương ứng](https://github.com/microsoft/MS-SNSD/tree/fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742), [bài báo MS-SNSD](https://www.isca-archive.org/interspeech_2019/reddy19_interspeech.html).

### 3.2 Terms và những gì chưa xác minh

[README upstream — Dataset licenses](https://github.com/microsoft/MS-SNSD/tree/fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742#dataset-licenses) liệt kê PTDB-TUG, Edinburgh, Freesound CC0 và DEMAND với terms riêng. **MIT áp dụng code**, không tự áp dụng mọi audio file. [Nguồn Edinburgh](https://datashare.ed.ac.uk/handle/10283/2791) mô tả clean speech từ CSTR VCTK và có End-user Licence.

Archive không cung cấp bảng map từng file sang recording gốc/license. Vì vậy manifest ghi `file_level_original_source_mapping=not_supplied_in_archive`, giữ bản README evidence và không tự gán từng noise file là CC0. Không tuyên bố đã hoàn tất per-file license clearance hoặc cho phép redistribution toàn bộ audio. ZIP/raw/pairs đều bị Git ignore; snapshot manifests chỉ chứa metadata.

### 3.3 Custom pilot split, không phải official benchmark

Chỉ dùng `clean_train` và `noise_train` làm nguồn. Dữ liệu upstream test được **giữ ngoài pilot**, không đưa vào train/validation/test mới. Các tập M5 là custom pilot, không thể báo là official MS-SNSD benchmark.

- Clean training filenames có **58 prefixes `p###`**. Gom toàn bộ cùng prefix vào một tập; chưa có bảng xác minh speaker identity trong archive nên `speaker_id=null`. Đây là filename-derived speaker grouping, không phải bằng chứng đã xác minh người nói. Không suy luận 58 prefixes bằng đúng “56 speakers” trong README.
- Noise gom theo category prefix trước `_number`, ví dụ mọi `AirConditioner_*` cùng tập. Hai cách viết `AirportAnnouncement`/`AirportAnnouncements` được gom chung. Đây là cách grouping bảo thủ vì thiếu parent-recording metadata; selected category labels cũng tách giữa ba tập. Không chứng minh mọi recording gốc độc lập hoặc noise categories không liên quan.
- Assign groups theo SHA-256 với seed/namespace; ratios 70/15/15 tính theo **số nhóm**, có làm tròn và mỗi tập ít nhất một nhóm. Clean groups được phân 40/9/9. Duration quotas cũng là 70/15/15, nhưng phải lấy nguyên file nên có overshoot.
- Loại exact duplicates theo byte hash hoặc decoded mono 16 kHz hash, kiểm tra lại disjoint groups/paths/hashes. Không có near-duplicate detector; khác hash không chứng minh khác người nói/recording gốc.
- Không chia overlapping frames ở M5. Cố định source splits, sau đó mới cắt clean crops không chồng lấn; M6 phải giữ nguyên split khi tạo STFT/context windows.

Mỗi tập pilot chọn **hai noise files khác category**, nên rất ít môi trường noise. Đây là data-pipeline pilot; không đủ để kết luận tổng quát về speech quality hoặc khả năng tổng quát hóa model.

### 3.4 Preprocessing, crops và reproducibility

- Dùng lại `to_mono` và `resample_audio`: mean channels, polyphase FIR/Kaiser 5, zero boundary, không peak normalize. Audio mặc định 16 kHz float32 mono.
- Crop mặc định 4 giây = **64.000 mẫu**, shape `(64000,)`. Bỏ nguồn ngắn hơn 4 giây; không kéo dài bằng lặp waveform hoặc padding. Bỏ phần đuôi clean không đủ một crop.
- Quy tắc bỏ nguồn ngắn ưu tiên các utterances dài hơn; subset này chưa đại diện đầy đủ cho phân bố độ dài toàn corpus.
- Duyệt crop pool theo hash ổn định. Nếu yêu cầu số mixtures vượt số clean crops, tái dùng crop **trong cùng tập**, ghi `clean_crop_reuse_index`; không diễn giải đó là thêm dữ liệu clean độc lập. Pilot thực tế không tái dùng clean crop; smoke nhỏ có tái dùng.
- Noise chọn file rồi random offset hợp lệ, không nối/lặp noise để bù thiếu độ dài. Crop có năng lượng zero báo lỗi; không tạo SNR giả. Nguồn hoàn toàn zero/short/duplicate bị loại trước selection.
- SNR mặc định 0/5/10 dB, chia vòng đều trong mỗi tập. Mixer giới hạn [-40,40] dB để residual float32 còn được kiểm tra ổn định.
- Seed gốc 0; mỗi `case_id` có seed SHA-256 riêng cho `PCG64`. Không dùng random global state. `case_id` có phạm vi trong một dataset; `dataset_id` còn gắn archive hash, config và implementation hashes.
- Chưa fit learned normalization hoặc extract ML features. M6 chỉ được fit feature statistics trên training set; không dùng validation/test cho bước đó.
- Trần **200 MiB áp dụng audio nguồn được lấy ra**, không áp dụng ZIP có sẵn hoặc tổng dung lượng paired FLOAT WAV. Không có network/download code.

Đây là adaptation độc lập về split/mixer, không phải chạy nguyên recipe upstream. Inspection `audiolib.py` cho thấy mixer gốc dùng một biểu thức khác: với hai RMS đã bằng nhau, hệ số noise là `10**(-r/40)`, thay vì `10**(-r/20)` theo định nghĩa whole-clip SNR ở trên. Không chạy script đó và không dùng output của nó làm ground truth cho tests M5.

## 4. Implementation — modules, interfaces và data flow

| File | Trách nhiệm |
|---|---|
| [archive.py](../src/speech_enhancement/data/archive.py) | ZIP inventory, safe member checks, decode một member, byte/audio hashes |
| [splits.py](../src/speech_enhancement/data/splits.py) | `assign_groups`, `stable_key`, `audit_sources` |
| [mixing.py](../src/speech_enhancement/data/mixing.py) | `MixedAudio`, `mix_at_snr`, SNR check riêng của mixer |
| [pipeline.py](../src/speech_enhancement/data/pipeline.py) | `DatasetConfig`, `prepare_dataset`, `verify_dataset`, JSONL I/O |
| [CLI example](../examples/m5_prepare_dataset.py) | Chuẩn bị từ ZIP hoặc verify-only |
| [Smoke config](../configs/m5_smoke.json) / [pilot config](../configs/m5_pilot.json) | Config tường minh, không hardcode đường dẫn máy cá nhân |

Dependencies: `data -> core/audio + NumPy/SoundFile + standard library`. Không import methods, GUI, registry, Evaluation hoặc PyTorch; root package không tự nạp data. Không sửa Denoiser/AudioBuffer/EnhancementResult hoặc engine/GUI M1–M4.

```text
Local ZIP (read only)
  -> archive inventory + README/LICENSE evidence
  -> whole-source group assignment
  -> select/decode/hash subset -> raw WAV + sources.jsonl
  -> audit split boundaries
  -> clean crops + noise offsets -> mix_at_snr
  -> clean/noise/noisy FLOAT WAV + mixtures.jsonl
  -> readback + source regeneration + ZIP hash recheck -> run.json
```

| Output | Nội dung |
|---|---|
| `archive_members.jsonl` | Inventory central directory, không phải full audio audit |
| `raw/` | Original selected WAV bytes; README và code LICENSE evidence |
| `sources.jsonl` | IDs/groups/splits, paths, rates/channels/durations, hashes/provenance |
| `split_audit.json` | Những invariants đã kiểm tra và những identity claims chưa được xác minh |
| `pairs/{split}/` | Clean, scaled noise và noisy FLOAT WAV |
| `mixtures.jsonl` | Case ID, seed, nguồn, crop offsets, requested/measured SNR, gains, paths/hashes |
| `run.json` | Config, runtime versions, archive/implementation hashes, dataset ID và verification |

`run.json` chỉ được tạo sau khi verification thành công. Nếu lỗi giữa chừng, thư mục có thể chứa outputs chưa hoàn thành; giữ lại để điều tra, không tự xóa hoặc ghi successful status. `prepare_dataset` từ chối thư mục output đã có.

Sau khi activate Conda, chạy từ project root:

```bash
python -B examples/m5_prepare_dataset.py --config configs/m5_smoke.json
python -B examples/m5_prepare_dataset.py --config configs/m5_pilot.json
```

Default archive là `MS-SNSD-master.zip`; có thể chỉ rõ `--archive`. Default mỗi lần tạo run mới dưới `data/m5/`. Có thể đặt `--output-dir` trỏ đến thư mục **chưa tồn tại**.

Các bản output cuối đã tạo trên máy này:

```text
data/m5/2026-12-11-smoke/
data/m5/2026-12-11-pilot/
```

Verify lại dữ liệu, chỉ đọc:

```bash
python -B examples/m5_prepare_dataset.py --verify-only data/m5/2026-12-11-pilot
```

## 5. Verification — kết quả thực tế

Trong development: targeted tests ban đầu **58 passed in 3.11s**; sau bổ sung seed/config/integrity checks: **61 passed in 2.81s**. Tests dùng synthetic ZIP do tests tự tạo, không bắt buộc download hoặc có archive 2,3 GB trên máy thành viên 2.

Tests gồm hand-calculated SNR/gain, 0/5/10 dB và biên mức hỗ trợ, common scaling/input immutability, pauses, zero power, invalid shapes/rates/configs, split/group/hash leakage, ZIP traversal/symlink, stereo 8 kHz preprocessing, bitwise repeatability hai runs, crop reuse, corruption/config/crop errors và CLI/no-overwrite.

Smoke thật: **18 mixtures**, 12/3/3, 6 clean source files và 6 noise source files. Selected clean khoảng 34,54 giây; nguồn audio 25.072.686 bytes. Đây chỉ là kiểm tra đường đi của dữ liệu.

Pilot thật:

| Tập | Clean files | Filename groups | Clean source seconds | Mixtures | Mỗi SNR 0/5/10 |
|---|---:|---:|---:|---:|---:|
| Train | 238 | 40 | 1262,263125 | 210 | 70 |
| Validation | 53 | 9 | 274,6715625 | 45 | 15 |
| Test | 51 | 9 | 274,85425 | 45 | 15 |

Tổng **342 clean files**, khoảng **30,196 phút clean source**, 6 noise files, **81.959.314 bytes (~78,16 MiB)** selected source audio. Crop pool có 258/55/53 clean crops hợp lệ; 300 mixtures dùng 300 clean crops riêng, tổng **20 phút mixture**. Source duration và mixture duration là hai đại lượng khác nhau.

Pilot source selection đã bỏ qua 2.786 clean candidates ngắn hơn crop. Mỗi dataset đều được readback, kiểm tra hashes, giới hạn peak, SNR components/residual, source split/role/crop và **dựng lại từng output từ raw source/crop/scales**. Các buffers float32 khớp từng mẫu trong runtime đã dùng. Không suy ra bitwise reproducibility trên mọi phiên bản/thư viện/nền tảng.

Hai bản cuối `2026-12-11-smoke`/`2026-12-11-pilot` đều pass verification. Sai lệch lớn nhất của pilot: component SNR khoảng **7,60e-8 dB**, residual SNR khoảng **2,44e-8 dB**. ZIP hash được kiểm tra trước/sau từng preparation và không đổi. Snapshot pilot có `dataset_id=680b7c6bd28d94dcce2800d8ea9ae0b41f0c03e757d59cefc44ea4ba3dd39635`; code hashes trong snapshot khớp source hiện tại.

**Một full regression cuối mốc: 320 passed in 41.52s**, gồm 259 cases M1–M4 và 61 cases M5. Command thực tế:

```bash
env QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m5-tests PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

Không cài dependencies hoặc thay environment. Runtime vẫn Python 3.12.16/NumPy 2.5.5/SciPy 1.18.1/SoundFile 0.14.0; PyTorch chưa cài. Đã đối chiếu 109 Conda packages với explicit spec, và 7 baseline file hashes (core/audio/STFT/hai DSP methods/core lock/GUI lock) không đổi. Chỉ chỉnh docs/snapshot README sau full run, không sửa source/tests.

Kiểm tra bàn giao cuối: verify-only CLI thực chạy trên final pilot, **300/300 cases pass**. AST parse 49 Python files; compile 8 Python documentation snippets; 10 Markdown files/106 local links và anchors hợp lệ; JSON/TOML parse; snapshot manifests byte-identical với final run và implementation hashes khớp source. `git check-ignore` xác nhận ZIP và generated data không được đưa vào Git; chưa commit/push.

Chưa có speech quality benchmark, SNR improvement của denoiser, processing-time report, subjective listening, trained model hoặc Evaluation runner. Mixer SNR checks không thay thế metric framework thành viên 2 phụ trách.

## 6. Key takeaways và tích hợp sau M5

M6 đọc **một dataset root cùng `mixtures.jsonl`**. Mỗi row trỏ `noisy_path`, `clean_path`, `noise_path`, `split`, và provenance. Không shuffle tất cả rows rồi chia lại; chỉ shuffle training rows khi tạo minibatches. Không trộn manifests của smoke và pilot thành dataset lớn hơn vì chúng chia sẻ nguồn.

Thành viên 2 có thể tạo BenchmarkCase bằng cách load noisy/clean **từ cùng row**, giữ alignment và scale. Chỉ đưa noisy vào `enhance`; giữ clean để tính reference metrics. `noise_path` là component ground truth của mixture: không dùng làm manual noise profile trong inference thông thường. M5 không tạo independent observed noise profiles; DSP benchmark có thể dùng automatic mode, hoặc protocol profile độc lập được chốt sau.

Snapshots metadata cho bàn giao nằm ở [manifests/m5_pilot](../manifests/m5_pilot/). Các paths trong snapshot được tính từ **dataset root được tái tạo**, không phải từ thư mục snapshot. Người khác cần đúng archive SHA/config/runtime rồi chạy CLI để có audio local; Git không mang theo WAV/ZIP. Khi Evaluation được ghép sau, vẫn cần independent checks cho metric/runner/timing và freeze final test protocol trước khi báo kết quả.

## 7. Knowledge check

1. Vì sao chia các đoạn của cùng recording vào train/test có thể làm kết quả quá lạc quan, dù tên file đoạn khác nhau?
2. Nếu giảm peak của noisy mà giữ clean reference nguyên biên độ, quan hệ paired data và SNR evaluation sẽ bị ảnh hưởng thế nào?
3. Vì sao noise component trong `noise_path` không được dùng làm observed manual noise profile khi so sánh inference thông thường?

## 8. Next step

Review M5 trước khi chuyển M6. M6 cần chốt features/target mask/context/shapes/loss/model/training budget, kiểm tra PyTorch compatibility và xin approval riêng trước cài đặt/training. M5 không tự mở approval M6.

Cập nhật sau approval riêng: [M6 đã triển khai](m6_neural_masking.md) và training trên đúng train/validation pilot M5. Các con số M5 ở trên là verification ledger khi kết thúc M5; hạn chế source identities/terms vẫn được giữ trong M6 provenance.
