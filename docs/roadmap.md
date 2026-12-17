# Development roadmap

Status: M0 hoàn thiện ngày 2026-11-29; Conda/M1 ngày 2026-11-30; M2/M3 DSP và M4 GUI ngày 2026-12-10; M5 dataset/M6 ML/M7 neural GUI và M8 docs/handoff ngày 2026-12-11 theo approvals riêng. Chủ dự án duyệt engine/GUI/ML trước, Evaluation bàn giao/ghép sau. Phần GUI M7 có source/tests/native smoke; full benchmark gốc M7 chưa nghiệm thu. M8 ban đầu cung cấp tutorial/reference checks. Sau approval 2026-12-13, Evaluation/GUI metrics đã được triển khai, full suite 444 pass, benchmark 900 rows và tài liệu thuyết trình đã có; xem cập nhật sau M8 bên dưới.

## Nguyên tắc làm việc

Mỗi milestone: Goal -> Intuition/Theory -> Design -> Implementation -> Verification -> Teaching -> 2–3 Knowledge Check questions -> chờ phản hồi và approval trước khi chuyển mốc.

Trước khi ghi source, chạy code/tests, cài gói hoặc thay đổi môi trường: kiểm tra hiện trạng bằng read-only operations, nêu approach/files/assumptions/verification/risks và xin approval trong phạm vi cụ thể. Sau approval không hỏi lại cho minor steps đã được bao phủ. Thay đổi lớn cần duyệt lại.

Không tự tải dataset, overwrite artifacts, commit/push hoặc sửa Python hệ thống. Dependencies được chốt bằng môi trường thực, không bằng phỏng đoán.

## Lộ trình chính, giữ nguyên sau điều chỉnh GUI-first

| Mốc | Nội dung và đầu ra | Acceptance criteria dự kiến | Ngày |
| --- | --- | --- | --- |
| M0 | Requirements, architecture, contracts v0.1, dependency manifest, team handoff | Tài liệu nhất quán; responsibility/interface/timing/scientific boundaries rõ; TOML hợp lệ; không source M1 | 0.5 |
| M1 | Core contracts; audio loading/saving, mono/resampling; STFT/iSTFT; plots | Round-trip trong tolerance đã chốt; đúng sample rate/length; silence/short/odd-length cases; I/O không silently clip/normalize | 1.5 |
| M2 | Noise estimation và Spectral Subtraction | Manual/automatic modes theo assumptions; stable finite output; spectral floor; synthetic behavior và failure cases được kiểm tra | 1.5 |
| M3 | Wiener, PSD/power estimation, DSP comparison | Output contract; không oracle inputs; so sánh cùng inputs/profile; runner tích hợp cả hai DSP methods | 1.5 |
| M4 | GUI MVP: load, controls, background processing, playback, plots, export | P0 chạy end-to-end không PyTorch/checkpoint; responsive processing; errors rõ; kiểm tra export và audio backend thực tế | 3 |
| M5 | Dataset inventory/terms; manifests; splits; controlled-SNR mixing | Smoke subset trước scale-up; không leakage theo split protocol; mixing/scaling/SNR và seeds được kiểm tra | 2 |
| M6 | Tiny MLP masking; Dataset/DataLoader; training nhỏ; checkpoint; inference | Shapes/features/target/loss rõ; validation dùng model selection; checkpoint tái load; inference đúng contract | 3 |
| M7 | Benchmark đầy đủ; neural GUI integration | Cùng test cases; config/runtime/provenance; raw rows và aggregation; failures được báo cáo; GUI thêm method qua registry | 2 |
| M8 | Refactor cần thiết; docs/tests; run commands; demo/interview summary | Có hướng dẫn tái lập dựa trên commands thực chạy; giới hạn/kết quả đúng bằng chứng; không claim vượt dữ liệu | 2 |
| Buffer | Lỗi môi trường, tích hợp và thời gian học | Ưu tiên P0; giảm scope thay vì bỏ correctness | 2 |

Tổng dự kiến: **19 ngày**, dựa trên giả định khoảng 3–4 giờ tập trung/ngày cho nhánh chính. Đây là planning estimate, chưa phải thời gian đã đo và không tự rút ngắn chỉ vì có hai thành viên.

Wavelet chưa được triển khai trong các mốc này; thiết kế interface phải cho phép thêm sau. Không thêm architecture/model/UI phức tạp để tăng vẻ hoàn thiện.

Trạng thái tại thời điểm M3: DSP Engine/demo đã có, tiêu chí runner tích hợp hai DSP methods trong bảng trên vẫn **pending**. Chủ dự án đã duyệt triển khai phần engine/tests/demo trong khi chờ Evaluation; không đổi tiêu chí runner thành đã đạt nhờ common call tests.

## Nhánh Evaluation — specification ban đầu và tiến độ mới

Quyết định được duyệt trước M4: không chặn engine/GUI/ML vì chưa có Evaluation. Bảng nhánh dưới giữ mối liên hệ công việc ban đầu, nhưng thời điểm Evaluation được dời sau phần implementation/handoff M8 theo mong muốn chủ dự án. Các tiêu chí metrics/runner/timing vẫn chưa đạt; không bị xóa hoặc xem là đã kiểm tra bằng GUI demo. M5 data audit/splits và M6 validation/model selection vẫn bắt buộc đúng trong nhánh chính.

| Khi nhánh chính ở | Thành viên 2 làm | Điều kiện đầu vào |
| --- | --- | --- |
| M0 | Review contracts, metric definitions, timing/report schemas | Tài liệu M0 |
| M1 | SNR/SNR improvement, synthetic fixtures, unit tests | Contract spec; NumPy và pytest trong môi trường được duyệt |
| M2 | Identity/mock denoisers, benchmark runner, fake-clock tests | Minimal core types/protocol; không cần DSP |
| M3 | DSP integration tests và report smoke run | Hai DSP instances đáp ứng contract |
| M4 | P0 evaluation report; hỗ trợ GUI metrics integration | Output waveform và shared timing helper |
| M5 | Audit evaluation manifest, alignment và split boundaries | Dataset manifest do thành viên 1 tạo |
| M6 | Neural adapter contract checks | Inference adapter; không cần model thắng DSP |
| M7 | Full comparison, aggregation, figures, limitations | Frozen final test protocol |
| M8 | Evaluation documentation và evidence review | Kết quả thực đã đo |

Nhánh này không thay đổi numbering/thứ tự roadmap chính. Sau approval triển khai, metric functions có thể được viết từ synthetic arrays trước khi audio loader hoàn tất. Minimal shared contracts được tạo đầu M1; không phải đợi algorithms.

## Cổng GUI MVP cuối M4 — trạng thái lịch sử trước khi ghép Evaluation

Các tiêu chí gốc của P0 bên dưới vẫn được giữ. M4 nghiệm thu phần GUI chức năng; reference metrics/shared timing dời sang lúc ghép Evaluation. GUI dùng được không đồng nghĩa toàn bộ P0 gốc đã hoàn thành.

- Load và preprocess WAV về 16 kHz mono với hành vi rõ ràng.
- Cả Spectral Subtraction và Wiener chạy với interface đã chốt.
- Có manual profile và automatic estimator được mô tả đúng limitations.
- GUI hiển thị original/enhanced waveforms và spectrograms; phát và xuất audio.
- Worker xử lý không chặn tương tác GUI; lỗi không làm ứng dụng mất kiểm soát.
- Reference metrics và processing time đi qua cùng evaluation/timing logic đã kiểm thử.
- P0 chạy không PyTorch/checkpoint; optional ML không khả dụng không phá DSP workflow.

Không yêu cầu mọi recording có SNR improvement dương. Một implementation đúng vẫn có thể thất bại khi assumptions không phù hợp.

## Trình tự tích hợp

1. M1: chốt concrete core types/protocol và shared contract tests; thông báo thay đổi so với v0.1 nếu có.
2. M2: thành viên 2 chứng minh runner hoạt động bằng Identity và negative mocks; không chờ noise algorithms.
3. M3: thay mock instances bằng hai DSP instances ở composition layer; runner/metric logic không sửa theo tên method.
4. M4: GUI gọi processing service và shared metrics/timing, không viết lại evaluation.
5. M6/M7: thêm neural adapter/registry entry; đảm bảo training/inference config khớp trước benchmark.

Chi tiết ownership, schemas và tests: [team handoff](team_handoff.md).

## Verification ledger ban đầu tại M0 — 2026-11-29

| Hạng mục | Bằng chứng/trạng thái |
| --- | --- |
| Repository trước khi tạo docs | Read-only listing và `git status`: chưa có source, chưa có commit |
| Python | Symlink trỏ 3.14; documentation checks chạy bằng Python 3.14.4; chưa xác minh đầy đủ ABI/platform |
| Local library versions | Đã đọc metadata; chưa import-test |
| Online compatibility | Đã đối chiếu metadata/release files; xem architecture; chưa resolver/install/smoke tests |
| DSP, evaluation, GUI, ML | Chưa triển khai hoặc chạy tests |
| Dataset | Chưa tải, kiểm kê hoặc dùng cho experiments |
| Experimental results | Chưa có |
| Tài liệu và cấu hình M0 | Sáu tệp UTF-8, TOML parse/metadata/groups, tám local file links, code fences và tổng 19 ngày: checks đã pass |
| Git ignore | Root data/artifacts/outputs/results bị ignore; source data package và test WAV paths không bị ignore trong kiểm tra |

Documentation checks dùng Python standard library với bytecode writing tắt; không import dependencies ứng dụng và không tạo `.venv`/source M1. Chưa dùng Markdown renderer để xác minh anchors/layout. Các checks này không thay thế environment validation hoặc algorithm tests.

## Environment setup — 2026-11-30

Theo approval riêng, đã thay lựa chọn `.venv` bằng Conda environment `speech-enhancement`, Python 3.12.16, tại `/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement`.

Đã thực hiện: Conda dry-run rồi cài bộ dependencies ban đầu từ `conda-forge`; kiểm tra interpreter/prefix và direct imports; SciPy signal/linalg/ShortTimeFFT availability; SoundFile/libsndfile/WAV support; Matplotlib pyplot với Agg; `pip --no-cache-dir check`; kiểm tra metadata/history các environments có sẵn không đổi. Cache warnings do sandbox đã được xử lý và kiểm tra lại; xem [architecture](architecture.md#conda-setup-đã-thực-hiện-ngày-2026-11-30).

[environment.yml](../environment.yml) pin direct versions. [Linux explicit spec](../environment-linux-64.explicit.txt) ghi exact builds/URLs/MD5 của 109 packages. Chưa kiểm tra tái tạo trên máy thành viên 2 hoặc nền tảng khác.

Ở thời điểm setup, PyTorch/PySide6 compatibility chỉ ở mức release metadata cho Python 3.12; GUI/ML packages chưa cài. Khi đó chưa có source/tests M1. Approval implementation M1 sau đó được ghi ở mục dưới; environment setup không tự mở approval cho milestones khác.

## M1 implementation — 2026-11-30

Đã tạo shared contracts/validation, WAV I/O, mono mean policy, polyphase resampling, STFT/iSTFT, Matplotlib plots, tests và demo. Package được cài editable với --no-deps --no-build-isolation trong đúng Conda environment, không cài thêm thư viện bên ngoài.

Verification thực tế: **99 passed in 3.98s**, chạy pytest với -W error; demo synthetic 2 s/seed=0, 32000 samples, spectrum (257,253), float32 reconstruction max/RMS error 0.0. Đã xem trực tiếp waveform/spectrogram PNG. CLI tests gồm cả PCM16 stereo 48 kHz -> mono 16 kHz và bảo vệ output đã tồn tại.

Xem [hướng dẫn và Knowledge Check M1](m1_audio_pipeline.md). Đây là trạng thái lịch sử khi kết thúc M1; noise estimation/Spectral Subtraction được thực hiện sau approval M2 dưới đây. Roadmap chính và ownership không đổi.

## M2 implementation — 2026-12-10

Đã tạo manual/low-energy automatic noise estimator và power-domain SpectralSubtractionDenoiser; waveform contract v0.1 giữ nguyên. Defaults: alpha=1, beta=0.02 theo noisy power, automatic ceil(20% complete frames), minimum 5; manual >=1 complete frame. Silence trả zero copy; short automatic báo yêu cầu manual. Không cài thêm dependencies.

Full suite **162 passed in 11.43s**, -W error, gồm 99 M1 + 63 M2. Hai demos automatic/manual cùng synthetic input 2 s đã chạy, output WAV/PNG/metadata; manual dùng independent synthetic noise observation. Đã xem plots, kiểm tra pip dependencies và 109 Conda packages khớp lock. Continuous clean tone là negative example đã test: automatic estimate có thể xóa tín hiệu khi không có noise-dominant pauses.

Xem [hướng dẫn và Knowledge Check M2](m2_spectral_subtraction.md). Tại cuối M2, Wiener/registry/GUI/Evaluation/ML chưa có. Sau đó M3 thêm Wiener và M4 thêm registry/GUI theo approvals riêng; Evaluation và ML vẫn chưa triển khai. GUI MVP đứng trước ML training.

## M3 DSP implementation — 2026-12-10

Đã thêm WienerConfig/wiener_gain/WienerDenoiser, common inference tests cho cả hai DSP methods, shared-input comparison demo và docs. Dùng shared STFT/noise estimator, estimated speech power=max(noisy-noise,0), không temporal smoothing, amplitude floor mặc định sqrt(0.02). Không dùng clean/oracle noise trong inference, không sửa engine M1/M2 hoặc cài thêm dependencies.

Development: targeted algorithm/common-contract suite 56 passed in 0.62s; targeted demo suite 6 passed in 8.76s. Một full regression cuối mốc: **224 passed in 19.27s** (162 cũ + 62 M3), warnings thành errors. Hai demos auto/manual dùng shared observations/config/floor đã export WAV/plots/metadata; đã xem các plots và kiểm tra WAV thực tế.

Theo phạm vi đã duyệt, **runner integration còn chờ module Evaluation thành viên 2**. Common call tests/demo không chứng minh metric/timing/aggregation framework hoạt động. Chưa speech-quality benchmark, listening hoặc GUI. Xem [hướng dẫn và Knowledge Check M3](m3_wiener.md). Review/approval riêng trước M4; không tự chuyển milestone.

## M4 GUI implementation — 2026-12-10

Đã thêm registry metadata/lazy factories, processing service/private read-only input/output validation, preview và GUI. Jobs load/denoise/preview/export chạy background; widgets/render main thread; finite worker/deferred close/join/native-widget cleanup. Có hai DSP methods, auto/manual, playback, plots và FLOAT export/no-overwrite. Non-STFT mock qua metadata đã được kiểm tra mà không sửa GUI algorithm logic.

Qt Essentials/Addons/shiboken6 6.12.0 cài bằng pip trong đúng Conda env sau resolver/platform checks; core 109 Conda packages và engine M1–M3 hashes không đổi. GUI dùng Matplotlib QtAgg, không thêm PyQtGraph/WebEngine/PDF/PyTorch. GUI overlay lock/caveats tại [M4](m4_gui.md).

Final regression: **259 passed in 40.42s** (224 cũ + 35 M4), một full run sau source hoàn tất. Native Wayland smoke load→DSP→plots→export thành công; audio backend PlayingState/position=128 ms được quan sát. Chưa subjective listening hoặc speech-quality/processing-time benchmark. Native crashes phát hiện trong development được ghi cùng fixes/reruns tại M4.

Đây là ghi nhận cuối M4: GUI chức năng đủ để review, **P0 Evaluation/full comparison vẫn pending**. M5 dataset, M6 training/validation, neural GUI M7 và M8 handoff cần từng approval; M7 benchmark/quality conclusions ghép sau khi Evaluation có mặt. Approval M5 được ghi ở mục dưới, không nằm trong approval M4.

## M5 dataset implementation — 2026-12-11

Approval M5 bao gồm inventory/manifests/splits/mixing/tests, sau đó chủ dự án chỉ định ZIP local đã tải. Không download, không execute archive scripts hoặc sửa môi trường. Archive SHA-256/revision hint/terms evidence được ghi; không gán per-file license hoặc speaker identities chưa có mapping.

Data package dùng core/audio/NumPy/SoundFile + standard library. Custom train/validation/test từ upstream training; filename speaker-group và noise-category grouping trước segmentation; exact byte/decoded-audio dedup/audit. Upstream test không dùng. Defaults: 4s/16kHz, seed=0, SNR 0/5/10 dB whole-clip, float64 mixing/common headroom gain -> paired FLOAT WAV. Không clip/normalize riêng.

Targeted suite sau cập nhật: **61 passed in 2.81s**. Một full regression sau source hoàn tất: **320 passed in 41.52s**, -W error/PYTHONWARNINGS=error (259 cũ +61 M5). Smoke 18 mixtures pass trước pilot. Pilot đã tạo 300 cases (210/45/45), 342 clean sources khoảng 30,2 phút +6 noise sources, 78,16 MiB selected source audio; bitwise float32 source regeneration/readback trong runtime hiện tại. ZIP/baseline hashes và 109 Conda packages không đổi. Manifests/runtime/code hashes và verification cuối tại [M5](m5_dataset.md).

M5 kiểm chứng correctness của pipeline theo custom grouping đã công bố; **speaker identity, original noise parent-recording mapping và per-file license mapping vẫn unresolved**. Không đánh đồng exact disjointness với bằng chứng độc lập hoàn toàn hoặc official MS-SNSD benchmark. Đây là trạng thái cuối M5; approval/implementation M6 bên dưới giữ nguyên các limitations đó.

## M6 neural engine/training — 2026-12-11

Được duyệt cấu hình/model/target/CPU setup và smoke/pilot training. Đã thêm Torch2.15.0+cpu +7 dependencies, không thay existing versions/109 Conda builds. Import/NumPy bridge/forward/backward/state_dict smoke passed; Linux CPU overlay hash lock tách core/GUI. Không dùng torchaudio/pretrained model.

Shared STFT 512/128; noisy log features và train-only stats; context 5 frames; tiny MLP 1285->128->128->257/ReLU/Sigmoid; sqrt-power IRM adaptation/MSE; CPU 4 threads, Adam 1e-3/batch 256/seed 0. Validation macro MSE chọn checkpoint; không extract test-set features hoặc test scores. Waveform adapter giữ contract v0.1, không nhận observed noise profile hoặc targets.

Targeted **40 passed in 8.19s**. Một full regression sau source/tests hoàn tất: **360 passed in 54.64s** (320 cũ +40 M6), warnings thành errors. Smoke 1 epoch pass; fresh pilot dừng sau 5 epochs, chọn epoch 2, validation MSE 0.156888->0.123924, loss sau reload khớp. CLI neural inference/export validation WAV đã chạy. Existing source/manifests/locks và M5 data hashes không đổi. [M6](m6_neural_masking.md) ghi commands/artifacts/snapshots/limitations.

Đủ để review phần neural Engine/training/checkpoint M6. Chưa neural GUI, Evaluation/quality/timing comparison hoặc subjective listening. M7 GUI integration chỉ bắt đầu sau approval; benchmark ghép khi thành viên 2 bàn giao Evaluation, không biến mask loss thành speech-quality claim.

## M7 neural GUI integration — 2026-12-11

Sau approval riêng đã thêm neural lazy factory vào registry, directory picker theo metadata, optional availability và description, noise-profile capability guard và nhớ parameters trong phiên app. Load checkpoint/inference vẫn trong worker, cùng processing service/plots/playback/export với DSP. Không thay core/DSP/ML Engine, training lại, dùng test targets hoặc cài dependencies.

Targeted affected suites: **58 passed in 51.04s**, thêm smoke CLI test **1 passed in 5.98s**. Một full regression cuối source: **383 passed in 79.21s** (360 cũ +23 M7), warnings thành errors. Native Wayland với checkpoint epoch 2 M6 và validation noisy WAV đã chạy đủ ba methods, lưu plots/ba FLOAT WAVs 64.000 mẫu/16 kHz, error recovery và neural playback PlayingState/position 128 ms. Startup/empty-checkpoint case chưa import Torch; source/checkpoint hashes giữ nguyên. Chi tiết tại [M7](m7_neural_gui.md).

Nghiệm thu **phần neural GUI của M7** để review; full benchmark/raw rows/aggregation/runtime comparison và reference metrics trong bảng gốc vẫn pending Evaluation. Không dùng GUI smoke thay acceptance criteria đó. Đây là trạng thái tại cuối M7; approval và kết quả M8 ghi tiếp bên dưới.

## M8 documentation/handoff — 2026-12-11

Theo approval M8 + tutorial: thêm [handoff/reproducibility runbook](m8_handoff.md), [tutorial Evaluation cho người mới](evaluation_tutorial.md), [demo/interview](demo_and_interview.md) và verifier trích code sang temporary workspace. Cập nhật README/architecture/team specification; không cần refactor production engine. Không install/train/commit/push.

Tutorial xác định câu hỏi đánh giá, Noisy/SS/Wiener/Neural baselines, full-recording SNR/statuses, timing boundary, repeats/case-first aggregation, failures, common complete cases, M5 integration, outputs/listening và giới hạn pilot. Có code/tests tham khảo từng file, **chưa tạo production Evaluation**. Các checks reference chạy riêng, không dùng 383 tests lịch sử làm chứng cứ cho code mới. Kết quả/commands/artifacts tại [M8 verification ledger](m8_handoff.md#6-verification-ledger-m8).

M8 docs/handoff sẵn sàng review. Final speech quality/timing benchmark gốc M7, runner integration M3 và Evaluation/timing GUI gates M4 còn pending thành viên 2. Bước tiếp: triển khai/review framework trên synthetic/validation, freeze final protocol rồi mới đo test. Không đổi roadmap chính hoặc đánh dấu toàn bộ P0/P1 đã hoàn thành.

## Các quyết định để milestone tương ứng chốt

- M1 đã chốt: WAV FLOAT exclusive write; mean channels; polyphase FIR Kaiser 5.0/zero boundary; periodic Hann, magnitude scaling, phase_shift=0, không detrend; short padding metadata; atol=1e-6 trên bounded float32 fixtures. Chi tiết tại tài liệu M1.
- M2 đã chốt: power-domain subtraction, noisy-power floor; alpha=1, beta=0.02; automatic minimum 5 complete frames và ceil fraction; manual minimum 1; digital-silence shortcut, short automatic error/manual alternative. Chi tiết tại tài liệu M2.
- M3 đã chốt: nonnegative noisy-minus-noise speech power; direct Wiener amplitude gain, amplitude floor sqrt(0.02), zero-power handling; không smoothing trong baseline; practical approximation, không claim ideal optimality. Runner integration đã được ghép ngày 2026-12-13 sau M8.
- M4 đã chốt: metadata-driven GUI, finite background jobs, explicit ownership, shared display scale, Qt FLOAT-WAV playback, no-overwrite export; Evaluation nối sau. Verified/limitations tại M4.
- M5 đã chốt: ZIP local; custom filename/category groups; upstream test excluded; 18-case smoke/300-case pilot; whole-clip SNR 0/5/10; common-gain headroom; manifests/hashes/source regeneration. Speaker identity/original-recording/per-file license mapping chưa đủ bằng chứng, giới hạn claims ghi tại M5.
- M6 đã chốt: STFT sqrt-power IRM, log-floor/train-only normalization, 5-frame context/edge replication, 128/128 MLP, mask MSE/Adam1e-3, CPU/budgets/validation selection/inference checkpoint. Không resume optimizer hoặc infer quality từ loss.
- M7 GUI đã chốt: neural factory/capabilities/directory picker, worker checkpoint/inference, session params/error recovery, native workflow smoke. Phần benchmark waveform/timing đã freeze và thực chạy ở đợt sau M8; perceptual metrics vẫn ngoài scope hiện tại.

Không âm thầm biến lựa chọn chưa chốt thành kết quả đã xác nhận.

## Evaluation và bộ tài liệu bảo vệ sau M8 — 2026-12-13

Theo approval mới: triển khai source Evaluation/timing, benchmark script, independent WAV audit/report, GUI clean-reference metrics/time; cập nhật tutorial/source snapshots và tạo bộ tự học/thuyết trình/GPT tutor. Không retrain/retune/đổi dependency hoặc overwrite artifacts cũ.

Verification: targeted affected suites 86 pass, bổ sung reporting/integration 13 pass, **một full regression cuối 444 passed in 98.19s**. M5 integrity verify đủ 300 cases; validation smoke 12/12 rows. GUI offscreen thực chạy ba methods/checkpoint và metrics khớp shared functions. Final `test-6ex3hn1g`: **45/45 common cases, 900/900 OK rows**, independent readback 180 WAVs/900 rows với max error 3.91e-14 dB.

Runner integration M3, shared GUI timing/reference metrics M4 và full benchmark waveform/timing M7 đã có bằng chứng ở đợt này. Báo cáo [results](evaluation_results.md) giữ cả 13 neural cases Improvement âm. Perceptual/listening study, identity/source mapping đầy đủ, near-duplicate/cross-platform/streaming verification chưa thực hiện. Không tự mở milestone mới hoặc chỉnh model để nâng test scores. [Presenter guide](evaluation_presenter_guide.md) và [speaker notes](evaluation_presentation.md) chuẩn bị cho người trình bày.
