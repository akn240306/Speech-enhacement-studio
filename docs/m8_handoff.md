# M8 — tài liệu, tái lập và bàn giao Evaluation

M8 gốc: **2026-12-11**. **Cập nhật Evaluation sau approval mới ngày 2026-12-13:** đã có source Evaluation, shared timing/GUI reference metrics và final benchmark. Đọc [results](evaluation_results.md), [presenter guide](evaluation_presenter_guide.md), [speaker notes](evaluation_presentation.md), [GPT tutor prompt](evaluation_gpt_tutor_prompt.md) và mục 9 bên dưới. Các ledgers M8 ban đầu giữ lịch sử reference checks, không thay thế bằng chứng mới.

## 1. Goal và phạm vi bàn giao

M8 hoàn thiện đường dẫn sử dụng/tái lập dự án và hướng dẫn thành viên 2 tự implement Evaluation. Không cần refactor production code vì waveform contract hiện tại đã cho phép ghép cả ba methods. Không đổi thuật toán, dependency, model, dữ liệu hoặc GUI.

**Hiện đã có:** engine DSP/ML, GUI, data pipeline, checkpoint, contracts v0.1, production Evaluation/runner/timer và GUI optional clean-reference metrics. **Chưa thực hiện:** subjective listening/MOS/STOI/PESQ, cross-platform/streaming verification và identity/source mapping đầy đủ. M8 ban đầu chỉ nghiệm thu docs; implementation/benchmark mới được bổ sung ngày 2026-12-13.

| Tài liệu | Dùng để làm gì? |
| --- | --- |
| [README](../README.md) | Điểm bắt đầu, trạng thái và run commands |
| [Architecture](architecture.md) | Contracts/module dependencies/data flow |
| [Roadmap](roadmap.md) | Acceptance gates và phần còn pending |
| [Team handoff](team_handoff.md) | Specification chung để hai người review |
| [Evaluation tutorial](evaluation_tutorial.md) | Kế hoạch đánh giá project, giải thích và code/tests từng chặng |
| [Demo và interview](demo_and_interview.md) | Trình diễn và trình bày đúng mức bằng chứng |

**Điểm cần hiểu:** code chạy đúng, training loss giảm và output nghe tốt là ba nhận định cần bằng chứng riêng. Ledger M8 gốc xác nhận tài liệu/reference code. Đợt sau M8 đã đo waveform fidelity/CPU time và chuẩn bị tài liệu để thành viên 2 kiểm chứng/thuyết trình; không có perceptual listening study.

## 2. Thiết lập trên máy thành viên 2

Không sao chép nguyên thư mục Conda environment giữa hai máy. Environment chứa interpreter/thư viện; repository chứa code. Bạn có thể nhận code qua GitHub sau khi chủ dự án tự publish. M8 không commit/push hoặc giả định đã có remote.

### 2.1 Kiểm tra trước khi cài

Mở terminal trong thư mục có `README.md` và `pyproject.toml`. Kiểm tra Conda/Python/OS/kiến trúc máy. Các lệnh dưới là hướng dẫn để người nhận thực hiện, không phải các lần cài đã chạy trên máy bạn ấy:

```bash
conda --version
conda info
conda env list
```

Runtime đã verified trên máy chủ dự án: **Linux x86-64, Python 3.12.16**, core scientific packages theo `environment.yml`; ML CPU Torch 2.15.0+cpu; GUI PySide6 6.12.0. Chưa thử tạo lại trên Windows/macOS hoặc máy thành viên 2. Wheel locks Linux không phải bộ cài đa nền tảng.

### 2.2 Core/Evaluation trước, GUI/ML sau

Nếu chưa có env cùng tên, tạo **environment mới** từ repository root:

```bash
conda env create --name speech-enhancement-eval --file environment.yml --no-default-packages
conda activate speech-enhancement-eval
python -c "import sys; print(sys.executable); print(sys.version)"
python -m pip install --no-user --no-deps --no-build-isolation -e .
python -c "import numpy, scipy, soundfile, pytest; print(numpy.__version__, scipy.__version__, soundfile.__version__, pytest.__version__)"
python -c "from speech_enhancement.core.contracts import AudioBuffer; print(AudioBuffer)"
python -m pip check
```

`-e .` đăng ký project tại thư mục hiện tại để sửa source là import được ngay. `--no-deps` tránh pip tự đổi bộ core đã giải quyết bằng Conda. Không chạy bằng Python hệ thống hoặc Conda `base`. Nếu env name đã tồn tại, chọn tên mới; không xóa env cũ.

Trên Linux x86-64 phù hợp, có thể thay lệnh `conda env create` bằng exact Conda builds đã lưu:

```bash
conda create --name speech-enhancement-eval-linux --file environment-linux-64.explicit.txt --no-default-packages
conda activate speech-enhancement-eval-linux
```

Sau đó vẫn cần editable install/checks ở trên. Đây là phương án thay thế, không phải tạo cả hai env. Exact lock gồm 109 Conda builds; GUI/ML overlays tách riêng.

Trên nền tảng khác, kiểm tra resolver có builds tương ứng trước; nếu không có, báo cả hai review manifest riêng. Không âm thầm bỏ pins rồi gọi là tái tạo đúng môi trường cũ. Core synthetic tests không yêu cầu GPU, audio device, Qt hoặc Torch.

### 2.3 Optional GUI/ML trên Linux đã tương thích

Chỉ thêm khi bạn thực sự cần chạy phần tương ứng, trong env mới đã kiểm tra core. Máy khác cần kiểm tra wheel tags/runtime trước:

```bash
python -m pip install --no-user --require-hashes -r requirements-gui-linux-64.txt
python -c "import PySide6; print(PySide6.__version__)"
```

Optional CPU ML, bộ overlay hiện verified cho Linux x86-64/CPython 3.12:

```bash
python -m pip install --no-user --require-hashes -r requirements-ml-linux-64.txt
python -c "import torch, numpy; x=torch.from_numpy(numpy.ones(3, dtype=numpy.float32)); print(torch.__version__, x.numpy())"
python -m pip check
```

Không cài CUDA/torchvision/torchaudio cho dự án này. Import pass chỉ là bước đầu; forward/checkpoint/GUI integration có targeted tests ở M6/M7. Không cần cài Qt để chạy metric/runner tests.

## 3. Nhận đúng code, audio và model

| Thành phần | Đã có trong cây thư mục project? | Có theo Git mặc định không? | Người nhận dùng thế nào? |
| --- | --- | --- | --- |
| `src/`, `tests/`, `examples/`, `configs/`, `docs/` | Có | Sẵn sàng đưa vào Git, chưa commit/push bởi M8 | Đọc/chạy theo README |
| Environment manifests và wheel hash locks | Có | Sẵn sàng đưa vào Git | Tạo env riêng, kiểm tra platform |
| `manifests/m5_pilot/`, `manifests/m6_pilot/` | Có | Sẵn sàng đưa vào Git | Đối chiếu metadata, không thay audio/weights |
| `MS-SNSD-master.zip` | Local máy chủ, khoảng 2,3 GB | Bị ignore | Nhận riêng theo upstream terms hoặc lấy đúng archive/version |
| `data/m5/.../` | Smoke/pilot local | Bị ignore | Tái tạo M5 hoặc nhận riêng bộ dữ liệu hợp lệ |
| `artifacts/m6/.../checkpoint-epoch-002/` | Local, đủ weights/metadata | Bị ignore | Nhận cả folder hoặc tự tái tạo M6 |
| `artifacts/`, `results/` khác | Local outputs | Bị ignore | Không phải nội dung tự có khi clone |

Ignore giúp không đưa dữ liệu/outputs lớn lên Git, không có nghĩa chúng không cần backup. Không công khai dữ liệu chỉ vì code upstream có MIT license: terms của original audio sources khác code, per-file mapping hiện chưa xác minh đầy đủ.

Dataset pilot local hiện có:

```text
data/m5/2026-12-11-pilot/
  run.json, sources.jsonl, mixtures.jsonl, split_audit.json
  raw/                 # sources được chọn
  pairs/train/         # 210 mixtures
  pairs/validation/    # 45 mixtures
  pairs/test/          # 45 mixtures, giữ cho final Evaluation
```

Các WAV pairs dài 4 giây, mono 16 kHz FLOAT. Clean/noisy/noise cùng case có common scaling; không normalize riêng. Custom split lấy từ upstream training, không phải official upstream test. Không gộp smoke và pilot vì có nguồn chung.

Archive SHA-256 dùng ở M5:

```text
361c40eba8787b396ad442f9e350b058ae90d47074f3da4242887413d806ddd1
```

Selected inference checkpoint:

```text
artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002/
  weights.pt
  metadata.json
```

`weights.pt` SHA-256:

```text
3d218f8b35b1c9a0f04aa20b2de75fa5fb567067e26e46aa2daa086e4beab13b
```

`metadata.json` SHA-256:

```text
0e932ad021413f9626caa83c780ae00a237742138b24aa8bd845764babca0dbe
```

Metadata mô tả feature/STFT/normalization/model và hash weights. Loader M6 xác nhận tính nhất quán khi load. Checkpoint này để inference, không chứa optimizer state để resume training nguyên trạng. Chuyển checkpoint không cần train lại; numerical reproduction khi train lại trên máy khác không được bảo đảm bitwise chỉ bằng seed.

## 4. Runbook — chọn lệnh theo mục đích

Các lệnh dưới dùng **environment đã activate**, từ repository root. Không chạy tất cả mỗi lần sửa tài liệu. Các examples tạo run folder mới; với output path tự chỉ định phải chọn path chưa tồn tại.

| Muốn kiểm tra | Lệnh/đọc ở đâu | Bằng chứng có được |
| --- | --- | --- |
| Core imports/env | Mục 2 | Interpreter/packages khả dụng |
| Audio/STFT cơ bản | `python -B examples/m1_audio_pipeline.py` | Round-trip và plots synthetic |
| Spectral Subtraction | `python -B examples/m2_spectral_subtraction.py --noise-mode automatic` | Demo một method, không phải quality benchmark |
| Hai DSP cùng input | `python -B examples/m3_compare_dsp.py --noise-mode automatic` | Common waveform dispatch/export |
| Desktop app | `speech-enhancement-studio` | Workflow tương tác nếu native desktop/audio sẵn sàng |
| Dataset hiện có còn nguyên | `python -B examples/m5_prepare_dataset.py --verify-only data/m5/2026-12-11-pilot` | Manifest/hash/readback/source checks M5 |
| Tạo dataset mới | `python -B examples/m5_prepare_dataset.py --config configs/m5_pilot.json` | Run mới dưới `data/m5`, không overwrite pilot cũ |
| Neural inference | Lệnh bên dưới/[M6](m6_neural_masking.md) | Model reload và waveform output |
| GUI ba methods/headless | `python -B examples/m7_gui_smoke.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002` | GUI controls/worker/exports, không chứng minh nghe tốt |
| Tự xây Evaluation | [Tutorial chặng A–I](evaluation_tutorial.md) | Source/tests/report do thành viên 2 triển khai |

Standalone inference trên validation, output path **mới**:

```bash
python -B examples/m6_denoise.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002 --input data/m5/2026-12-11-pilot/pairs/validation/validation-000000_noisy.wav --output artifacts/m6/handoff-preview-new.wav
```

Nếu cần tái train có chủ đích sau review config/provenance, xem [M6](m6_neural_masking.md); không coi retraining là bước bắt buộc để chạy GUI/Evaluation. Giữ checkpoint đã chọn làm mốc comparison đã freeze.

Full regression gần nhất tại M7 là 383 tests; chỉ chạy lại khi có thay đổi code phù hợp hoặc cần xác nhận một môi trường mới. Khi bạn viết Evaluation, bắt đầu bằng targeted Evaluation tests trong tutorial; khi ghép service/GUI, mở rộng tới affected tests rồi mới full regression ở điểm tích hợp cần thiết.

## 5. Phân công hiện tại sau khi có Evaluation

| Người | Trách nhiệm | Bằng chứng/tài liệu |
|---|---|---|
| Coding assistant theo approval nhóm | Implementation, tests, benchmark/audit, GUI integration và bộ tài liệu | Source, run metadata, raw rows và verification ledger |
| Thành viên 1 | Review/tích hợp và quản lý project, mô tả đúng vai trò/hỗ trợ | README/architecture/source, data/model provenance |
| Thành viên 2 | Hiểu metrics/protocol, kiểm chứng một case, phân tích và thuyết trình | Presenter guide, results, speaker notes, GPT tutor prompt |
| Cả hai | Tập phản biện, nhận diện giới hạn, bổ sung listening notes khi thật sự thực hiện | Bài tự kiểm tra và câu hỏi; không bịa MOS hoặc kết quả mới |

Để đọc/thuyết trình không cần cài environment hoặc nhận toàn bộ audio ngay: docs + figures + evidence metadata đã đủ bắt đầu. Để tự chạy/kiểm lại outputs thì nhận dataset/checkpoint/run outputs tương ứng. Không retrain hoặc rerun test chỉ để có con số đẹp hơn.

## 6. Verification ledger M8

M8 thêm docs và một verifier utility; không sửa production engine/tests/dependencies. Verifier trích 11 files Python từ tutorial, compile syntax, copy `src/` sang temporary workspace, xác nhận import từ bản copy rồi chỉ chạy tests tham khảo ở đó. Không đưa `evaluation/` hoặc timing helper vào source thật.

Lệnh đã chạy bằng environment hiện có:

```bash
python -B examples/m8_verify_tutorial.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002
```

Trong lần kiểm chứng trên máy chủ dự án còn truyền `--baseline` trỏ tới snapshot tạm trước M8 để đối chiếu file/package hashes. Snapshot đó không phải dependency cần có trên máy người nhận.

**Kết quả ban đầu: 33 passed in 3.88s**. Sau rà soát bổ sung tests giữ metadata khi input lỗi, lỗi setup/callback, WAV stereo/rate/length và import không kéo Qt/Torch: **39 passed in 4.02s**. Các checks gồm tính tay/edge statuses, runner Identity/spy/failure/mutation, fake clock, snapshot/repeats, macro aggregation/JSON exclusive writes, synthetic WAV loader/CLI/reports/previews, hai DSP và neural checkpoint thật trên synthetic waveform. Đây là checks của reference code, không cộng vào ledger 383 tests production của M7.

Artifact lần đầu: `artifacts/m8/tutorial-check-5qzeds2p/verification.json`. Verifier xác nhận **75 files** trong pre-work baseline giữ nguyên, gồm source/tests/configs/manifests/environment locks/checkpoint; **40 distribution versions** không đổi. Không install, training, native GUI test hoặc final speech benchmark trong M8.

Artifact sau bổ sung: `artifacts/m8/tutorial-check-r7m63rk7/verification.json`, cũng xác nhận baseline 75 files và 40 package versions giữ nguyên. Static check đã kiểm tra 14 Markdown files, 173 local link targets tồn tại và code fences cân bằng. Lệnh setup/recreation máy thứ hai và các lệnh final Evaluation trong tutorial chưa được thực hiện trên máy bạn ấy; không gọi là verified cross-platform reproduction.

Đã kiểm tra thêm đường chạy **không truyền checkpoint** của verifier: **38 passed, 1 skipped in 3.31s**, artifact `artifacts/m8/tutorial-check-tmrhngx5/verification.json`. Skip là optional neural integration vì không cung cấp checkpoint; không diễn giải thành một neural pass. Test import trong process riêng xác nhận metrics/runner không nạp Torch/Qt. Đây vẫn là environment đã có Torch, không phải lần cài thử mới trên máy thiếu Torch. Chỉ thêm hướng dẫn cách học theo ba buổi giữa hai lần cuối, không thay Python snippets. Source baseline/package versions vẫn giữ nguyên.

| Bằng chứng | Trạng thái và giới hạn |
| --- | --- |
| M7 full production suite | Lịch sử: 383 passed in 79.21s; không chạy lại chỉ vì sửa docs |
| M7 native GUI | Lịch sử: ba exports/plots, playback backend chạy; không phải listening-quality evidence |
| M6 training/validation | Lịch sử: tiny MLP, best epoch 2; mask MSE giảm, chưa phải SNR thắng DSP |
| M8 reference snippets | Tests riêng trên dữ liệu giả, không production Evaluation acceptance |
| M8 code/data preservation | Source/checkpoint/config/package versions giữ nguyên theo snapshot |
| Final test speech quality/timing | Pending thành viên 2 triển khai/review/chạy framework |
| Listening study/other platforms | Chưa thực hiện |

## 7. Checklist trước khi chủ dự án tự đưa lên GitHub

1. Đọc `.gitignore`: ZIP, raw audio, checkpoints, results, env và secrets không nằm trong code handoff mặc định.
2. Review danh sách files định đưa vào Git bằng `git status --short`; không `git add .` một cách thiếu kiểm tra.
3. Xác nhận README không nói Evaluation đã hoàn thành; đường dẫn máy chủ được ghi là ví dụ local, không giả định giống máy người nhận.
4. Thống nhất cách nhận/tái tạo data/checkpoint ngoài Git, hashes và giới hạn licensing; backup outputs có giá trị.
5. Khi thật sự tạo commit, lưu revision thật cho experiments sau. M8 không tạo commit/remote hoặc push thay người dùng.

## 8. Key takeaways và Knowledge Check

Một handoff dùng được phải cho biết **đã có gì, thiếu gì, chạy thế nào và bằng chứng nói được đến đâu**. Phần Evaluation phát triển độc lập bằng synthetic/Identity, sau đó thay instances thật; không cần đổi waveform interface hay viết GUI mới.

1. Clone repo xong thiếu `weights.pt`: vì sao, và bạn cần nhận chính xác những files nào?
2. 33 tutorial tests pass khác gì với một báo cáo test-set SNR đã đo?
3. Muốn thêm Wavelet sau này, vì sao runner/metrics hiện không cần biết Wavelet coefficients?

Ở thời điểm M8 gốc, bước tiếp là triển khai Evaluation. Đợt approval sau M8 đã hoàn thành bước đó; hiện thành viên 2 dùng tutorial/presenter guide để học và kiểm chứng kết quả. Không tự mở thêm experiments hoặc đổi dependencies sau khi xem test scores.

## 9. Cập nhật Evaluation sau M8 — 2026-12-13

Theo approval mới: production Evaluation, GUI metrics/timing, final benchmark và bộ nội dung thuyết trình đã triển khai. Không retrain/retune, install package, commit/push hoặc overwrite research outputs cũ.

### Source và APIs

- `evaluation/metrics.py`: `MetricValue`, `snr_db`, `snr_improvement`, `evaluate_enhancement`; statuses JSON-safe, float64 trước subtraction, không epsilon/normalization/shift.
- `evaluation/schemas.py`: BenchmarkCase/Row; mỗi measured call có status/config/metadata/time và output waveform hash.
- `evaluation/runner.py`: generic waveform dispatch, private copies, validation/warm-up/repeats/failure rows; không import concrete algorithms.
- `evaluation/reporting.py`, `charts.py`, `preview.py`: case-first summaries/common cases/counts, plots và exact measured outputs; ngoài timer.
- `processing/timing.py`: shared enhance-only wall time. Service thêm `enhance_audio_with_timing`; API `enhance_audio` cũ giữ nguyên kiểu trả về. GUI thêm clean loader riêng và panel metrics; clean không đi vào denoiser.
- `examples/evaluate_m5.py`, `evaluation_report.py`, `evaluation_gui_smoke.py`: composition/freeze/run, independent WAV audit/report, offscreen GUI smoke.
- `configs/evaluation_pilot.json`: đúng pilot/checkpoint hashes và fixed protocol đã ghi trước test.

Source core/DSP/ML/STFT/noise/data, training config, checkpoint và dữ liệu giữ nguyên. Chỉ hai production files cũ được sửa: service và GUI window. Một legacy demo test assertion đổi theo metadata availability; các demo scripts M3/M4/M7 cũng cập nhật nhãn Evaluation hiện đã có. Không thay đổi numerical algorithms.

### Commands/checks đã thực hiện

Trong Conda `speech-enhancement`, interpreter `/home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python`:

```bash
python -B examples/m5_prepare_dataset.py --verify-only data/m5/2026-12-11-pilot
python -B -m pytest -q -W error tests/test_evaluation_runner.py tests/test_evaluation_reporting.py tests/test_evaluation_integration.py tests/test_evaluation_gui.py tests/test_registry_processing.py
python -B -m pytest -q -W error tests/test_evaluation_reporting.py tests/test_evaluation_integration.py
python -B examples/evaluate_m5.py --config configs/evaluation_pilot.json --split validation --limit 3 --warmup-runs 0 --measured-runs 1
python -B examples/evaluation_gui_smoke.py --dataset-root data/m5/2026-12-11-pilot --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002
python -B -m pytest -q -W error
python -B -W error examples/evaluate_m5.py --config configs/evaluation_pilot.json --final-test
python -B -W error examples/evaluation_report.py --run-dir results/evaluation/test-6ex3hn1g --publish-docs
```

Test/GUI commands dùng `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, thư mục Matplotlib cache riêng trong `/tmp`, bytecode writing tắt. Lượt full regression và GUI smoke thành công có `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`; full regression truyền checkpoint thực qua `M8_TUTORIAL_CHECKPOINT` để chạy optional neural synthetic integration. Benchmark script tự đặt các native requests trước NumPy/Torch imports và đọc lại Torch threads=1. Đây không phải đo GPU hoặc dùng audio hardware.

| Check | Kết quả thật |
|---|---|
| M5 verify | 300 cases, source regeneration bitwise equal trong runtime này; split audit pass, identity limitations giữ nguyên |
| Targeted Evaluation/affected service suites | 86 passed in 18.36s |
| Reporting/integration bổ sung | 13 passed in 4.18s |
| Một full regression cuối | **444 passed in 98.19s**, gồm 383 trước đó +61 mới |
| Validation smoke | `validation-52qkx05q`, 3 cases×4 entries×1 call =12 OK rows |
| GUI smoke | `artifacts/evaluation_gui/smoke-95pxihnb`, ba methods, metrics khớp shared functions, không audio hardware |
| Final benchmark | `test-6ex3hn1g`, 45 cases, **900/900 OK**, 45 common complete cases |
| Audit độc lập | 180 raw WAVs readback, 900 rows recomputed; max error **3.91e-14 dB**, repeat output hashes ổn định |
| Preservation | 1.284 protected files giữ nguyên từ baseline 1.330; 40 distribution versions không đổi |

Một GUI smoke harness ban đầu timeout khi nạp neural và cleanup phát sinh `QThread: Destroyed while thread ... is still running` (exit 134). Harness được sửa dùng Qt event loop thật/deferred close thay polling QTest, và run thành công dùng native thread caps phù hợp CPU protocol. Hai điều kiện này thay đổi cùng lúc, chưa tách thí nghiệm để quy nguyên nhân riêng cho GIL hay oversubscription; **không coi đó là bằng chứng thuật toán sai hoặc đã sửa model**. Không terminate production worker giữa inference. Folder failed smoke `smoke-ma1poutm` được giữ để debug.

Actual timing/quality results và limitations ở [evaluation_results.md](evaluation_results.md). Bộ metadata có thể đưa vào Git: [evidence bundle](../manifests/evaluation_pilot/test-6ex3hn1g/); audio/weights/results gốc vẫn nằm ngoài Git. Hashes/code/version snapshots cho phép truy vết source chưa commit; không bịa revision.

GUI được kiểm tra offscreen bằng dữ liệu validation và fake audio provider. Đợt này chưa kiểm native desktop/audio phần mới, subjective listening, MOS/STOI/PESQ, Windows/macOS hoặc streaming. Baseline P0 functional/metrics/timing và benchmark waveform có bằng chứng; các giới hạn đó không được suy thành đã pass.

### Kiểm tra tutorial/evidence cuối đợt

Sau khi đồng bộ code blocks trong tutorial với source hiện có, verifier snapshots chạy **53 passed in 4.10s** (`artifacts/m8/tutorial-check-dn8fg5ow/verification.json`). Lượt trước đó có 52 pass/1 fail vì workspace tạm thiếu `pyproject.toml` mà composition CLI cần hash; lỗi được tái hiện bằng FileNotFoundError và sửa bằng copy thêm manifest vào workspace tạm. Đây là lỗi của verifier hỗ trợ tài liệu, không phải lỗi benchmark/metrics production.

Sửa verifier này diễn ra sau final benchmark; source hash trong run.json giữ đúng version tại thời điểm đo. Bản verifier cũ đã lưu trong setup artifact/evidence để khôi phục snapshot. Không có thay đổi nào vào numerical benchmark/algorithms hoặc test scores sau khi nhìn kết quả; không chạy lại benchmark/full regression chỉ vì sửa fixture của document verifier. Chi tiết hashes và commands được ghi trong implementation_verification.json của evidence bundle.

Để bàn giao người trình bày, bắt đầu bằng [evaluation_start_here.md](evaluation_start_here.md). Bộ ZIP có source/docs/figures/metadata để đọc và học, không kèm audio/weights/env; evidence counts không phải chứng nhận người đọc đã nắm vững. Chưa subjective listening, native desktop/audio phần mới, perceptual metrics hoặc cross-platform reproduction.

### Cập nhật nạp clean reference từ dataset khác

GUI hiện chuẩn bị clean bằng cùng mono/resampling utility với input rồi kiểm tra length, có hiển thị format trước/sau và lỗi chênh samples/ms. Benchmark frozen/native mono/16 kHz và các kết quả đã lưu giữ nguyên. Xem [hướng dẫn và regression scope](clean_reference_loading.md).
