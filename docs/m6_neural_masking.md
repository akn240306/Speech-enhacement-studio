# M6 — Tiny neural spectral masking

Ngày triển khai: **2026-12-11**, theo approval model/target/training/environment riêng. M6 thêm CPU ML Engine và waveform adapter; GUI registry integration giữ ở M7. Evaluation Framework của thành viên 2 vẫn chưa có source.

## 1. Goal — đầu ra đã triển khai

Model nhỏ tự training từ paired data M5, checkpoint có đủ preprocessing/provenance để load lại, và `NeuralSpectralMaskDenoiser` nhận cùng waveform contract với DSP methods. Không dùng pretrained model từ bên ngoài.

Smoke chạy trước pilot. Pilot bắt đầu từ **fresh initialization**, không warm-start bằng smoke checkpoint. Dữ liệu/nhóm/splits M5 giữ nguyên, không tạo lại split ở mức frame.

## 2. Intuition/Theory — model dự đoán điều gì?

Một **time–frequency mask** gán cho mỗi ô STFT một hệ số amplitude từ 0 đến 1. Model đọc noisy features và ước lượng ô nào nên giữ/giảm. Model không trực tiếp tạo waveform mới hoặc dự đoán clean phase.

Ký hiệu `Y`, `S`, `V` lần lượt là complex STFT của noisy, clean và scaled-noise waveform. Target được chọn:

\[
M^*_{t,f}=\sqrt{\frac{|S_{t,f}|^2}{|S_{t,f}|^2+|V_{t,f}|^2}}.
\]

Khi cả hai powers bằng zero, target bằng zero. Ví dụ magnitudes speech=3, noise=4 cho target `sqrt(9/25)=0.6`. Speech-only cho 1, noise-only cho 0. Không tính `0/0` rồi chữa bằng epsilon/NaN replacement.

Đây là **IRM beta=0.5 áp dụng lên STFT** của dự án. [Wang, Narayanan và Wang (2014), Eq. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4293540/) định nghĩa dạng power-ratio này và dùng Gammatone filterbank; M6 dùng shared STFT và tiny MLP theo kiến trúc đã duyệt. Đây là adaptation về representation/model, không tái lập toàn bộ phương pháp/experiments trong paper.

Với mask dự đoán `M_hat`, reconstruct bằng `iSTFT(M_hat * Y)`. Mask là amplitude gain, không bình phương mask lần nữa. Noisy complex spectrum giữ phase gốc. Vì `Y=S+V` có cross terms/phase cancellation, IRM không đồng nhất với `|S|/|Y|`; ngay cả target mask cũng không bảo đảm waveform bằng clean. Unit test có trường hợp `V=-S`, `Y=0`: mọi attenuation mask vẫn cho zero.

**Loss** là mask MSE — trung bình bình phương sai lệch prediction/target. Nó không phải waveform SNR, speech quality hoặc processing time.

## 3. Design decisions — choices đã được duyệt

### Features, shapes và boundaries

| Thành phần | Quy ước |
|---|---|
| Audio | 16 kHz mono float32, paired scaling M5 giữ nguyên |
| Analysis | Shared STFT: FFT/window=512, hop=128, periodic Hann, magnitude scaling |
| Analysis dtype | float64/complex128 như utility M1 |
| Noisy feature | `log(max(abs(Y), 1e-7))`, natural logarithm, không phải dB |
| ML arrays | float32, một recording `(T,257)` |
| M5 clip 4 giây | 64.000 samples, 503 STFT frames gồm boundary frames |
| Context | `[t-2,t-1,t,t+1,t+2]`, flatten time trước rồi frequency |
| Minibatch input | `(B,1285)`, mặc định B=256 frames |
| Output/target | `(B,257)` |
| Hidden layers | 128/ReLU, 128/ReLU |
| Output activation | Sigmoid |
| Trainable parameters | **214.273** |

**ReLU** giữ positive hidden values và đặt negative hidden values về zero. **Sigmoid** giới hạn output mask 0–1. Đây là các phép biến đổi trong model, không phải clipping waveform.

Có hai loại boundary padding: waveform STFT zero-padding của M1 và việc lặp frame biên khi context thiếu ở đầu/cuối STFT grid. Training/normalization/loss M6 dùng toàn bộ frames mà shared STFT trả về, kể cả boundary frames. Context không lấy từ recording kế tiếp. Hai future frames phù hợp offline processing, không phải model causal/real-time.

### Normalization và split isolation

Với mỗi frequency bin, fit mean/std từ **noisy training frames**; standardize bằng `(x-mean)/max(std,1e-4)`. Fit dùng Welford merge float64 để tránh cancellation khi variance nhỏ. Stats lưu float32 cùng training case IDs/frame count; inference dùng đúng stats đó, không fit lại trên recording mới.

- Pilot training: **210 recordings / 105.630 frames**.
- Validation: **45 recordings / 22.635 frames**.
- 45 test cases không được extract features hoặc tính loss/model-selection scores trong M6. Đọc metadata/hashes để kiểm tra split không phải sử dụng test targets để tuning.
- `load_frame_records` chỉ nhận `train` hoặc `validation`. Trước STFT, kiểm tra paired WAV hashes/rate/length/additive relation, không resample ngầm để che mismatch.
- `FeatureNormalizer.fit` từ chối validation records. `FrameDataset` kiểm tra fit IDs và validation IDs không trùng.
- Chỉ cache arrays `(T,F)` và targets; tạo context khi lấy minibatch, không materialize toàn bộ `(T,5F)` dataset. `num_workers=0` giúp pipeline nhỏ dễ debug và tránh nhân bản cache sang worker processes.

Clean và `noise_path` dùng tạo target khi training/validation. Inference chỉ dùng noisy audio, fixed weights và training stats. Adapter từ chối `noise_reference` khác None; không sử dụng noise estimation thủ công hoặc automatic estimator DSP.

### Training và model selection

| Setting | Giá trị |
|---|---|
| Device | CPU float32 |
| Seed | 0, Torch weights và DataLoader generator |
| Optimizer | Adam, learning rate `1e-3`, không scheduler/weight decay |
| Batch | 256 frames, shuffle train, không drop last batch |
| Threads | 4 Torch CPU threads trong training context |
| Epoch budget | Smoke 1; pilot tối đa 10 |
| Early stopping | 3 epochs liên tiếp không cải thiện validation MSE |
| Time budget | 900 s, check giữa minibatches/epochs; evaluation cuối epoch có thể thêm thời gian |
| Selection | Lowest validation mask MSE trong các trained epochs hoàn chỉnh |

**Epoch** là một lượt duyệt training frames. Mỗi minibatch thực hiện `zero_grad -> forward -> loss -> backward -> optimizer.step`. `backward()` tính gradients, chưa thay weights; `step()` mới cập nhật weights.

Epoch 0 ghi loss trước training để đối chiếu; không xem untrained initialization là trained checkpoint. Nếu hết time budget trước epoch hoàn chỉnh đầu tiên, run thất bại và không báo có selected model. Nếu hết budget giữa epoch sau, giữ checkpoint tốt nhất của epoch hoàn chỉnh trước đó.

Train/validation losses báo cáo là **mean MSE từng recording rồi mean recordings**. Cột `online_train_mask_mse` riêng là loss trong lúc weights đang cập nhật, không dùng chọn checkpoint. Cả 210/45 clips hiện cùng độ dài; recording aggregation vẫn được chỉ rõ cho dữ liệu khác độ dài về sau.

`training_runtime` dùng Torch fork RNG, deterministic algorithms và thread setting rồi trả lại trạng thái caller. NumPy/Python random không dùng trong feature extraction nên không đổi global state đó. Seed/deterministic settings không bảo đảm bitwise equality giữa mọi platform/version, theo [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html).

## 4. Implementation — modules, commands và artifacts

| File | Trách nhiệm |
|---|---|
| [config.py](../src/speech_enhancement/ml/config.py) | Feature/model/training config, validate và serialize conventions |
| [features.py](../src/speech_enhancement/ml/features.py) | Log features, IRM, train-only normalization, bounded context windows |
| [dataset.py](../src/speech_enhancement/ml/dataset.py) | M5 manifest checks, load train/validation, FrameDataset |
| [model.py](../src/speech_enhancement/ml/model.py) | TinyMaskMLP, float32 CPU/shape validation |
| [training.py](../src/speech_enhancement/ml/training.py) | Fresh training, budget, macro losses, validation selection và provenance |
| [checkpoint.py](../src/speech_enhancement/ml/checkpoint.py) | Immutable weights + JSON checkpoint, strict reload |
| [methods/neural.py](../src/speech_enhancement/methods/neural.py) | Waveform adapter, chunked forward, shared iSTFT |
| [Training CLI](../examples/m6_train.py) / [Inference CLI](../examples/m6_denoise.py) | Explicit paths/config, new outputs/no overwrite |
| [Smoke config](../configs/m6_smoke.json) / [pilot config](../configs/m6_pilot.json) | Hyperparameters đã dùng |

Dependency flow: `ml -> core/audio/shared STFT/data manifests/NumPy/PyTorch`; `methods.neural -> waveform core/shared STFT/features`, checkpoint/PyTorch load khi tạo instance. Core/DSP/GUI không import ML. Package `ml.__init__` nhẹ; registry vẫn chỉ có hai DSP methods đến M7. Missing optional Torch không phá core/catalog; đã kiểm tra bằng subprocess chặn import Torch.

```text
M5 train/validation manifests (giữ nguyên split)
  -> paired WAV integrity -> shared STFT
  -> noisy log features + clean/noise IRM targets
  -> fit normalizer(train only) -> frame Dataset/DataLoader
  -> MLP -> mask MSE -> gradients -> Adam
  -> validation macro MSE -> immutable checkpoint

Noisy waveform + checkpoint
  -> shared STFT -> saved feature normalization -> bounded context batches
  -> predicted mask * noisy complex STFT -> shared iSTFT -> EnhancementResult
```

### Environment

Đã resolver/install/import-test **PyTorch 2.15.0+cpu**, CPython 3.12.16/Linux x86-64/glibc 2.43, NumPy 2.5.5. Wheel CPU từ [official PyTorch index](https://download.pytorch.org/whl/cpu/torch/), không CUDA/ROCm/Triton/torchvision/torchaudio. Không dùng STFT implementation thứ hai của torchaudio/Torch.

Thêm 8 packages: torch, filelock 4.2.4, sympy 1.14.0, networkx 3.7, Jinja2 3.1.6, fsspec 2026.9.0, mpmath 1.3.0, MarkupSafe 3.0.3. Existing typing-extensions/setuptools đáp ứng dependencies. Các versions trước đó giữ nguyên; editable project metadata được cập nhật cho ML extra.

[ML Linux CPU lock](../requirements-ml-linux-64.txt) có eight pins/SHA-256. Hai wheel Jinja2/MarkupSafe thiếu hashes trong pip report: đã download riêng hai wheel nhỏ, hash trực tiếp và đối chiếu package payload với files đã cài trước khi ghi lock. Core Conda spec/GUI overlay tách riêng, không sửa Python hệ thống/Conda base.

Sau khi tạo đúng core Conda env, Linux x86-64/CPython 3.12 phù hợp:

```bash
python -m pip install --no-user --require-hashes -r requirements-ml-linux-64.txt
python -m pip install --no-user --no-deps --no-build-isolation -e .
```

Đây là overlay trên core env, không phải lock đầy đủ cho mọi platform. Nền tảng khác cần resolver/runtime checks và wheel CPU tương ứng. Môi trường hoàn chỉnh chưa được dựng lại trên máy khác.

### Commands đã chạy trên máy này

```bash
python -B examples/m6_train.py --dataset-root data/m5/2026-12-11-smoke --config configs/m6_smoke.json --output-dir artifacts/m6/2026-12-11-smoke
python -B examples/m6_train.py --dataset-root data/m5/2026-12-11-pilot --config configs/m6_pilot.json --output-dir artifacts/m6/2026-12-11-pilot
```

Hai thư mục trên đã tồn tại: muốn chạy lại phải chọn `--output-dir` mới hoặc bỏ tham số đó để tạo run unique. Không dùng smoke checkpoint để khởi tạo pilot.

Pilot selected checkpoint:

```text
artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002/
  weights.pt
  metadata.json
```

Weights SHA-256: `3d218f8b35b1c9a0f04aa20b2de75fa5fb567067e26e46aa2daa086e4beab13b`.

Metadata có STFT/full feature/context/target/loss conventions, mean/std/fit IDs, architecture, epoch/validation loss, M5 dataset/manifest hashes, unresolved provenance limitations, seed/runtime/code/ML-lock hashes. Load dùng strict `state_dict`, `weights_only=True`, `map_location='cpu'` và kiểm tra hash/finite tensors/config dimensions. Theo [PyTorch model serialization guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models), state_dict lưu parameters; checkpoint này phục vụ inference, **không lưu optimizer state để resume training**.

Inference demo thực tế trên một **validation noisy WAV**, không truyền clean/noise target:

```bash
python -B examples/m6_denoise.py --checkpoint artifacts/m6/2026-12-11-pilot/checkpoint-epoch-002 --input data/m5/2026-12-11-pilot/pairs/validation/validation-000000_noisy.wav --output artifacts/m6/2026-12-11-pilot/validation-000000_enhanced.wav
```

Output WAV FLOAT và JSON sidecar đều không overwrite. CLI preprocess input về checkpoint sample rate tường minh; adapter API yêu cầu rate đã khớp. Adapter không peak normalize output; spectral attenuation không bảo đảm mọi sample peak nhỏ hơn noisy input. Không có shared timing/Evaluation code trong adapter.

## 5. Verification — actual execution

Environment smoke đã chạy NumPy↔Tensor bridge, model forward `(4,1285)->(4,257)`, finite gradients, Adam update, state_dict save/load và prediction equality. `pip check` không báo broken requirements. Sandbox DNS ban đầu và elevated source read-timeouts được xử lý bằng retry; không xem network failures là bằng chứng wheel không compatible.

Targeted suite M6: **40 passed in 8.19s**, warnings thành errors. Tests có hand-calculated targets/context/normalization, phase-cancellation limitation, train-only fit/no test WAV opens, valid gradients và optimizer update riêng biệt, simple-batch overfit, deterministic two-run synthetic training, budget failure, injected-loss early-stop logic, checkpoint corruption, CLI/no-overwrite, missing Torch import và neural waveform cases (silence/short/odd lengths/chunking/recording independence). Losses giả trong early-stop unit test không phải experimental results.

Smoke thật: 12 train/3 validation recordings, 1 epoch. Validation mask MSE **0.153597 -> 0.129438**. Pilot thật: 210 train/45 validation, fresh seed=0 initialization:

| Epoch | Train mask MSE | Validation mask MSE |
|---|---:|---:|
| 0 — trước training | 0.153179 | 0.156888 |
| 1 | 0.063530 | 0.128133 |
| **2 — selected** | **0.056537** | **0.123924** |
| 3 | 0.052625 | 0.125176 |
| 4 | 0.051013 | 0.146160 |
| 5 — early stop | 0.048671 | 0.133520 |

Best validation MSE nguyên precision **0.12392397162674654**, reload checkpoint cho cùng giá trị. Training wall time được ghi **12.311753699 s** cho pilot, gồm baseline/epoch train+validation/checkpointing, **không gồm WAV/STFT/normalization preparation**. Đây không phải enhancement processing time hoặc cam kết tốc độ trên máy khác. Smoke phần tương ứng 0.262977383 s.

Loss curve được tạo từ `run.json`/history bằng Matplotlib Agg và đã xem trực tiếp tại `artifacts/m6/2026-12-11-pilot/loss_curve.png`. [Snapshot run/history](../manifests/m6_pilot/) là metadata có thể bàn giao; WAV/weights/figures vẫn ở local ignored artifacts. Các con số trên là mask fitting/validation, chưa là denoising quality benchmark.

**Một full regression cuối mốc: 360 passed in 54.64s**, gồm 320 cases M1–M5 và 40 cases M6. Command thực tế:

```bash
env QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MPLCONFIGDIR=/tmp/speech-enhancement-m6-tests PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error /home/anh-kiet-nguyen/anaconda3/envs/speech-enhancement/bin/python -B -m pytest -q -W error
```

Đối chiếu sau training: 35 baseline source/manifest/lock hashes không đổi; 32 existing Python distribution versions không đổi, thêm đúng 8 ML packages; 109 Conda packages/builds khớp core lock. M5 smoke/pilot có tổng 1.314 WAV file hashes được đọc lại và khớp manifests; kiểm tra integrity này không tính test features/scores. Pilot implementation hashes và snapshot run/history khớp artifacts/source. Sau full run chỉ chỉnh docs/metadata README, không sửa source/tests.

Inference readback thực tế: 64.000 samples/16 kHz/mono/FLOAT, finite và bitwise equal với adapter output trong runtime này. Selected weights có 859.669 bytes; normalization fit IDs đúng 210 train cases, không giao validation IDs. Final static checks: AST 61 Python files, 12 Markdown files/133 local links/anchors, 8 Python doc snippets và JSON/TOML hợp lệ; 8 ML hash pins và run implementation/lock hashes khớp. `pip --no-cache-dir check` pass; Git ignore weights/ZIP, chưa commit/push.

M6 chưa test listening, SNR improvement/STOI/PESQ/latency hoặc neural GUI. Giới hạn dataset M5 (filename identities chưa verified, chỉ hai noise sources mỗi tập, per-file source/license mapping thiếu) tiếp tục áp dụng, được giữ trong checkpoint provenance.

## 6. Key takeaways — đọc kết quả đúng

Train loss giảm tới epoch 5, nhưng validation tốt nhất ở epoch 2. Vì vậy lấy “epoch cuối” hoặc “train loss nhỏ nhất” sẽ chọn checkpoint khác policy đã chốt. Chênh lệch này phù hợp với lo ngại overfitting/generalization trên pilot nhỏ; riêng các losses chưa xác định được nguyên nhân hoặc chất lượng âm thanh ngoài dữ liệu này.

Mask prediction loss giảm không bảo đảm waveform SNR hoặc cảm nhận nghe tốt hơn. Target có giả định representation/phase, MSE cân đều mọi frequency bins và dataset noise rất ít. Chưa có kết luận ML tốt hơn Spectral Subtraction/Wiener.

Thành viên 2 có thể khởi tạo `NeuralSpectralMaskDenoiser(checkpoint_dir)` rồi truyền instance vào cùng runner tương lai; không cần sửa metric logic theo method. Neural dùng `noise_reference=None`; clean reference chỉ ở Evaluation. Trước benchmark cần chốt/freeze final test protocol và kiểm tra provenance/checkpoint/config như hai DSP methods.

## 7. Knowledge check

1. Với 5 context frames và 257 frequency bins, vì sao input là 1285 giá trị nhưng output chỉ có 257 giá trị?
2. Sau `loss.backward()`, weights đã thay đổi chưa? Phép gọi nào thực hiện cập nhật đó?
3. Vì sao chọn epoch 2 dù epoch 5 có train loss nhỏ hơn? Vì sao kết quả này chưa chứng minh speech nghe tốt hơn DSP?

## 8. Next step

Review M6 trước M7. M7 thêm neural registry/checkpoint controls vào GUI; full Evaluation/benchmark ghép khi thành viên 2 bàn giao theo quyết định hiện tại. Không tự triển khai M7 hoặc chỉnh các DSP/GUI methods trong M6.

Cập nhật sau approval riêng: [phần GUI M7 đã triển khai](m7_neural_gui.md), dùng nguyên checkpoint/model M6. Các kết quả training ở trên là ledger M6; full benchmark/quality comparison vẫn chưa có.
