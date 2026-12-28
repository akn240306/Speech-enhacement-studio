"""Small method catalog: metadata + lazy factories, with no Qt or ML imports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.util import find_spec
import math
from numbers import Integral, Real
from pathlib import Path
import re
from typing import Literal

from .core.contracts import Denoiser


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    label: str
    kind: Literal["int", "float", "bool", "enum", "path"]
    default: object
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""
    path_kind: Literal["file", "directory"] = "file"

    def __post_init__(self) -> None:
        if self.kind not in {"int", "float", "bool", "enum", "path"}:
            raise ValueError("Unsupported parameter kind.")
        if not self.key or not self.label:
            raise ValueError("Parameter key and label must not be empty.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("Parameter minimum must not exceed maximum.")
        if self.path_kind not in {"file", "directory"} or (self.kind != "path" and self.path_kind != "file"):
            raise ValueError("path_kind is file/directory metadata for path parameters only.")
        self.validate(self.default)

    def validate(self, value: object) -> object:
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise TypeError(f"{self.key} must be bool.")
            return value
        if self.kind == "enum":
            if not isinstance(value, str) or value not in self.choices:
                raise ValueError(f"{self.key} must be one of {self.choices}.")
            return value
        if self.kind == "path":
            if not isinstance(value, (str, Path)):
                raise TypeError(f"{self.key} must be a path string.")
            return str(value)
        if isinstance(value, bool) or not isinstance(value, Integral if self.kind == "int" else Real):
            raise TypeError(f"{self.key} must be {self.kind}.")
        value = int(value) if self.kind == "int" else float(value)
        if not math.isfinite(value):
            raise ValueError(f"{self.key} must be finite.")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.key} must be >= {self.minimum}.")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.key} must be <= {self.maximum}.")
        return value


@dataclass(frozen=True)
class MethodSpec:
    id: str
    label: str
    factory: Callable[[Mapping[str, object]], Denoiser]
    parameters: tuple[ParameterSpec, ...] = ()
    supports_noise_reference: bool = True
    description: str = ""
    optional_import: str | None = None
    dependency_help: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.id) or not self.label.strip():
            raise ValueError("Method needs a stable lowercase ID and nonempty label.")
        if not callable(self.factory):
            raise TypeError("factory must be callable.")
        keys = [item.key for item in self.parameters]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate parameter keys.")
        if self.optional_import is not None and not re.fullmatch(r"[A-Za-z_]\w*", self.optional_import):
            raise ValueError("optional_import must name a top-level Python module.")

    def unavailable_reason(self) -> str | None:
        """Kiểm tra có module, không import native runtime hoặc load model.

        Có module chưa chứng minh import/runtime compatible; lỗi đó vẫn được
        factory/worker báo khi chạy. DSP không có optional_import nên độc lập.
        """
        if self.optional_import is not None:
            try:
                available = find_spec(self.optional_import) is not None
            except (ImportError, ValueError):
                available = False
            if not available:
                return f"Thiếu dependency tùy chọn '{self.optional_import}' cho {self.label}. {self.dependency_help}".strip()
        return None

    def resolve_parameters(self, parameters: Mapping[str, object] | None = None) -> dict[str, object]:
        provided = {} if parameters is None else dict(parameters)
        known = {item.key for item in self.parameters}
        if set(provided) - known:
            raise ValueError(f"Unknown parameters: {sorted(set(provided) - known)}.")
        return {item.key: item.validate(provided.get(item.key, item.default))
                for item in self.parameters}

    def build(self, parameters: Mapping[str, object] | None = None) -> Denoiser:
        # Factory chỉ được gọi khi chạy method; mở catalog không import algorithms.
        if reason := self.unavailable_reason():
            raise ImportError(reason)
        return self.factory(self.resolve_parameters(parameters))


def _subtraction(parameters: Mapping[str, object]) -> Denoiser:
    from .methods.spectral_subtraction import SpectralSubtractionConfig, SpectralSubtractionDenoiser
    from .noise.estimation import NoiseEstimationConfig
    return SpectralSubtractionDenoiser(SpectralSubtractionConfig(
        alpha=parameters["alpha"], beta=parameters["beta"],
        temporal_smoothing=parameters["temporal_smoothing"],
        noise=NoiseEstimationConfig(parameters["low_energy_fraction"], parameters["min_valid_frames"]),
    ))


def _wiener(parameters: Mapping[str, object]) -> Denoiser:
    from .methods.wiener import WienerConfig, WienerDenoiser
    from .noise.estimation import NoiseEstimationConfig
    return WienerDenoiser(WienerConfig(
        gain_floor=parameters["gain_floor"],
        temporal_smoothing=parameters["temporal_smoothing"],
        noise=NoiseEstimationConfig(parameters["low_energy_fraction"], parameters["min_valid_frames"]),
    ))


def _checkpoint_denoiser(parameters: Mapping[str, object], denoiser_type) -> Denoiser:
    value = str(parameters["checkpoint"]).strip()
    if not value:
        raise ValueError("Hãy chọn thư mục checkpoint chứa weights.pt và metadata.json.")
    checkpoint = Path(value).expanduser()
    if not checkpoint.is_dir():
        raise ValueError("Checkpoint phải là một thư mục chứa weights.pt và metadata.json.")
    missing = [name for name in ("weights.pt", "metadata.json") if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError(f"Thư mục checkpoint thiếu: {', '.join(missing)}.")
    try:
        denoiser = denoiser_type(checkpoint, frame_batch_size=512)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        raise ValueError(f"Không thể tải checkpoint: {error}") from error
    if denoiser.features.stft.sample_rate != 16000:
        raise ValueError("Checkpoint phải dùng 16 kHz để khớp audio preprocessing của Studio.")
    return denoiser


def _neural(parameters: Mapping[str, object]) -> Denoiser:
    from .methods.neural import NeuralSpectralMaskDenoiser

    return _checkpoint_denoiser(parameters, NeuralSpectralMaskDenoiser)


def _neural_complex(parameters: Mapping[str, object]) -> Denoiser:
    from .methods.neural_complex import ComplexNeuralSpectralMaskDenoiser

    return _checkpoint_denoiser(parameters, ComplexNeuralSpectralMaskDenoiser)


def builtin_methods() -> dict[str, MethodSpec]:
    """Return a fresh mapping; add a future Wavelet entry here, not in GUI logic."""
    noise = (
        ParameterSpec("low_energy_fraction", "Tỷ lệ frame ít năng lượng", "float", 0.2, 0.01, 1,
                      help="Automatic mode: phần frame đầy đủ có năng lượng thấp được chọn."),
        ParameterSpec("min_valid_frames", "Số frame đầy đủ tối thiểu", "int", 5, 1, 10000,
                      help="Automatic mode: đây là ngưỡng kỹ thuật, không bảo đảm chất lượng estimate."),
    )
    smoothing = ParameterSpec(
        "temporal_smoothing", "Temporal smoothing (EMA)", "float", 0.0, 0.0, 0.99,
        help="0 tắt EMA. Giá trị lớn làm gain đổi chậm hơn giữa các khung STFT, có thể giảm "
             "musical noise nhưng cũng có thể làm yếu đầu âm tiết hoặc giữ lại nhiễu.",
    )
    methods = (
        MethodSpec("spectral_subtraction", "Spectral Subtraction", _subtraction, (
            ParameterSpec("alpha", "Mức trừ nhiễu α", "float", 1.0, 0, 100),
            ParameterSpec("beta", "Sàn power β", "float", 0.02, 0, 1,
                          help="Phần noisy power tối thiểu giữ lại; amplitude floor là sqrt(β)."),
            smoothing,
            *noise,
        )),
        MethodSpec("wiener", "Wiener", _wiener, (
            ParameterSpec("gain_floor", "Sàn amplitude gain", "float", math.sqrt(0.02), 0, 1,
                          help="Nhân trực tiếp vào magnitude; không phải power floor của M2."),
            smoothing,
            *noise,
        )),
        MethodSpec("neural_spectral_masking", "Neural Spectral Masking", _neural, (
            ParameterSpec("checkpoint", "Thư mục checkpoint", "path", "",
                          help="Chọn thư mục chứa weights.pt và metadata.json, không chọn riêng file weights.",
                          path_kind="directory"),
        ), supports_noise_reference=False,
            description="Dùng mô hình đã huấn luyện. Chọn thư mục checkpoint trước khi chạy; cấu hình model được đọc từ đó.",
            optional_import="torch", dependency_help="Xem hướng dẫn cài ML CPU tại docs/m6_neural_masking.md."),
        MethodSpec("neural_complex_masking", "Complex Neural Spectral Masking", _neural_complex, (
            ParameterSpec("checkpoint", "Thư mục checkpoint", "path", "",
                          help="Chọn thư mục checkpoint của Complex Neural Spectral Masking.",
                          path_kind="directory"),
        ), supports_noise_reference=False,
            description="Dùng checkpoint mặt nạ phức đã huấn luyện để điều chỉnh biên độ và pha.",
            optional_import="torch", dependency_help="Xem hướng dẫn cài ML CPU tại docs/complex_neural_masking.md."),
    )
    return {method.id: method for method in methods}
