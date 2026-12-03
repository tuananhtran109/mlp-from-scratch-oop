"""Kiểm thử đơn vị cho ModelController (bao gồm các ca sử dụng UC1–UC4)."""

import logging
from pathlib import Path

import numpy as np
import pytest

from digitapp.config.app_config import AppConfig
from digitapp.controllers import ModelController
from nnlib.exceptions import (
    InvalidConfigError,
    ModelFileError,
    ShapeMismatchError,
    StateError,
)
from nnlib.gradcheck import GradientChecker
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Layer, Sequential
from nnlib.losses import MSELoss
from nnlib.models import IModelRepository
from nnlib.tensor import Parameter, Tensor


class _SpyRepository(IModelRepository):
    """Repository giả dùng kiểm chứng Dependency Injection cho IModelRepository."""

    def __init__(self) -> None:
        self.saved: list[tuple[Layer, str]] = []
        self.loaded: list[str] = []

    def save(self, model: Layer, path: str) -> None:
        self.saved.append((model, path))

    def load(self, path: str) -> Layer:
        self.loaded.append(path)
        return Sequential([Dense(2, 2)])


class _WrongGradLayer(Layer):
    """Layer giả trả gradient sai để kiểm chứng UC3 phát hiện lỗi."""

    def __init__(self) -> None:
        super().__init__(name="WrongGrad")
        self.weight = Parameter(
            np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float64),
            name="weight",
            dtype=np.float64,
        )
        self._cache_x: Tensor | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, x: Tensor) -> Tensor:
        self._cache_x = x.copy()
        return Tensor(x.data @ self.weight.data, dtype=np.float64)

    def backward(self, grad_out: Tensor) -> Tensor:
        cache_x = self._require_cache(self._cache_x)
        self.weight.grad += -(cache_x.data.T @ grad_out.data)
        return Tensor(-(grad_out.data @ self.weight.data.T), dtype=np.float64)


def test_uc1_uc2_build_model_and_forward_preserves_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """UC1 & UC2: Dựng mô hình từ AppConfig/JSON và forward bảo toàn train mode."""
    caplog.set_level(logging.INFO)
    controller = ModelController()

    # Dựng từ AppConfig đã load, dict và đường dẫn config/config.json
    cfg = AppConfig()
    cfg.load()
    model_from_app = controller.build_model(cfg, name="mnist_from_cfg")
    model_from_path = controller.build_model("config/config.json")
    assert isinstance(model_from_app, Sequential)
    assert model_from_app.name == "mnist_from_cfg"
    assert len(model_from_app) == 7
    assert len(model_from_path) == 7

    # UC2: model ở train() nhưng forward(eval_mode=True) chạy tất định và giữ train()
    assert model_from_app.training is True
    x_np = np.random.default_rng(42).normal(size=(4, 784)).astype(np.float32)
    out1 = controller.forward(model_from_app, x_np)
    out2 = controller.forward(model_from_app, Tensor(x_np))

    assert out1.shape == (4, 10)
    assert out1.dtype == np.float32
    assert np.allclose(np.sum(out1.data, axis=1), 1.0, atol=1e-6)
    assert np.array_equal(out1.data, out2.data)
    assert model_from_app.training is True
    assert any("UC1 build_model thành công" in r.message for r in caplog.records)

    # Nếu forward lỗi shape, chế độ train() ban đầu vẫn được khôi phục
    with pytest.raises(ShapeMismatchError):
        controller.forward(model_from_app, np.ones((4, 10), dtype=np.float32))
    assert model_from_app.training is True


def test_uc3_check_gradients_report_and_failure_detection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """UC3: Trả về báo cáo sai số từng tham số, bảo toàn mode và phát hiện lỗi."""
    caplog.set_level(logging.INFO)
    controller = ModelController(
        grad_checker=GradientChecker(epsilon=1e-5, tolerance=1e-5),
        loss_fn=MSELoss(),
    )

    model = controller.build_model(
        [
            {
                "type": "dense",
                "in_features": 4,
                "out_features": 3,
                "init": "he",
                "dtype": "float64",
            },
            {"type": "relu"},
            {"type": "dropout", "rate": 0.3, "seed": 5},
            {
                "type": "dense",
                "in_features": 3,
                "out_features": 2,
                "init": "xavier",
                "dtype": "float64",
            },
        ]
    )
    assert model.training is True

    rng = np.random.default_rng(12)
    x_arr = rng.normal(size=(3, 4)).astype(np.float64)
    x_arr = np.where(np.abs(x_arr) < 0.05, 0.25, x_arr)
    y_arr = rng.normal(size=(3, 2)).astype(np.float64)

    report = controller.check_gradients(model, x_arr, y_arr, check_inputs=True)
    assert report["passed"] is True
    assert report["tolerance"] == 1e-5
    assert set(report["parameter_errors"].keys()) == {
        "0.weights",
        "1.bias",
        "2.weights",
        "3.bias",
    }
    assert report["input_error"] is not None
    assert report["max_error"] < 1e-5
    # Phải khôi phục train() sau khi tạm chuyển eval() cho Dropout
    assert model.training is True

    # Kiểm tra báo cáo không đạt khi gradient giải tích sai
    bad_report = controller.check_gradients(
        _WrongGradLayer(),
        Tensor([[1.0, 2.0]], dtype=np.float64),
        Tensor([[0.5, -1.0]], dtype=np.float64),
    )
    assert bad_report["passed"] is False
    assert bad_report["max_error"] >= 1e-5
    assert any("không đạt" in r.message for r in caplog.records)


def test_uc4_save_and_load_model_with_repository_and_di(tmp_path: Path) -> None:
    """UC4: Lưu và nạp mô hình qua NpzModelRepository và tiêm IModelRepository."""
    repo = NpzModelRepository(base_path=tmp_path)
    controller = ModelController(repository=repo)

    model = controller.build_model(
        [
            {"type": "dense", "in_features": 6, "out_features": 4, "init": "he"},
            {"type": "relu"},
            {"type": "dense", "in_features": 4, "out_features": 2, "init": "xavier"},
            {"type": "softmax"},
        ]
    )
    model.eval()

    controller.save_model(model, "saved/test_mlp")
    assert (tmp_path / "saved" / "test_mlp.json").is_file()
    assert (tmp_path / "saved" / "test_mlp.npz").is_file()

    loaded = controller.load_model("saved/test_mlp")
    x = Tensor(np.random.default_rng(9).normal(size=(3, 6)).astype(np.float32))
    assert np.array_equal(
        controller.forward(loaded, x).data,
        controller.forward(model, x).data,
    )

    # Kiểm chứng giao tiếp qua interface IModelRepository
    spy = _SpyRepository()
    di_controller = ModelController(repository=spy)
    assert di_controller.repository is spy
    di_controller.save_model(model, "fake_path")
    _ = di_controller.load_model("fake_path")
    assert spy.saved == [(model, "fake_path")]
    assert spy.loaded == ["fake_path"]


def test_model_controller_error_logging_and_validation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Controller bắt lỗi cụ thể, ghi log và không nuốt lỗi (re-raise)."""
    caplog.set_level(logging.ERROR)
    controller = ModelController(repository=NpzModelRepository(tmp_path))

    # Sai kiểu phụ thuộc khi khởi tạo
    with pytest.raises(InvalidConfigError):
        ModelController(repository="invalid")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        ModelController(grad_checker="invalid")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        ModelController(loss_fn="invalid")  # type: ignore[arg-type]

    # UC1: AppConfig chưa load -> StateError; cấu hình lệch chiều -> ShapeMismatchError
    with pytest.raises(StateError):
        controller.build_model(AppConfig())
    with pytest.raises(ShapeMismatchError):
        controller.build_model(
            [
                {"type": "dense", "in_features": 4, "out_features": 3},
                {"type": "dense", "in_features": 5, "out_features": 2},
            ]
        )
    with pytest.raises(InvalidConfigError):
        controller.build_model([{"type": "unknown_layer"}])

    # UC2: sai kiểu model hoặc x
    with pytest.raises(InvalidConfigError):
        controller.forward("not_a_layer", np.ones((2, 2)))  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        controller.forward(Dense(2, 2), "not_array")  # type: ignore[arg-type]

    # UC3: từ chối float32 khi gradcheck
    with pytest.raises(InvalidConfigError):
        controller.check_gradients(
            Dense(2, 2, dtype=np.float32),
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
        )

    # UC4: tệp không tồn tại -> ModelFileError; đường dẫn rỗng -> InvalidConfigError
    with pytest.raises(ModelFileError):
        controller.load_model("missing_model")
    with pytest.raises(InvalidConfigError):
        controller.save_model(Sequential([Dense(2, 2)]), "   ")

    # Mọi lỗi đều được ghi nhận qua logging ở mức ERROR
    error_logs = [r.message for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) >= 7
