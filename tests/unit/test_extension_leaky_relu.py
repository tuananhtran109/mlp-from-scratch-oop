"""Kiểm thử bài mở rộng Factory: thêm LeakyReLU không sửa mã nguồn cũ."""

from pathlib import Path

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError
from nnlib.gradcheck import GradientChecker
from nnlib.io import NpzModelRepository
from nnlib.layers import LayerFactory, Sequential
from nnlib.layers.leaky_relu import LeakyReLU
from nnlib.losses import MSELoss
from nnlib.models import ModelBuilder
from nnlib.tensor import Tensor


def test_leaky_relu_forward_backward_and_gradcheck() -> None:
    """LeakyReLU tính đúng cả nhánh dương/âm, giữ dtype và đạt gradient check."""
    layer = LeakyReLU(alpha=0.1)
    assert layer.alpha == 0.1
    assert layer.parameters() == []

    raw_x = np.array([[-2.0, 0.0, 3.0], [-1.5, 2.5, -0.5]], dtype=np.float32)
    y = layer.forward(Tensor(raw_x))
    assert y.dtype == np.float32
    assert np.allclose(y.data, [[-0.2, 0.0, 3.0], [-0.15, 2.5, -0.05]])

    # Sửa mảng gốc sau forward không ảnh hưởng backward
    raw_x[:] = 999.0
    grad_out = Tensor([[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]], dtype=np.float64)
    grad_in = layer.backward(grad_out)
    assert grad_in.dtype == np.float32
    assert np.allclose(grad_in.data, [[0.1, 0.2, 3.0], [-0.4, 5.0, 0.6]])

    # Gradient check bằng GradientChecker trên float64
    rng = np.random.default_rng(99)
    x_arr = rng.normal(0.0, 1.0, size=(4, 5)).astype(np.float64)
    x_arr = np.where(np.abs(x_arr) < 0.05, 0.25, x_arr)
    y_reg = Tensor(rng.normal(0.0, 1.0, size=(4, 5)).astype(np.float64))

    checker = GradientChecker(epsilon=1e-5, tolerance=1e-5)
    err = checker.check_input(
        LeakyReLU(alpha=0.2), MSELoss(), Tensor(x_arr, dtype=np.float64), y_reg
    )
    assert checker.is_valid(err)


def test_leaky_relu_works_in_factory_builder_and_repository(tmp_path: Path) -> None:
    """Dùng ngay leaky_relu trong config, ModelBuilder và NpzModelRepository."""
    assert "leaky_relu" in LayerFactory.available_types()

    created = LayerFactory.create("leaky_relu", alpha=0.05)
    assert isinstance(created, LeakyReLU)
    assert created.alpha == 0.05

    model = ModelBuilder.from_config(
        [
            {
                "type": "dense",
                "in_features": 4,
                "out_features": 6,
                "init": "he",
                "seed": 1,
            },
            {"type": "leaky_relu", "alpha": 0.15},
            {
                "type": "dense",
                "in_features": 6,
                "out_features": 2,
                "init": "xavier",
                "seed": 2,
            },
            {"type": "softmax"},
        ],
        name="leaky_mlp",
    )
    assert isinstance(model, Sequential)
    assert isinstance(model[1], LeakyReLU)
    assert model[1].alpha == 0.15

    repo = NpzModelRepository(tmp_path)
    repo.save(model, "leaky_mlp")
    loaded = repo.load("leaky_mlp")
    assert isinstance(loaded, Sequential)
    assert isinstance(loaded[1], LeakyReLU)
    assert loaded[1].alpha == 0.15

    x = Tensor(np.array([[-1.0, 2.0, -0.5, 0.5]], dtype=np.float32))
    assert np.array_equal(loaded.forward(x).data, model.forward(x).data)


def test_leaky_relu_validation_and_state_errors() -> None:
    """Kiểm tra R2 (StateError), sai shape backward và cấu hình alpha sai."""
    layer = LeakyReLU()
    with pytest.raises(StateError):
        layer.backward(Tensor([[1.0, 2.0]]))

    _ = layer.forward(Tensor([[1.0, -1.0]], dtype=np.float32))
    with pytest.raises(ShapeMismatchError):
        layer.backward(Tensor([[1.0, 2.0, 3.0]], dtype=np.float32))

    assert LeakyReLU(alpha=np.float32(0.05)).alpha > 0.0
    for bad_alpha in (
        -0.01,
        1.0,
        1.5,
        float("nan"),
        float("inf"),
        True,
        np.bool_(True),
        "0.1",
    ):
        with pytest.raises(InvalidConfigError):
            LeakyReLU(alpha=bad_alpha)  # type: ignore[arg-type]
