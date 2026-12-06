"""Kiểm thử bài mở rộng Composite: thêm Flatten và Sequential lồng nhau."""

from pathlib import Path

import numpy as np
import pytest

from nnlib.exceptions import ShapeMismatchError, StateError
from nnlib.gradcheck import GradientChecker
from nnlib.initializers import HeInitializer, XavierInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, LayerFactory, ReLU, Sequential, Softmax
from nnlib.layers.flatten import Flatten
from nnlib.losses import CrossEntropyLoss
from nnlib.models import ModelBuilder
from nnlib.tensor import Tensor


def test_flatten_shapes_and_nested_sequential_gradcheck() -> None:
    """Flatten đổi đúng shape 2D/3D/4D và Sequential lồng nhau đạt gradcheck."""
    flatten = Flatten()
    assert flatten.parameters() == []

    # 2D giữ nguyên shape; 3D (N, 28, 28) -> (N, 784)
    x_2d = Tensor(np.ones((2, 5), dtype=np.float32))
    assert flatten.forward(x_2d).shape == (2, 5)
    assert flatten.backward(Tensor(np.ones((2, 5), dtype=np.float32))).shape == (2, 5)

    x_img = Tensor(np.arange(2 * 28 * 28, dtype=np.float32).reshape(2, 28, 28))
    y_img = flatten.forward(x_img)
    assert y_img.shape == (2, 784)
    assert y_img.dtype == np.float32
    assert (
        flatten.backward(Tensor(np.ones((2, 784), dtype=np.float64))).dtype
        == np.float32
    )

    # Sequential lồng nhau: [Sequential([Flatten]), Sequential([Dense, ReLU]), ...]
    front = Sequential([Flatten()], name="stem")
    hidden = Sequential(
        [
            Dense(12, 6, weight_initializer=HeInitializer(seed=10), dtype=np.float64),
            ReLU(),
        ],
        name="hidden_block",
    )
    head = Dense(6, 3, weight_initializer=XavierInitializer(seed=20), dtype=np.float64)
    model = Sequential([front, hidden, head, Softmax()], name="nested_flatten_net")

    rng = np.random.default_rng(2026)
    x_4d_arr = rng.normal(0.0, 1.0, size=(3, 2, 2, 3)).astype(np.float64)
    x_4d_arr = np.where(np.abs(x_4d_arr) < 0.05, 0.25, x_4d_arr)
    x_4d = Tensor(x_4d_arr, dtype=np.float64)

    y_onehot = np.zeros((3, 3), dtype=np.float64)
    y_onehot[np.arange(3), [0, 2, 1]] = 1.0
    y_true = Tensor(y_onehot, dtype=np.float64)

    probs = model.forward(x_4d)
    assert probs.shape == (3, 3)
    assert np.allclose(np.sum(probs.data, axis=1), 1.0)

    checker = GradientChecker(epsilon=1e-5, tolerance=1e-5)
    param_errs = checker.check_parameters(model, CrossEntropyLoss(), x_4d, y_true)
    assert set(param_errs.keys()) == {"0.weights", "1.bias", "2.weights", "3.bias"}
    assert checker.is_valid(param_errs)
    assert checker.is_valid(
        checker.check_input(model, CrossEntropyLoss(), x_4d, y_true)
    )


def test_flatten_works_with_factory_builder_and_repository(tmp_path: Path) -> None:
    """Dùng Flatten trong ModelBuilder.from_config và lưu/nạp qua NpzModelRepository."""
    assert "flatten" in LayerFactory.available_types()

    model = ModelBuilder.from_config(
        [
            {"type": "flatten"},
            {
                "type": "dense",
                "in_features": 12,
                "out_features": 4,
                "init": "he",
                "seed": 3,
            },
            {"type": "relu"},
            {
                "type": "dense",
                "in_features": 4,
                "out_features": 2,
                "init": "xavier",
                "seed": 4,
            },
            {"type": "softmax"},
        ]
    )

    nested_model = Sequential(
        [Sequential([Flatten()]), Sequential([model[1], model[2], model[3], model[4]])],
        name="nested_saved",
    )
    repo = NpzModelRepository(tmp_path)
    repo.save(nested_model, "nested_flatten")
    loaded = repo.load("nested_flatten")

    x = Tensor(np.random.default_rng(5).normal(size=(2, 3, 4)).astype(np.float32))
    assert np.array_equal(loaded.forward(x).data, nested_model.forward(x).data)


def test_flatten_r2_cache_isolation_and_shape_errors() -> None:
    """Kiểm tra R2 (StateError), độc lập cache và lỗi shape forward/backward."""
    flatten = Flatten()
    with pytest.raises(StateError):
        flatten.backward(Tensor([[1.0, 2.0]]))

    for bad_arr in (
        np.array(1.0, dtype=np.float32),
        np.array([1.0, 2.0], dtype=np.float32),
        np.empty((0, 4), dtype=np.float32),
        np.empty((2, 0, 3), dtype=np.float32),
    ):
        with pytest.raises(ShapeMismatchError):
            flatten.forward(Tensor(bad_arr))

    raw = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    out = flatten.forward(Tensor(raw))
    raw[:] = 99.0
    out.data[:] = -99.0
    assert np.allclose(
        flatten.backward(Tensor([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)).data,
        [[[1.0, 2.0], [3.0, 4.0]]],
    )

    with pytest.raises(ShapeMismatchError):
        flatten.backward(Tensor([[1.0, 2.0]], dtype=np.float32))
