"""Kiểm thử bài mở rộng Strategy: thêm RMSprop không sửa mã nguồn cũ."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.initializers import HeInitializer, XavierInitializer
from nnlib.layers import Dense, ReLU, Sequential, Sigmoid
from nnlib.losses import MSELoss
from nnlib.optim.factory import OptimizerFactory
from nnlib.optim.rmsprop import RMSprop
from nnlib.tensor import Parameter
from nnlib.training import Trainer


def test_rmsprop_step_matches_hand_calculation_two_steps() -> None:
    """RMSprop.step khớp phép tính tay 2 bước trên float64 và hỗ trợ zero_grad."""
    opt = RMSprop(lr=0.1, rho=0.9, eps=1e-8)
    assert opt.lr == pytest.approx(0.1)
    assert opt.rho == pytest.approx(0.9)
    assert opt.eps == pytest.approx(1e-8)

    param = Parameter(np.array([2.0, -3.0], dtype=np.float64), name="w")

    # Bước 1: g1 = [1.0, -2.0], s0 = [0.0, 0.0]
    # s1 = [0.1 * 1^2, 0.1 * (-2)^2] = [0.1, 0.4]
    # theta1 = [2.0 - 0.1 * 1.0 / (sqrt(0.1) + 1e-8),
    #           -3.0 - 0.1 * (-2.0) / (sqrt(0.4) + 1e-8)]
    param.grad = np.array([1.0, -2.0], dtype=np.float64)
    opt.step([param])

    s1_0 = 0.1
    s1_1 = 0.4
    expected_1 = np.array(
        [
            2.0 - 0.1 * 1.0 / (math.sqrt(s1_0) + 1e-8),
            -3.0 - 0.1 * (-2.0) / (math.sqrt(s1_1) + 1e-8),
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(opt.sq_avg[0], [s1_0, s1_1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(param.data, expected_1, rtol=0.0, atol=1e-6)

    opt.zero_grad([param])
    np.testing.assert_array_equal(param.grad, np.zeros(2, dtype=np.float64))

    # Bước 2: g2 = [0.5, 1.5]
    # s2 = [0.9 * 0.1 + 0.1 * 0.25, 0.9 * 0.4 + 0.1 * 2.25] = [0.115, 0.585]
    # theta2 = theta1 - 0.1 * g2 / (sqrt(s2) + 1e-8)
    param.grad = np.array([0.5, 1.5], dtype=np.float64)
    opt.step([param])

    s2_0 = 0.9 * s1_0 + 0.1 * (0.5**2)
    s2_1 = 0.9 * s1_1 + 0.1 * (1.5**2)
    expected_2 = expected_1 - np.array(
        [
            0.1 * 0.5 / (math.sqrt(s2_0) + 1e-8),
            0.1 * 1.5 / (math.sqrt(s2_1) + 1e-8),
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(opt.sq_avg[0], [s2_0, s2_1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(param.data, expected_2, rtol=0.0, atol=1e-6)


def test_rmsprop_preserves_state_dtype_and_validates_mismatches() -> None:
    """State _sq_avg giữ cùng dtype với param và phát hiện lệch shape/dtype."""
    opt_empty = RMSprop()
    opt_empty.step([])
    assert opt_empty.sq_avg == {}

    opt32 = RMSprop(lr=0.01)
    p32 = Parameter(np.array([[1.0, -1.0]], dtype=np.float32), name="w32")
    p32.grad = np.array([[0.2, -0.4]], dtype=np.float32)
    opt32.step([p32])
    assert p32.data.dtype == np.float32
    assert opt32.sq_avg[0].dtype == np.float32

    opt64 = RMSprop(lr=0.01)
    p64 = Parameter(np.array([[1.0, -1.0]], dtype=np.float64), name="w64")
    p64.grad = np.array([[0.2, -0.4]], dtype=np.float64)
    opt64.step([p64])
    assert p64.data.dtype == np.float64
    assert opt64.sq_avg[0].dtype == np.float64

    wrong_shape = Parameter(np.ones((2, 2), dtype=np.float32), name="bad_shape")
    wrong_shape.grad = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ShapeMismatchError):
        opt32.step([wrong_shape])

    wrong_dtype = Parameter(np.ones((1, 2), dtype=np.float64), name="bad_dtype")
    wrong_dtype.grad = np.ones((1, 2), dtype=np.float64)
    with pytest.raises(InvalidConfigError):
        opt32.step([wrong_dtype])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0.0},
        {"lr": -1e-3},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"lr": True},
        {"lr": np.bool_(True)},
        {"rho": -0.01},
        {"rho": 1.0},
        {"rho": 1.2},
        {"rho": float("nan")},
        {"rho": True},
        {"rho": "0.9"},
        {"eps": 0.0},
        {"eps": -1e-8},
        {"eps": float("inf")},
        {"eps": True},
    ],
)
def test_rmsprop_r7_invalid_hyperparameters_raise_error(
    kwargs: dict[str, object],
) -> None:
    """Kiểm tra biên Rule R7 cho lr, rho và eps của RMSprop."""
    with pytest.raises(InvalidConfigError):
        RMSprop(**kwargs)  # type: ignore[arg-type]


def test_rmsprop_factory_registration_and_trainer_xor() -> None:
    """RMSprop tự đăng ký OptimizerFactory và huấn luyện hội tụ bài toán XOR."""
    assert "rmsprop" in OptimizerFactory.available_types()
    assert OptimizerFactory.get_optimizer_class("RMSprop") is RMSprop
    assert OptimizerFactory.get_type_name(RMSprop) == "rmsprop"

    opt = OptimizerFactory.from_config(
        {"name": "rmsprop", "lr": 0.05, "rho": 0.9, "eps": 1e-8}
    )
    assert isinstance(opt, RMSprop)
    assert opt.lr == pytest.approx(0.05)

    model = Sequential(
        [
            Dense(2, 8, weight_initializer=HeInitializer(seed=7)),
            ReLU(),
            Dense(8, 1, weight_initializer=XavierInitializer(seed=8)),
            Sigmoid(),
        ],
        name="xor_rmsprop",
    )
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    trainer = Trainer(model=model, loss_fn=MSELoss(), optimizer=opt)
    history = trainer.fit([(x, y)], epochs=150)

    losses = history.get_metric("train_loss")
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.05
