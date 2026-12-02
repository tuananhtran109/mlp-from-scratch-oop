"""Kiểm thử đơn vị cho lớp Sequential và mẫu Composite (bao gồm T10)."""

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError
from nnlib.initializers import HeInitializer
from nnlib.layers import Dense, Dropout, Layer, ReLU, Sequential, Sigmoid, Tanh
from nnlib.tensor import Tensor


def _relative_error(analytical: np.ndarray, numerical: np.ndarray) -> float:
    """Tính sai số tương đối cực đại theo chuẩn gradient check."""
    diff = np.abs(analytical - numerical)
    denom = np.maximum(np.abs(analytical) + np.abs(numerical), 1e-12)
    return float(np.max(diff / denom))


def test_t10_sequential_and_nested_sequential_forward_backward_params() -> None:
    """T10: Sequential và Sequential lồng nhau forward/backward đúng, đủ parameters."""
    d1 = Dense(2, 3, weight_initializer=HeInitializer(seed=1), dtype=np.float64)
    r1 = ReLU()
    d2 = Dense(3, 4, weight_initializer=HeInitializer(seed=2), dtype=np.float64)
    t1 = Tanh()
    d3 = Dense(4, 2, weight_initializer=HeInitializer(seed=3), dtype=np.float64)
    s1 = Sigmoid()

    inner = Sequential([d2, t1], name="inner_block")
    model = Sequential([d1, r1, inner, d3, s1], name="outer_net")

    assert isinstance(model, Layer)
    assert len(model) == 5
    assert model[2] is inner
    assert list(model) == [d1, r1, inner, d3, s1]

    # parameters() gom đủ 6 Parameter đúng thứ tự từ ngoài vào trong
    expected_params = [
        d1.weights,
        d1.bias,
        d2.weights,
        d2.bias,
        d3.weights,
        d3.bias,
    ]
    actual_params = model.parameters()
    assert len(actual_params) == 6
    assert all(a is b for a, b in zip(actual_params, expected_params, strict=True))

    rng = np.random.default_rng(42)
    x_arr = rng.normal(0.0, 1.0, size=(3, 2)).astype(np.float64)
    x_arr = np.where(np.abs(x_arr) < 0.05, 0.25, x_arr)
    u_arr = rng.normal(0.0, 1.0, size=(3, 2)).astype(np.float64)

    # Đối chiếu đầu ra forward với tính từng lớp thủ công
    out = model.forward(Tensor(x_arr, dtype=np.float64))
    manual = s1.forward(
        d3.forward(t1.forward(d2.forward(r1.forward(d1.forward(Tensor(x_arr))))))
    )
    assert np.allclose(out.data, manual.data)

    # Đặt lại grad trước khi chạy backward cho chuỗi Sequential lồng nhau
    for p in actual_params:
        p.zero_grad()

    _ = model.forward(Tensor(x_arr, dtype=np.float64))
    grad_x_ana = model.backward(Tensor(u_arr, dtype=np.float64)).data.copy()
    grads_ana = [p.grad.copy() for p in actual_params]

    # Kiểm chứng đạo hàm bằng sai phân trung tâm trên cả tham số và đầu vào
    eps = 1e-5

    def scalar_loss() -> float:
        y = model.forward(Tensor(x_arr, dtype=np.float64)).data
        return float(np.sum(y * u_arr))

    for param, g_ana in zip(actual_params, grads_ana, strict=True):
        g_num = np.zeros_like(param.data)
        for idx in np.ndindex(param.shape):
            orig = float(param.data[idx])
            param.data[idx] = orig + eps
            lp = scalar_loss()
            param.data[idx] = orig - eps
            ln = scalar_loss()
            param.data[idx] = orig
            g_num[idx] = (lp - ln) / (2.0 * eps)
        assert _relative_error(g_ana, g_num) < 1e-5

    grad_x_num = np.zeros_like(x_arr)
    for idx in np.ndindex(x_arr.shape):
        orig = float(x_arr[idx])
        x_arr[idx] = orig + eps
        lp = scalar_loss()
        x_arr[idx] = orig - eps
        ln = scalar_loss()
        x_arr[idx] = orig
        grad_x_num[idx] = (lp - ln) / (2.0 * eps)
    assert _relative_error(grad_x_ana, grad_x_num) < 1e-5


def test_sequential_train_eval_and_nested_state_dict_atomic() -> None:
    """Sequential lan truyền train/eval, tạo prefix state_dict và nạp an toàn."""
    d_outer = Dense(3, 3, weight_initializer=HeInitializer(seed=10))
    drop_inner = Dropout(rate=0.5, seed=7)
    d_inner = Dense(3, 2, weight_initializer=HeInitializer(seed=20))
    inner = Sequential([drop_inner, d_inner])
    net = Sequential([d_outer, ReLU(), inner])

    # Ban đầu ở train; chuyển eval phải lan xuống mọi lớp con và lớp thêm sau
    assert net.training is True
    assert drop_inner.training is True
    net.eval()
    assert net.training is False
    assert inner.training is False
    assert drop_inner.training is False

    late_dropout = Dropout(rate=0.5, seed=9)
    assert late_dropout.training is True
    net.add(late_dropout)
    assert late_dropout.training is False

    x = Tensor(np.ones((4, 3), dtype=np.float32))
    assert np.allclose(net.forward(x).data, net.forward(x).data)

    net.train()
    assert net.training is True
    assert inner.training is True
    assert drop_inner.training is True
    assert late_dropout.training is True

    # state_dict dùng tiền tố vị trí phân cấp, không đụng khóa giữa các Dense
    state = net.state_dict()
    assert set(state.keys()) == {
        "0.weights",
        "0.bias",
        "2.1.weights",
        "2.1.bias",
    }

    # Nạp dở dang (lỗi shape ở lớp sâu bên trong) không được làm hỏng lớp đầu
    orig_w0 = d_outer.weights.data.copy()
    bad_state = {
        "0.weights": np.full_like(d_outer.weights.data, 7.0),
        "0.bias": np.full_like(d_outer.bias.data, 1.0),
        "2.1.weights": np.zeros((99, 99), dtype=np.float32),
        "2.1.bias": d_inner.bias.data.copy(),
    }
    with pytest.raises(ShapeMismatchError):
        net.load_state_dict(bad_state)
    assert np.array_equal(d_outer.weights.data, orig_w0)

    # Nạp state_dict hợp lệ cập nhật đủ mọi trọng số
    good_state = {
        "0.weights": np.full_like(d_outer.weights.data, 0.25),
        "0.bias": np.full_like(d_outer.bias.data, 0.5),
        "2.1.weights": np.full_like(d_inner.weights.data, -0.75),
        "2.1.bias": np.full_like(d_inner.bias.data, 1.25),
    }
    net.load_state_dict(good_state)
    assert np.allclose(d_outer.weights.data, 0.25)
    assert np.allclose(d_inner.weights.data, -0.75)


def test_sequential_validation_r2_and_cycle_guards() -> None:
    """Kiểm tra R2 (StateError), Sequential rỗng, sai kiểu và chặn chu trình."""
    empty = Sequential()
    with pytest.raises(StateError):
        empty.forward(Tensor([[1.0, 2.0]]))
    with pytest.raises(StateError):
        empty.backward(Tensor([[1.0, 2.0]]))

    seq = Sequential([Dense(2, 3), ReLU()])
    with pytest.raises(StateError):
        seq.backward(Tensor([[1.0, 2.0, 3.0]]))

    # Nếu forward lỗi giữa chừng hoặc mới add thêm lớp, backward không được chạy
    _ = seq.forward(Tensor([[1.0, 2.0]]))
    with pytest.raises(ShapeMismatchError):
        seq.forward(Tensor([[1.0, 2.0, 3.0, 4.0]]))
    with pytest.raises(StateError):
        seq.backward(Tensor([[1.0, 2.0, 3.0]]))

    _ = seq.forward(Tensor([[1.0, 2.0]]))
    seq.add(Sigmoid())
    with pytest.raises(StateError):
        seq.backward(Tensor([[1.0, 2.0, 3.0]]))

    # Chặn tham số không phải Layer hoặc thêm chính nó / tạo chu trình
    with pytest.raises(InvalidConfigError):
        Sequential("not_layers")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        Sequential([123])  # type: ignore[list-item]
    with pytest.raises(InvalidConfigError):
        seq.add(seq)

    wrapper = Sequential([seq])
    with pytest.raises(InvalidConfigError):
        seq.add(wrapper)

    with pytest.raises(InvalidConfigError):
        seq.load_state_dict(["not", "a", "mapping"])  # type: ignore[arg-type]
