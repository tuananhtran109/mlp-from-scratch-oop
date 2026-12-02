"""Kiểm thử đơn vị cho Losses và GradientChecker (bao gồm T08, T09 và M2)."""

import math

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError
from nnlib.gradcheck import GradientChecker
from nnlib.initializers import HeInitializer
from nnlib.layers import Dense, Dropout, Layer, ReLU, Sigmoid, Softmax, Tanh
from nnlib.losses import CrossEntropyLoss, ILossFunction, MSELoss
from nnlib.tensor import Parameter, Tensor


class _TwoLayerNet(Layer):
    """Mạng 2 tầng tối giản dùng kiểm chứng GradientChecker nhiều Parameter."""

    def __init__(self) -> None:
        super().__init__(name="TwoLayerNet")
        self.fc1 = Dense(
            in_features=5,
            out_features=4,
            weight_initializer=HeInitializer(seed=3),
            dtype=np.float64,
        )
        self.act = ReLU()
        self.fc2 = Dense(
            in_features=4,
            out_features=3,
            weight_initializer=HeInitializer(seed=5),
            dtype=np.float64,
        )

    def parameters(self) -> list[Parameter]:
        return [*self.fc1.parameters(), *self.fc2.parameters()]

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2.forward(self.act.forward(self.fc1.forward(x)))

    def backward(self, grad_out: Tensor) -> Tensor:
        return self.fc1.backward(self.act.backward(self.fc2.backward(grad_out)))


class _BrokenGradLayer(Layer):
    """Layer giả cố tình trả về gradient sai để kiểm chứng GradientChecker."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        super().__init__(name="BrokenGradLayer")
        self.weight = Parameter(
            np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float64),
            name="weight",
            dtype=np.float64,
        )
        self._fail_on_call = fail_on_call
        self._call_count = 0
        self._cache_x: Tensor | None = None

    def parameters(self) -> list[Parameter]:
        return [self.weight]

    def forward(self, x: Tensor) -> Tensor:
        self._call_count += 1
        if self._fail_on_call is not None and self._call_count >= self._fail_on_call:
            raise RuntimeError("Lỗi giả lập trong forward.")
        self._cache_x = x.copy()
        return Tensor(x.data @ self.weight.data, dtype=np.float64)

    def backward(self, grad_out: Tensor) -> Tensor:
        cache_x = self._require_cache(self._cache_x)
        # Cố tình đảo dấu gradient để GradientChecker bắt lỗi
        self.weight.grad += -(cache_x.data.T @ grad_out.data)
        return Tensor(-(grad_out.data @ self.weight.data.T), dtype=np.float64)


class _BrokenGradLoss(ILossFunction):
    """Hàm loss giả cố tình trả về gradient sai để kiểm chứng check_loss."""

    def __init__(self) -> None:
        self._cache_shape: tuple[int, ...] | None = None

    def forward(self, y_pred: Tensor, y_true: Tensor) -> float:
        self._cache_shape = y_pred.shape
        diff = y_pred.data - y_true.data
        return float(np.sum(diff * diff) / y_pred.shape[0])

    def backward(self) -> Tensor:
        shape = self._require_cache(self._cache_shape)
        return Tensor(np.zeros(shape, dtype=np.float64))


def test_t08_cross_entropy_hand_value_zero_prob_and_gradcheck() -> None:
    """T08 (R4): Khớp -ln(0.7), p=0 không ra inf/NaN, gradient check < 1e-5."""
    ce = CrossEntropyLoss(eps=1e-12)
    assert isinstance(ce, ILossFunction)
    assert ce.eps == 1e-12

    # Ví dụ tính tay: 1 mẫu với xác suất lớp đúng = 0.7 -> loss = -ln(0.7)
    y_pred = Tensor([[0.2, 0.7, 0.1]], dtype=np.float64)
    y_true = Tensor([[0.0, 1.0, 0.0]], dtype=np.float64)
    loss = ce.forward(y_pred, y_true)
    assert math.isclose(loss, -math.log(0.7), rel_tol=1e-12)

    # p = 0 và p = 1 ở lớp đúng không ra inf hay NaN (R4), và cô lập cache
    raw_p_edge = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    raw_y_edge = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    loss_edge = ce.forward(Tensor(raw_p_edge), Tensor(raw_y_edge))
    raw_p_edge[:] = 0.5
    raw_y_edge[:] = 0.0
    grad_edge = ce.backward()
    assert math.isfinite(loss_edge)
    assert grad_edge.dtype == np.float32
    assert not np.any(np.isnan(grad_edge.data))
    assert not np.any(np.isinf(grad_edge.data))
    expected_grad_edge = np.array(
        [[-1.0 / (2.0 * 1e-12), 0.0, 0.0], [-1.0 / (2.0 * (1.0 - 1e-12)), 0.0, 0.0]],
        dtype=np.float32,
    )
    assert np.allclose(grad_edge.data, expected_grad_edge)

    # Gradient check bằng GradientChecker trên float64
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 1.0, size=(5, 4)).astype(np.float64)
    probs = Softmax().forward(Tensor(logits, dtype=np.float64))
    targets = np.zeros((5, 4), dtype=np.float64)
    targets[np.arange(5), [0, 2, 1, 3, 2]] = 1.0

    checker = GradientChecker(epsilon=1e-5, tolerance=1e-5)
    err = checker.check_loss(ce, probs, Tensor(targets, dtype=np.float64))
    assert checker.is_valid(err)


def test_t09_backward_before_forward_raises_state_error() -> None:
    """T09 (R2): Gọi backward() trước forward() ở mọi Layer và Loss -> StateError."""
    dummy_grad = Tensor([[1.0, 2.0]], dtype=np.float32)
    layers: list[Layer] = [
        Dense(in_features=2, out_features=2),
        ReLU(),
        Sigmoid(),
        Tanh(),
        Softmax(),
        Dropout(rate=0.2, seed=0),
    ]
    for layer in layers:
        with pytest.raises(StateError):
            layer.backward(dummy_grad)

    losses: list[ILossFunction] = [MSELoss(), CrossEntropyLoss()]
    for loss_fn in losses:
        with pytest.raises(StateError):
            loss_fn.backward()


def test_mse_loss_hand_value_cache_isolation_and_gradcheck() -> None:
    """MSELoss khớp công thức tính tay, độc lập cache, giữ dtype và đạt gradcheck."""
    mse = MSELoss()
    raw_p = np.array([[1.0, 3.0], [2.0, -1.0]], dtype=np.float32)
    raw_y = np.array([[0.0, 1.0], [2.0, 1.0]], dtype=np.float32)

    # Hàng 0: ||[1, 2]||^2 = 5; Hàng 1: ||[0, -2]||^2 = 4 -> L = (5 + 4)/2 = 4.5
    loss = mse.forward(Tensor(raw_p), Tensor(raw_y))
    assert math.isclose(loss, 4.5, rel_tol=1e-6)

    # Sửa mảng gốc sau forward không làm sai gradient trong backward
    raw_p[:] = 999.0
    raw_y[:] = -999.0
    grad = mse.backward()
    assert grad.dtype == np.float32
    assert np.allclose(grad.data, [[1.0, 2.0], [0.0, -2.0]])

    # Gradient check trên float64
    rng = np.random.default_rng(7)
    p64 = Tensor(rng.normal(size=(4, 3)).astype(np.float64))
    y64 = Tensor(rng.normal(size=(4, 3)).astype(np.float64))
    checker = GradientChecker()
    assert checker.is_valid(checker.check_loss(mse, p64, y64))


def test_m2_gradient_checker_on_dense_and_all_activations() -> None:
    """M2: GradientChecker xác nhận Dense, ReLU, Sigmoid, Tanh, Softmax < 1e-5."""
    rng = np.random.default_rng(2026)
    checker = GradientChecker(epsilon=1e-5, tolerance=1e-5)
    mse = MSELoss()
    ce = CrossEntropyLoss()

    x_arr = rng.normal(0.0, 1.0, size=(4, 5)).astype(np.float64)
    x_arr = np.where(np.abs(x_arr) < 0.05, 0.25, x_arr)
    x = Tensor(x_arr, dtype=np.float64)
    y_reg = Tensor(rng.normal(0.0, 1.0, size=(4, 5)).astype(np.float64))

    # Kiểm tra tham số và đầu vào của Dense
    dense = Dense(
        in_features=5,
        out_features=3,
        weight_initializer=HeInitializer(seed=11),
        dtype=np.float64,
    )
    y_dense = Tensor(rng.normal(0.0, 1.0, size=(4, 3)).astype(np.float64))
    param_errors = checker.check_parameters(dense, mse, x, y_dense)
    assert set(param_errors.keys()) == {"0.weights", "1.bias"}
    assert checker.is_valid(param_errors)
    assert checker.is_valid(checker.check_input(dense, mse, x, y_dense))

    # Kiểm tra từng hàm kích hoạt với MSELoss / CrossEntropyLoss
    for act in (ReLU(), Sigmoid(), Tanh()):
        assert checker.is_valid(checker.check_input(act, mse, x, y_reg))

    y_onehot = np.zeros((4, 5), dtype=np.float64)
    y_onehot[np.arange(4), [0, 1, 2, 4]] = 1.0
    assert checker.is_valid(
        checker.check_input(Softmax(), ce, x, Tensor(y_onehot, dtype=np.float64))
    )

    # Dropout ở chế độ eval phải vượt qua gradient check tất định
    dropout = Dropout(rate=0.3, seed=42)
    dropout.eval()
    assert checker.is_valid(checker.check_input(dropout, mse, x, y_reg))

    # Mạng 2 tầng: kiểm tra đánh khóa 0..3 và sai số cả đầu vào lẫn tham số
    net = _TwoLayerNet()
    net_errors = checker.check_parameters(net, mse, x, y_dense)
    assert set(net_errors.keys()) == {"0.weights", "1.bias", "2.weights", "3.bias"}
    assert checker.is_valid(net_errors)
    assert checker.is_valid(checker.check_input(net, mse, x, y_dense))


def test_gradient_checker_detects_errors_and_preserves_state() -> None:
    """Kiểm tra phát hiện lỗi gradient, so sánh shape và bảo toàn state."""
    checker = GradientChecker(epsilon=1e-5, tolerance=1e-5)

    # Kiểm tra nhánh False và trường hợp biên của is_valid
    assert not checker.is_valid(1e-5)
    assert not checker.is_valid(float("nan"))
    assert not checker.is_valid(float("inf"))
    assert not checker.is_valid({"0.weights": 1e-8, "1.bias": 2e-5})

    # relative_error: khớp rỗng -> 0, lệch shape -> lỗi, NaN/Inf -> inf
    assert checker.relative_error(np.empty((0, 3)), np.empty((0, 3))) == 0.0
    with pytest.raises(ShapeMismatchError):
        checker.relative_error(np.ones((2, 3)), np.ones((2, 1)))
    with pytest.raises(ShapeMismatchError):
        checker.relative_error(np.empty((0, 3)), np.empty((0, 4)))
    assert math.isinf(
        checker.relative_error(np.array([np.nan, 1.0]), np.array([1.0, 1.0]))
    )

    # Phát hiện gradient giải tích sai ở cả Loss và Layer
    x = Tensor([[1.0, 2.0], [-0.5, 1.5]], dtype=np.float64)
    y = Tensor([[0.5, -1.0], [1.0, 0.0]], dtype=np.float64)
    broken_loss = _BrokenGradLoss()
    assert not checker.is_valid(checker.check_loss(broken_loss, x, y))

    broken_layer = _BrokenGradLayer()
    orig_weight = broken_layer.weight.data.copy()
    existing_grad = np.array([[0.25, -0.5], [1.0, 2.0]], dtype=np.float64)
    broken_layer.weight.grad = existing_grad.copy()

    mse = MSELoss()
    assert not checker.is_valid(checker.check_input(broken_layer, mse, x, y))
    assert np.allclose(broken_layer.weight.grad, existing_grad)

    param_errs = checker.check_parameters(broken_layer, mse, x, y)
    assert not checker.is_valid(param_errs)
    assert np.array_equal(broken_layer.weight.data, orig_weight)
    assert np.allclose(broken_layer.weight.grad, existing_grad)

    # Nếu forward ném lỗi giữa chừng, trọng số và grad gốc vẫn được khôi phục
    failing_layer = _BrokenGradLayer(fail_on_call=3)
    orig_fail_weight = failing_layer.weight.data.copy()
    failing_layer.weight.grad = existing_grad.copy()
    with pytest.raises(RuntimeError):
        checker.check_parameters(failing_layer, mse, x, y)
    assert np.array_equal(failing_layer.weight.data, orig_fail_weight)
    assert np.allclose(failing_layer.weight.grad, existing_grad)


def test_losses_and_gradcheck_validation_errors() -> None:
    """Kiểm tra lỗi cấu hình, lỗi shape và yêu cầu float64 của GradientChecker."""
    with pytest.raises(TypeError):
        ILossFunction()  # type: ignore[abstract]

    bad_eps_values: tuple[object, ...] = (
        0.0,
        -1e-6,
        0.5,
        1.0,
        float("nan"),
        float("inf"),
        True,
        np.bool_(True),
        "1e-7",
    )
    for bad_eps in bad_eps_values:
        with pytest.raises(InvalidConfigError):
            CrossEntropyLoss(eps=bad_eps)  # type: ignore[arg-type]

    # Chấp nhận số thực NumPy cho eps, epsilon, tolerance
    assert CrossEntropyLoss(eps=np.float32(1e-6)).eps > 0.0
    gc_np = GradientChecker(epsilon=np.float64(1e-5), tolerance=np.float64(1e-4))
    assert gc_np.epsilon == 1e-5
    assert gc_np.tolerance == 1e-4

    with pytest.raises(InvalidConfigError):
        GradientChecker(epsilon=0.0)
    with pytest.raises(InvalidConfigError):
        GradientChecker(tolerance=-1e-5)
    with pytest.raises(InvalidConfigError):
        GradientChecker(epsilon=True)
    with pytest.raises(InvalidConfigError):
        GradientChecker(epsilon=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        GradientChecker(tolerance=float("nan"))
    with pytest.raises(InvalidConfigError):
        GradientChecker(tolerance=float("inf"))

    # Sai shape hoặc dtype không phải số thực ở Loss
    with pytest.raises(ShapeMismatchError):
        CrossEntropyLoss().forward(
            Tensor([0.5, 0.5], dtype=np.float32),
            Tensor([1.0, 0.0], dtype=np.float32),
        )
    with pytest.raises(ShapeMismatchError):
        CrossEntropyLoss().forward(
            Tensor(np.ones((2, 2, 3), dtype=np.float32)),
            Tensor(np.ones((2, 2, 3), dtype=np.float32)),
        )
    with pytest.raises(ShapeMismatchError):
        CrossEntropyLoss().forward(
            Tensor(np.empty((2, 0), dtype=np.float32)),
            Tensor(np.empty((2, 0), dtype=np.float32)),
        )
    with pytest.raises(ShapeMismatchError):
        MSELoss().forward(
            Tensor([[1.0, 2.0]], dtype=np.float32),
            Tensor([[1.0, 2.0, 3.0]], dtype=np.float32),
        )
    with pytest.raises(ShapeMismatchError):
        MSELoss().forward(
            Tensor(1.0, dtype=np.float32),
            Tensor(1.0, dtype=np.float32),
        )
    with pytest.raises(ShapeMismatchError):
        MSELoss().forward(
            Tensor(np.empty((0, 3), dtype=np.float32)),
            Tensor(np.empty((0, 3), dtype=np.float32)),
        )
    with pytest.raises(ShapeMismatchError):
        MSELoss().forward(
            Tensor(np.empty((2, 0), dtype=np.float32)),
            Tensor(np.empty((2, 0), dtype=np.float32)),
        )
    with pytest.raises(InvalidConfigError):
        MSELoss().forward(
            Tensor([[1, 2]], dtype=np.int32),
            Tensor([[0, 1]], dtype=np.int32),
        )
    with pytest.raises(InvalidConfigError):
        CrossEntropyLoss().forward(
            Tensor([[0, 1]], dtype=np.int32),
            Tensor([[0, 1]], dtype=np.int32),
        )

    # GradientChecker từ chối dữ liệu/tham số không phải float64
    checker = GradientChecker()
    with pytest.raises(InvalidConfigError):
        checker.check_loss(
            MSELoss(),
            Tensor([[1.0, 2.0]], dtype=np.float32),
            Tensor([[0.0, 1.0]], dtype=np.float32),
        )
    with pytest.raises(InvalidConfigError):
        checker.check_input(
            Dense(in_features=2, out_features=2, dtype=np.float64),
            MSELoss(),
            Tensor([[1.0, 2.0]], dtype=np.float32),
            Tensor([[0.0, 1.0]], dtype=np.float64),
        )
    with pytest.raises(InvalidConfigError):
        checker.check_input(
            Dense(in_features=2, out_features=2, dtype=np.float32),
            MSELoss(),
            Tensor([[1.0, 2.0]], dtype=np.float64),
            Tensor([[0.0, 1.0]], dtype=np.float64),
        )
    with pytest.raises(InvalidConfigError):
        checker.check_parameters(
            Dense(in_features=2, out_features=2, dtype=np.float32),
            MSELoss(),
            Tensor([[1.0, 2.0]], dtype=np.float64),
            Tensor([[0.0, 1.0]], dtype=np.float64),
        )
