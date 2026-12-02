"""Công cụ kiểm tra đạo hàm giải tích bằng sai phân trung tâm (float64)."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.layers.base import Layer
from nnlib.losses.base import ILossFunction
from nnlib.tensor import Parameter, Tensor


class GradientChecker:
    """So sánh gradient giải tích với gradient số học bằng sai phân trung tâm."""

    def __init__(
        self,
        epsilon: numbers.Real = 1e-5,
        tolerance: numbers.Real = 1e-5,
    ) -> None:
        """Khởi tạo GradientChecker với bước sai phân epsilon và ngưỡng tolerance."""
        self._epsilon: float = self._validate_positive_real(epsilon, "epsilon")
        self._tolerance: float = self._validate_positive_real(tolerance, "tolerance")

    @staticmethod
    def _validate_positive_real(value: numbers.Real, name: str) -> float:
        """Kiểm tra tham số số thực dương hữu hạn (loại bỏ bool)."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise InvalidConfigError(
                f"Tham số {name} phải là số thực dương, nhận được {value!r}."
            )
        val = float(value)
        if not math.isfinite(val) or val <= 0.0:
            raise InvalidConfigError(
                f"Tham số {name} phải lớn hơn 0, nhận được {value!r}."
            )
        return val

    @property
    def epsilon(self) -> float:
        """Trả về bước nhiễu sai phân trung tâm epsilon."""
        return self._epsilon

    @property
    def tolerance(self) -> float:
        """Trả về ngưỡng sai số tương đối chấp nhận được."""
        return self._tolerance

    @staticmethod
    def relative_error(
        analytical: np.ndarray,
        numerical: np.ndarray,
    ) -> float:
        """Tính sai số tương đối cực đại |a - n| / max(|a| + |n|, 1e-12)."""
        if analytical.shape != numerical.shape:
            raise ShapeMismatchError(
                f"Gradient giải tích shape {analytical.shape} không khớp "
                f"gradient số học shape {numerical.shape}."
            )
        if analytical.size == 0:
            return 0.0
        if not (np.all(np.isfinite(analytical)) and np.all(np.isfinite(numerical))):
            return float("inf")
        diff = np.abs(analytical - numerical)
        denom = np.maximum(np.abs(analytical) + np.abs(numerical), 1e-12)
        return float(np.max(diff / denom))

    @staticmethod
    def _require_float64(tensor: Tensor, label: str) -> None:
        """Bắt buộc dữ liệu dùng float64 khi kiểm tra gradient."""
        if tensor.dtype != np.float64:
            raise InvalidConfigError(
                f"GradientChecker yêu cầu {label} có dtype float64, "
                f"nhận được {tensor.dtype}."
            )

    def _require_float64_model(self, model: Layer, x: Tensor) -> list[Parameter]:
        """Kiểm tra đầu vào x và mọi Parameter của model đều dùng float64."""
        self._require_float64(x, "x")
        params = model.parameters()
        for param in params:
            self._require_float64(param, f"tham số '{param.name}'")
        return params

    @staticmethod
    @contextmanager
    def _preserve_grads(params: list[Parameter]) -> Iterator[None]:
        """Lưu, đặt về 0 trước khi kiểm tra và khôi phục lại param.grad."""
        saved_grads = [param.grad.copy() for param in params]
        for param in params:
            param.zero_grad()
        try:
            yield
        finally:
            for param, saved in zip(params, saved_grads, strict=True):
                np.copyto(param.grad, saved)

    def _numerical_gradient(
        self,
        target: np.ndarray,
        eval_loss: Callable[[], float],
    ) -> np.ndarray:
        """Tính gradient số học bằng sai phân trung tâm trên từng phần tử target."""
        grad_num = np.zeros_like(target, dtype=np.float64)
        eps = self._epsilon

        for idx in np.ndindex(target.shape):
            orig = float(target[idx])
            try:
                target[idx] = orig + eps
                loss_pos = eval_loss()
                target[idx] = orig - eps
                loss_neg = eval_loss()
            finally:
                target[idx] = orig
            grad_num[idx] = (loss_pos - loss_neg) / (2.0 * eps)

        return grad_num

    def is_valid(self, errors: float | dict[str, float]) -> bool:
        """Kiểm tra toàn bộ sai số tương đối đều nhỏ hơn tolerance."""
        if isinstance(errors, dict):
            return all(err < self._tolerance for err in errors.values())
        return errors < self._tolerance

    def check_loss(
        self,
        loss_fn: ILossFunction,
        y_pred: Tensor,
        y_true: Tensor,
    ) -> float:
        """Kiểm tra gradient dL/dy_pred của một hàm mất mát.

        Lưu ý: Phép kiểm tra sẽ cập nhật lại cache nội bộ của ``loss_fn``.
        """
        self._require_float64(y_pred, "y_pred")
        _ = loss_fn.forward(y_pred, y_true)
        grad_ana = loss_fn.backward().data.copy()

        y_work = y_pred.data.copy()
        grad_num = self._numerical_gradient(
            y_work,
            lambda: loss_fn.forward(Tensor(y_work, dtype=np.float64), y_true),
        )
        return self.relative_error(grad_ana, grad_num)

    def check_input(
        self,
        layer: Layer,
        loss_fn: ILossFunction,
        x: Tensor,
        y_true: Tensor,
    ) -> float:
        """Kiểm tra gradient dL/dx truyền ngược qua một Layer hoặc mô hình.

        Lưu ý: Nên đặt lớp/mô hình ở chế độ ``eval()`` nếu có lớp ngẫu nhiên
        như ``Dropout`` để phép sai phân trung tâm có tính tất định. Phương thức
        bảo toàn ``param.grad`` nhưng có cập nhật cache ``forward()`` nội bộ.
        """
        params = self._require_float64_model(layer, x)
        with self._preserve_grads(params):
            y_pred = layer.forward(x)
            self._require_float64(y_pred, "đầu ra layer.forward(x)")
            _ = loss_fn.forward(y_pred, y_true)
            grad_loss = loss_fn.backward()
            grad_x_ana = layer.backward(grad_loss).data.copy()

        x_work = x.data.copy()
        grad_x_num = self._numerical_gradient(
            x_work,
            lambda: loss_fn.forward(
                layer.forward(Tensor(x_work, dtype=np.float64)), y_true
            ),
        )
        return self.relative_error(grad_x_ana, grad_x_num)

    def check_parameters(
        self,
        model: Layer,
        loss_fn: ILossFunction,
        x: Tensor,
        y_true: Tensor,
    ) -> dict[str, float]:
        """Kiểm tra gradient giải tích của mọi Parameter trong model.

        Lưu ý: Nên đặt mô hình ở chế độ ``eval()`` nếu có lớp ngẫu nhiên
        như ``Dropout`` để phép sai phân trung tâm có tính tất định. Phương thức
        bảo toàn ``param.data`` và ``param.grad`` sau khi kiểm tra.
        """
        params = self._require_float64_model(model, x)
        with self._preserve_grads(params):
            y_pred = model.forward(x)
            self._require_float64(y_pred, "đầu ra model.forward(x)")
            _ = loss_fn.forward(y_pred, y_true)
            grad_loss = loss_fn.backward()
            _ = model.backward(grad_loss)
            analytical_grads = [param.grad.copy() for param in params]

        errors: dict[str, float] = {}
        for p_idx, (param, grad_ana) in enumerate(
            zip(params, analytical_grads, strict=True)
        ):
            grad_num = self._numerical_gradient(
                param.data,
                lambda: loss_fn.forward(model.forward(x), y_true),
            )
            key = f"{p_idx}.{param.name}" if param.name else f"{p_idx}.param"
            errors[key] = self.relative_error(grad_ana, grad_num)

        return errors
