"""Các hàm mất mát giả lập phục vụ kiểm thử khi nnlib.losses chưa hợp nhất."""

from __future__ import annotations

import math
import numbers

import numpy as np

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError
from nnlib.losses.base import ILossFunction
from nnlib.tensor import Tensor


class FakeMSELoss(ILossFunction):
    """Hàm mất mát MSE giả lập khớp hợp đồng ILossFunction (dùng tạm trong test)."""

    def __init__(self) -> None:
        """Khởi tạo FakeMSELoss với cache rỗng."""
        self._cache: tuple[np.ndarray, np.dtype] | None = None

    def forward(self, y_pred: Tensor, y_true: Tensor) -> float:
        """Tính L_MSE = (1 / N) * sum_n ||y_pred_n - y_true_n||^2."""
        if y_pred.ndim == 0 or y_pred.shape[0] <= 0:
            raise ShapeMismatchError(
                f"Kỳ vọng y_pred tối thiểu 1 chiều với N > 0, nhận: {y_pred.shape}."
            )
        y_true.check_shape(y_pred.shape)

        p_arr = y_pred.data.astype(np.float64, copy=True)
        y_arr = y_true.data.astype(np.float64, copy=True)
        diff = p_arr - y_arr
        batch_size = diff.shape[0]

        self._cache = (diff, y_pred.dtype)
        return float(np.sum(diff * diff) / batch_size)

    def backward(self) -> Tensor:
        """Trả về dL/dy_pred = (2 / N) * (y_pred - y_true) cùng dtype với y_pred."""
        if self._cache is None:
            raise StateError("FakeMSELoss: backward() phải được gọi sau forward().")
        diff, out_dtype = self._cache
        batch_size = diff.shape[0]
        grad = (2.0 / batch_size) * diff
        return Tensor(grad.astype(out_dtype, copy=False))


class FakeCrossEntropyLoss(ILossFunction):
    """Hàm mất mát Cross-Entropy giả lập khớp đặc tả ILossFunction của Người A."""

    def __init__(self, eps: numbers.Real = 1e-12) -> None:
        """Khởi tạo FakeCrossEntropyLoss với ngưỡng kẹp xác suất eps trong (0, 0.5)."""
        if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, numbers.Real):
            raise InvalidConfigError(
                f"Tham số eps phải là số thực trong (0, 0.5), nhận được: {eps!r}."
            )
        eps_float = float(eps)
        if not math.isfinite(eps_float) or not (0.0 < eps_float < 0.5):
            raise InvalidConfigError(
                f"Tham số eps phải thỏa 0 < eps < 0.5, nhận được: {eps!r}."
            )
        self._eps: float = eps_float
        self._cache: tuple[np.ndarray, np.ndarray, np.dtype] | None = None

    @property
    def eps(self) -> float:
        """Trả về hằng số kẹp xác suất epsilon."""
        return self._eps

    def forward(self, y_pred: Tensor, y_true: Tensor) -> float:
        """Tính Cross-Entropy với xác suất kẹp trong [eps, 1 - eps]."""
        if y_pred.ndim != 2 or y_pred.shape[0] <= 0 or y_pred.shape[1] <= 0:
            raise ShapeMismatchError(
                f"Kỳ vọng y_pred 2 chiều (N, C) với N, C > 0, nhận: {y_pred.shape}."
            )
        y_true.check_shape(y_pred.shape)

        p_arr = y_pred.data.astype(np.float64, copy=True)
        y_arr = y_true.data.astype(np.float64, copy=True)
        p_clipped = np.clip(p_arr, self._eps, 1.0 - self._eps)
        batch_size = p_arr.shape[0]

        self._cache = (p_clipped, y_arr, y_pred.dtype)
        return float(-np.sum(y_arr * np.log(p_clipped)) / batch_size)

    def backward(self) -> Tensor:
        """Trả về dL/dp = -(y_true / p_clipped) / N cùng dtype với y_pred."""
        if self._cache is None:
            raise StateError(
                "FakeCrossEntropyLoss: backward() phải được gọi sau forward()."
            )
        p_clipped, y_arr, out_dtype = self._cache
        batch_size = p_clipped.shape[0]
        grad = -(y_arr / p_clipped) / batch_size
        return Tensor(grad.astype(out_dtype, copy=False))
