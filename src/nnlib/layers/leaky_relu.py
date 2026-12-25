"""Hàm kích hoạt mở rộng LeakyReLU tự đăng ký vào LayerFactory (Open-Closed)."""

from __future__ import annotations

import math
import numbers

import numpy as np

from nnlib.exceptions import InvalidConfigError
from nnlib.layers.activations import Activation
from nnlib.layers.factory import LayerFactory
from nnlib.tensor import Tensor


@LayerFactory.register("leaky_relu")
class LeakyReLU(Activation):
    """Hàm kích hoạt LeakyReLU: f(x) = x nếu x > 0, ngược lại alpha * x."""

    def __init__(
        self,
        alpha: numbers.Real = 0.01,
        name: str | None = None,
    ) -> None:
        """Khởi tạo LeakyReLU với hệ số dốc phần âm alpha trong [0, 1)."""
        super().__init__(name=name)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real):
            raise InvalidConfigError(
                f"Tham số alpha phải là số thực trong [0, 1), nhận được {alpha!r}."
            )
        alpha_float = float(alpha)
        if not math.isfinite(alpha_float) or not (0.0 <= alpha_float < 1.0):
            raise InvalidConfigError(
                f"Tham số alpha phải thỏa 0 <= alpha < 1, nhận được {alpha!r}."
            )
        self._alpha: float = alpha_float
        self._input_dtype: np.dtype | None = None

    @property
    def alpha(self) -> float:
        """Trả về hệ số dốc cho vùng đầu vào âm."""
        return self._alpha

    def forward(self, x: Tensor) -> Tensor:
        """Tính y = max(alpha * x, x) và lưu mask (x > 0) cho backward."""
        x_arr = x.data
        self._cache = x_arr > 0
        self._input_dtype = x_arr.dtype
        alpha_val = x_arr.dtype.type(self._alpha)
        out = np.where(self._cache, x_arr, alpha_val * x_arr)
        return Tensor(out)

    def backward(self, grad_out: Tensor) -> Tensor:
        """Tính dL/dx = grad_out nếu x > 0, ngược lại alpha * grad_out."""
        # Rule R2
        mask = self._require_cache(self._cache)
        target_dtype = self._require_cache(self._input_dtype)
        g = self._prepare_grad(grad_out, mask, dtype=target_dtype)
        alpha_val = target_dtype.type(self._alpha)
        return Tensor(np.where(mask, g, alpha_val * g))
