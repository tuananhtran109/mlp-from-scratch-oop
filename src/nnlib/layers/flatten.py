"""Lớp mở rộng Flatten biến đổi tensor nhiều chiều (N, ...) về 2 chiều (N, D)."""

from __future__ import annotations

import math

import numpy as np

from nnlib.exceptions import ShapeMismatchError
from nnlib.layers.base import Layer
from nnlib.layers.factory import LayerFactory
from nnlib.tensor import Tensor


@LayerFactory.register("flatten")
class Flatten(Layer):
    """Làm phẳng các chiều đặc trưng giữ nguyên batch N (Vai trò: Leaf)."""

    def __init__(self, name: str | None = None) -> None:
        """Khởi tạo lớp Flatten với cache shape và dtype đầu vào."""
        super().__init__(name=name)
        self._input_shape: tuple[int, ...] | None = None
        self._input_dtype: np.dtype | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Chuyển Tensor shape (N, d1, ..., dk) thành (N, d1 * ... * dk)."""
        if x.ndim < 2 or any(dim <= 0 for dim in x.shape):
            raise ShapeMismatchError(
                f"{self._name}: Flatten yêu cầu đầu vào tối thiểu 2 chiều với mọi "
                f"kích thước > 0, nhận được {x.shape}."
            )
        self._input_shape = x.shape
        self._input_dtype = x.dtype
        flat = x.data.reshape(x.shape[0], -1).copy()
        return Tensor(flat)

    def backward(self, grad_out: Tensor) -> Tensor:
        """Khôi phục shape ban đầu cho gradient dL/dx từ shape (N, D)."""
        # Rule R2
        in_shape = self._require_cache(self._input_shape)
        in_dtype = self._require_cache(self._input_dtype)
        expected_out = (in_shape[0], int(math.prod(in_shape[1:])))
        grad_out.check_shape(expected_out)

        g = grad_out.data.astype(in_dtype, copy=False)
        return Tensor(g.reshape(in_shape).copy())
