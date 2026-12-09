"""Thuật toán tối ưu hóa mở rộng RMSprop tự đăng ký OptimizerFactory."""

from __future__ import annotations

import math
import numbers
from typing import Sequence

import numpy as np

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.optim.base import IOptimizer
from nnlib.optim.factory import OptimizerFactory
from nnlib.tensor import Parameter


@OptimizerFactory.register("rmsprop")
class RMSprop(IOptimizer):
    """Bộ tối ưu hóa RMSprop (Vai trò: Concrete Strategy trong mẫu Strategy).

    Thuộc tính:
        _lr (float): Tốc độ học dương (> 0), kế thừa từ ``IOptimizer``.
        _rho (float): Hệ số suy giảm trung bình trượt bình phương gradient [0, 1).
        _eps (float): Hằng số ổn định số dương (> 0) ở mẫu số cập nhật.
        _sq_avg (dict[int, np.ndarray]): Trung bình trượt của bình phương gradient
            theo chỉ số nguyên của từng tham số (giữ cùng ``dtype`` với tham số).
    """

    def __init__(
        self,
        lr: numbers.Real = 1e-3,
        rho: numbers.Real = 0.9,
        eps: numbers.Real = 1e-8,
    ) -> None:
        """Khởi tạo RMSprop với tốc độ học, hệ số suy giảm rho và epsilon.

        Quy tắc R7:
            - ``lr > 0`` và ``eps > 0`` (hữu hạn, loại trừ boolean).
            - ``rho`` thuộc nửa khoảng ``[0, 1)`` (loại trừ boolean).
        """
        # Rule R7
        if isinstance(lr, (bool, np.bool_)):
            raise InvalidConfigError(
                f"Tốc độ học (lr) phải là số thực dương, nhận được: {lr!r}."
            )
        normalized_lr = (
            float(lr) if isinstance(lr, numbers.Real) else lr  # type: ignore[arg-type]
        )
        super().__init__(lr=normalized_lr)

        self._rho: float = self._validate_rho(rho)
        self._eps: float = self._validate_positive_real(eps, "eps")
        self._sq_avg: dict[int, np.ndarray] = {}

    @staticmethod
    def _validate_rho(value: numbers.Real) -> float:
        """Kiểm tra hệ số suy giảm rho thuộc [0, 1), hữu hạn và không phải boolean."""
        # Rule R7
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise InvalidConfigError(
                f"Hệ số rho phải là số thực trong [0, 1), nhận được: {value!r}."
            )
        val = float(value)
        if not math.isfinite(val) or not (0.0 <= val < 1.0):
            raise InvalidConfigError(
                f"Hệ số rho phải thuộc khoảng [0, 1), nhận được: {value!r}."
            )
        return val

    @staticmethod
    def _validate_positive_real(value: numbers.Real, name: str) -> float:
        """Kiểm tra tham số thực dương hữu hạn và không phải boolean."""
        # Rule R7
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise InvalidConfigError(
                f"Tham số {name} phải là số thực dương, nhận được: {value!r}."
            )
        val = float(value)
        if not math.isfinite(val) or val <= 0.0:
            raise InvalidConfigError(
                f"Tham số {name} phải là số thực dương (> 0), nhận được: {value!r}."
            )
        return val

    @property
    def rho(self) -> float:
        """Trả về hệ số suy giảm trung bình trượt rho."""
        return self._rho

    @property
    def eps(self) -> float:
        """Trả về hằng số ổn định số epsilon."""
        return self._eps

    @property
    def sq_avg(self) -> dict[int, np.ndarray]:
        """Trả về bản sao từ điển trạng thái bình phương gradient theo chỉ số."""
        return {idx: arr.copy() for idx, arr in self._sq_avg.items()}

    def step(self, params: Sequence[Parameter]) -> None:
        """Cập nhật tham số theo công thức RMSprop.

        Công thức:
            s <- rho * s + (1 - rho) * g^2
            theta <- theta - lr * g / (sqrt(s) + eps)
        """
        # Rule R7
        if len(params) == 0:
            return

        for idx, param in enumerate(params):
            if idx in self._sq_avg:
                if self._sq_avg[idx].shape != param.data.shape:
                    raise ShapeMismatchError(
                        f"Tham số tại vị trí {idx} có shape {param.data.shape} "
                        f"không khớp trạng thái RMSprop shape "
                        f"{self._sq_avg[idx].shape}."
                    )
                if self._sq_avg[idx].dtype != param.data.dtype:
                    raise InvalidConfigError(
                        f"Tham số tại vị trí {idx} có dtype {param.data.dtype} "
                        f"không khớp trạng thái RMSprop dtype "
                        f"{self._sq_avg[idx].dtype}."
                    )

        for idx, param in enumerate(params):
            dtype = param.data.dtype
            if idx not in self._sq_avg:
                self._sq_avg[idx] = np.zeros_like(param.data)

            grad = param.grad.astype(dtype, copy=False)
            rho_val = dtype.type(self._rho)
            one_minus_rho = dtype.type(1.0 - self._rho)

            s_new = rho_val * self._sq_avg[idx] + one_minus_rho * (grad * grad)
            self._sq_avg[idx] = s_new

            denom = np.sqrt(s_new) + dtype.type(self._eps)
            step_update = dtype.type(self._lr) * grad / denom
            param.data = param.data - step_update
