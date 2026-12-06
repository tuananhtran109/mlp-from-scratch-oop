"""Bộ suy luận chữ số viết tay và kiểm tra ngưỡng tự tin."""

from __future__ import annotations

import logging
import math
import numbers
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.layers.base import Layer
from nnlib.models.repository import IModelRepository
from nnlib.tensor import Tensor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    """Kết quả suy luận bất biến cho một chữ số viết tay.

    Vai trò: Đóng gói chữ số dự đoán, phân phối xác suất theo từng lớp,
    độ tự tin cao nhất và thông điệp hiển thị cho tầng điều khiển/giao diện.

    Thuộc tính:
        digit: Chỉ số lớp có xác suất cao nhất.
        probabilities: Tuple xác suất ứng với từng lớp đầu ra.
        confidence: Giá trị xác suất cao nhất tại vị trí ``digit``.
        is_confident: True nếu ``confidence`` đạt ngưỡng tin cậy.
        message: Chuỗi mô tả kết quả hoặc thông báo không chắc chắn.
    """

    digit: int
    probabilities: tuple[float, ...]
    confidence: float
    is_confident: bool
    message: str


class Predictor:
    """Bộ dự đoán chữ số bọc mô hình phân loại và áp dụng ngưỡng tự tin.

    Vai trò: Chuẩn hóa tensor đầu vào 1D/2D, chuyển mô hình sang chế độ
    đánh giá trước khi suy luận và gắn cờ khi độ tự tin thấp hơn ngưỡng.

    Thuộc tính:
        _model: Mô hình nơ-ron kế thừa ``Layer`` dùng để suy luận.
        _threshold: Ngưỡng độ tự tin tối thiểu trong đoạn ``[0.0, 1.0]``.
    """

    def __init__(self, model: Layer, threshold: numbers.Real = 0.6) -> None:
        """Khởi tạo bộ dự đoán với mô hình đã nạp và ngưỡng tin cậy."""
        if not isinstance(model, Layer):
            raise InvalidConfigError("model phải là thể hiện của Layer.")
        self._model: Layer = model
        self._threshold: float = self._validate_threshold(threshold)

    @property
    def model(self) -> Layer:
        """Trả về mô hình nơ-ron đang được bọc."""
        return self._model

    @property
    def threshold(self) -> float:
        """Trả về ngưỡng độ tự tin tối thiểu trong đoạn ``[0.0, 1.0]``."""
        return self._threshold

    @staticmethod
    def _validate_threshold(threshold: numbers.Real) -> float:
        """Kiểm tra ngưỡng tự tin là số thực hữu hạn trong ``[0.0, 1.0]``."""
        if isinstance(threshold, (bool, np.bool_)) or not isinstance(
            threshold, numbers.Real
        ):
            raise InvalidConfigError("threshold phải là số thực trong [0.0, 1.0].")
        value = float(threshold)
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise InvalidConfigError(
                f"threshold phải hữu hạn trong [0.0, 1.0], nhận {value}."
            )
        return value

    @classmethod
    def from_repository(
        cls,
        repository: IModelRepository,
        model_path: str | Path,
        threshold: numbers.Real = 0.6,
    ) -> Predictor:
        """Nạp mô hình thông qua kho lưu trữ trừu tượng và tạo Predictor."""
        if not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                "repository phải cài đặt giao diện IModelRepository."
            )
        if not isinstance(model_path, (str, Path)):
            raise InvalidConfigError("model_path phải là chuỗi hoặc Path.")
        path_str = str(model_path).strip()
        if not path_str:
            raise InvalidConfigError("model_path không được rỗng.")
        validated_threshold = cls._validate_threshold(threshold)
        model = repository.load(path_str)
        logger.debug(
            "Predictor: đã tải mô hình từ %s (threshold=%.2f)",
            path_str,
            validated_threshold,
        )
        return cls(model=model, threshold=validated_threshold)

    @staticmethod
    def _prepare_input(vector: np.ndarray | Tensor) -> Tensor:
        """Kiểm tra và chuẩn hóa đầu vào về Tensor kích thước ``(1, F)``."""
        if isinstance(vector, Tensor):
            arr = vector.data
        elif isinstance(vector, np.ndarray):
            arr = vector
        else:
            raise InvalidConfigError("vector phải là Tensor hoặc numpy.ndarray.")

        is_numeric = np.issubdtype(arr.dtype, np.integer) or np.issubdtype(
            arr.dtype, np.floating
        )
        if arr.dtype == np.bool_ or not is_numeric:
            raise InvalidConfigError("vector đầu vào phải có kiểu số nguyên hoặc thực.")

        if arr.ndim == 1:
            if arr.shape[0] <= 0:
                raise ShapeMismatchError("vector 1D không được rỗng.")
            arr_2d = arr.reshape(1, -1)
        elif arr.ndim == 2 and arr.shape[0] == 1:
            if arr.shape[1] <= 0:
                raise ShapeMismatchError("vector 2D phải có ít nhất 1 đặc trưng.")
            arr_2d = arr
        else:
            raise ShapeMismatchError(
                f"vector phải có shape (F,) hoặc (1, F), nhận {arr.shape}."
            )

        if not np.all(np.isfinite(arr_2d)):
            raise InvalidConfigError("vector đầu vào không được chứa NaN hoặc Inf.")

        if np.issubdtype(arr_2d.dtype, np.integer):
            arr_2d = arr_2d.astype(np.float32)
        elif arr_2d.dtype not in (np.float32, np.float64):
            arr_2d = arr_2d.astype(np.float32)

        return Tensor(arr_2d)

    def predict(self, vector: np.ndarray | Tensor) -> Prediction:
        """Thực hiện suy luận và áp dụng ngưỡng tin cậy theo Rule R11."""
        input_tensor = self._prepare_input(vector)
        self._model.eval()
        output = self._model.forward(input_tensor)

        if not isinstance(output, Tensor):
            raise InvalidConfigError("Đầu ra của model.forward phải là Tensor.")

        probs_arr = output.data
        if probs_arr.ndim != 2 or probs_arr.shape[0] != 1 or probs_arr.shape[1] < 2:
            raise ShapeMismatchError(
                f"Đầu ra mô hình phải có shape (1, C) với C >= 2, nhận {output.shape}."
            )

        is_numeric = np.issubdtype(probs_arr.dtype, np.integer) or np.issubdtype(
            probs_arr.dtype, np.floating
        )
        if (
            probs_arr.dtype == np.bool_
            or not is_numeric
            or not np.all(np.isfinite(probs_arr))
        ):
            raise InvalidConfigError("Đầu ra mô hình phải là số hữu hạn.")

        row = probs_arr[0]
        probabilities = tuple(float(prob) for prob in row)
        digit = int(np.argmax(row))
        confidence = float(probabilities[digit])

        # Rule R11: dưới ngưỡng tự tin thì báo "Không chắc chắn"
        is_confident = confidence >= self._threshold
        message = (
            f"Dự đoán: {digit} ({confidence * 100:.1f}%)"
            if is_confident
            else "Không chắc chắn"
        )
        logger.debug(
            "Predictor(R11): digit=%d confidence=%.4f threshold=%.2f is_confident=%s",
            digit,
            confidence,
            self._threshold,
            is_confident,
        )
        return Prediction(
            digit=digit,
            probabilities=probabilities,
            confidence=confidence,
            is_confident=is_confident,
            message=message,
        )
