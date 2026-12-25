"""Các thước đo đánh giá mô hình phân loại: accuracy và ConfusionMatrix."""

from __future__ import annotations

import numbers

import numpy as np
from numpy.typing import ArrayLike

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError


def _extract_class_indices(
    values: ArrayLike,
    name: str,
    num_classes: int | None = None,
) -> np.ndarray:
    """Chuẩn hóa nhãn 1D hoặc xác suất/one-hot 2D thành mảng chỉ số lớp int64."""
    try:
        arr = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise InvalidConfigError(
            f"Dữ liệu {name} không thể chuyển sang mảng NumPy hợp lệ."
        ) from exc

    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise InvalidConfigError(
            f"Dữ liệu {name} phải chứa giá trị số, nhận được kiểu {arr.dtype}."
        )

    if arr.ndim == 1:
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
                raise InvalidConfigError(
                    f"Nhãn 1 chiều {name} phải là các số nguyên hợp lệ."
                )
        indices = arr.astype(np.int64)
    elif arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ShapeMismatchError(
                f"Mảng 2 chiều {name} phải có ít nhất 1 cột lớp, nhận: {arr.shape}."
            )
        if num_classes is not None and arr.shape[1] != num_classes:
            raise ShapeMismatchError(
                f"Mảng 2 chiều {name} kỳ vọng {num_classes} cột lớp, "
                f"nhận được {arr.shape}."
            )
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise InvalidConfigError(
                f"Mảng xác suất {name} chứa giá trị NaN hoặc vô cùng."
            )
        indices = np.argmax(arr, axis=1).astype(np.int64)
    else:
        raise ShapeMismatchError(
            f"Dữ liệu {name} phải là mảng 1 chiều (N,) hoặc 2 chiều (N, C), "
            f"nhận được shape {arr.shape}."
        )

    if num_classes is not None and len(indices) > 0:
        min_lbl = int(indices.min())
        max_lbl = int(indices.max())
        if min_lbl < 0 or max_lbl >= num_classes:
            raise InvalidConfigError(
                f"Nhãn {name} phải nằm trong đoạn [0, {num_classes - 1}], "
                f"nhận được khoảng [{min_lbl}, {max_lbl}]."
            )

    return indices


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Tính tỷ lệ dự đoán chính xác (trong [0.0, 1.0]) giữa nhãn thật và dự đoán.

    Hỗ trợ linh hoạt cả nhãn nguyên 1 chiều ``(N,)`` lẫn mảng xác suất hoặc
    one-hot 2 chiều ``(N, C)``.
    """
    true_arr = np.asarray(y_true)
    pred_arr = np.asarray(y_pred)
    if true_arr.ndim == 2 and pred_arr.ndim == 2 and true_arr.shape != pred_arr.shape:
        raise ShapeMismatchError(
            f"Shape nhãn thật {true_arr.shape} và dự đoán {pred_arr.shape} "
            f"không khớp nhau."
        )

    true_idx = _extract_class_indices(y_true, "y_true")
    pred_idx = _extract_class_indices(y_pred, "y_pred")

    if len(true_idx) == 0 or len(pred_idx) == 0:
        raise InvalidConfigError("Không thể tính accuracy trên tập dữ liệu rỗng.")
    if len(true_idx) != len(pred_idx):
        raise ShapeMismatchError(
            f"Số lượng mẫu không khớp: y_true có {len(true_idx)}, "
            f"y_pred có {len(pred_idx)}."
        )
    if np.any(true_idx < 0) or np.any(pred_idx < 0):
        raise InvalidConfigError("Nhãn lớp không được chứa giá trị âm.")

    return float(np.mean(true_idx == pred_idx))


class ConfusionMatrix:
    """Ma trận nhầm lẫn cho bài toán phân loại đa lớp.

    Vai trò: Thành phần đánh giá mô hình phân loại ở tầng lõi ứng dụng.

    Thuộc tính:
        _num_classes (int): Số lượng lớp phân loại (mặc định 10 cho MNIST).
        _matrix (np.ndarray): Ma trận đếm kiểu ``int64`` kích thước
            ``(num_classes, num_classes)``, với hàng là nhãn thật và cột là
            nhãn dự đoán.
    """

    def __init__(self, num_classes: numbers.Integral = 10) -> None:
        """Khởi tạo ma trận nhầm lẫn toàn số 0 với số lớp chỉ định."""
        if (
            isinstance(num_classes, (bool, np.bool_))
            or not isinstance(num_classes, numbers.Integral)
            or int(num_classes) <= 0
        ):
            raise InvalidConfigError(
                f"num_classes phải là số nguyên dương, nhận được: {num_classes!r}."
            )
        self._num_classes: int = int(num_classes)
        self._matrix: np.ndarray = np.zeros(
            (self._num_classes, self._num_classes), dtype=np.int64
        )

    @property
    def num_classes(self) -> int:
        """Trả về số lượng lớp phân loại."""
        return self._num_classes

    @property
    def matrix(self) -> np.ndarray:
        """Trả về bản sao ma trận nhầm lẫn (hàng = nhãn thật, cột = dự đoán)."""
        return self._matrix.copy()

    @property
    def total(self) -> int:
        """Trả về tổng số mẫu đã tích lũy vào ma trận."""
        return int(np.sum(self._matrix))

    def update(self, y_true: ArrayLike, y_pred: ArrayLike) -> None:
        """Cập nhật thêm một lô nhãn thật và dự đoán vào ma trận nhầm lẫn."""
        true_idx = _extract_class_indices(
            y_true, "y_true", num_classes=self._num_classes
        )
        pred_idx = _extract_class_indices(
            y_pred, "y_pred", num_classes=self._num_classes
        )

        if len(true_idx) == 0 or len(pred_idx) == 0:
            raise InvalidConfigError(
                "Không thể cập nhật ConfusionMatrix với mảng rỗng."
            )
        if len(true_idx) != len(pred_idx):
            raise ShapeMismatchError(
                f"Số lượng mẫu không khớp: y_true có {len(true_idx)}, "
                f"y_pred có {len(pred_idx)}."
            )

        np.add.at(self._matrix, (true_idx, pred_idx), 1)

    def reset(self) -> None:
        """Đặt toàn bộ giá trị đếm trong ma trận về 0."""
        self._matrix.fill(0)

    def accuracy(self) -> float:
        """Tính độ chính xác tổng thể từ đường chéo chính của ma trận."""
        total = self.total
        if total == 0:
            raise StateError("Chưa có dữ liệu trong ConfusionMatrix để tính accuracy.")
        return float(np.trace(self._matrix) / total)

    def per_class_recall(self) -> np.ndarray:
        """Tính recall theo từng lớp (lớp không có mẫu thật trả về 0.0)."""
        support = np.sum(self._matrix, axis=1)
        tp = np.diag(self._matrix)
        return np.divide(
            tp,
            support,
            out=np.zeros(self._num_classes, dtype=np.float64),
            where=support > 0,
        )

    def format_table(self) -> str:
        """Định dạng ma trận nhầm lẫn thành bảng văn bản dễ đọc cho CLI/báo cáo."""
        col_width = max(3, len(str(int(self._matrix.max()))) + 1)
        header = "T\\P".rjust(4) + "".join(
            str(c).rjust(col_width) for c in range(self._num_classes)
        )
        rows = [header]
        for r in range(self._num_classes):
            row_str = f"{r:>3} " + "".join(
                str(int(self._matrix[r, c])).rjust(col_width)
                for c in range(self._num_classes)
            )
            rows.append(row_str)
        return "\n".join(rows)

    @classmethod
    def from_predictions(
        cls,
        y_true: ArrayLike,
        y_pred: ArrayLike,
        num_classes: numbers.Integral = 10,
    ) -> ConfusionMatrix:
        """Khởi tạo nhanh ConfusionMatrix trực tiếp từ cặp nhãn thật và dự đoán."""
        cm = cls(num_classes=num_classes)
        cm.update(y_true, y_pred)
        return cm
