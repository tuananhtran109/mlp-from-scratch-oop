"""Kiểm thử đơn vị cho accuracy và ConfusionMatrix (Chỉ tiêu T23)."""

from __future__ import annotations

import numpy as np
import pytest

from digitapp.metrics import ConfusionMatrix, accuracy
from nnlib.exceptions import InvalidConfigError, ShapeMismatchError, StateError


def test_accuracy_1d_and_2d_inputs_t23() -> None:
    """Kiểm thử T23: Tính accuracy khớp giá trị tay trên nhãn 1D và xác suất 2D."""
    y_true = np.array([0, 1, 2, 3, 9], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 3, 9], dtype=np.int64)

    # 4/5 mẫu khớp -> 0.8
    assert accuracy(y_true, y_pred) == pytest.approx(0.8)

    # Đầu vào 2D xác suất (argmax theo trục 1 cho [0, 1, 1, 3, 9])
    probs = np.zeros((5, 10), dtype=np.float32)
    for row, cls_idx in enumerate(y_pred):
        probs[row, cls_idx] = 0.9
    assert accuracy(y_true, probs) == pytest.approx(0.8)

    # Cả hai là one-hot 2D
    true_oh = np.eye(10, dtype=np.float32)[y_true]
    assert accuracy(true_oh, probs) == pytest.approx(0.8)


def test_confusion_matrix_known_labels_t23() -> None:
    """Kiểm thử T23: Ma trận nhầm lẫn 10x10 khớp từng ô tính tay trên nhãn nhỏ."""
    # Phép tính tay (hàng = true, cột = pred):
    # (0,0)=2, (1,1)=1, (1,7)=1, (4,4)=1, (4,9)=1, (9,9)=1 -> tổng 7, đúng 5
    y_true = np.array([0, 0, 1, 1, 4, 4, 9], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 7, 4, 9, 9], dtype=np.int64)

    cm = ConfusionMatrix.from_predictions(y_true, y_pred, num_classes=10)
    mat = cm.matrix

    assert cm.num_classes == 10
    assert mat.shape == (10, 10)
    assert mat.dtype == np.int64
    assert cm.total == 7
    assert cm.accuracy() == pytest.approx(5.0 / 7.0)

    expected = np.zeros((10, 10), dtype=np.int64)
    expected[0, 0] = 2
    expected[1, 1] = 1
    expected[1, 7] = 1
    expected[4, 4] = 1
    expected[4, 9] = 1
    expected[9, 9] = 1
    assert np.array_equal(mat, expected)

    recall = cm.per_class_recall()
    assert recall.shape == (10,)
    assert recall[0] == pytest.approx(1.0)
    assert recall[1] == pytest.approx(0.5)
    assert recall[4] == pytest.approx(0.5)
    assert recall[9] == pytest.approx(1.0)
    assert recall[2] == pytest.approx(0.0)  # Lớp chưa có mẫu thật -> 0.0

    table_text = cm.format_table()
    assert "T\\P" in table_text
    assert len(table_text.splitlines()) == 11


def test_confusion_matrix_incremental_update_reset_and_encapsulation() -> None:
    """Cộng dồn nhiều batch khớp kết quả gộp; matrix trả bản sao; reset về 0."""
    cm = ConfusionMatrix(num_classes=3)

    # Batch 1 dùng nhãn nguyên 1D
    cm.update(np.array([0, 1, 2]), np.array([0, 2, 2]))
    # Batch 2 dùng xác suất 2D
    probs_b2 = np.array(
        [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]],
        dtype=np.float32,
    )
    cm.update(np.array([1, 0]), probs_b2)

    expected = np.array(
        [
            [2, 0, 0],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )
    mat_copy = cm.matrix
    assert np.array_equal(mat_copy, expected)
    assert cm.total == 5
    assert cm.accuracy() == pytest.approx(4.0 / 5.0)

    # Đảm bảo tính đóng gói: sửa mat_copy không đổi _matrix bên trong
    mat_copy[0, 0] = 999
    assert cm.matrix[0, 0] == 2

    cm.reset()
    assert cm.total == 0
    assert np.all(cm.matrix == 0)
    with pytest.raises(StateError):
        cm.accuracy()


@pytest.mark.parametrize("bad_num_classes", [0, -5, True, np.bool_(True), "10"])
def test_confusion_matrix_invalid_num_classes(bad_num_classes: object) -> None:
    """num_classes <= 0 hoặc sai kiểu (kể cả bool) ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        ConfusionMatrix(num_classes=bad_num_classes)  # type: ignore[arg-type]


def test_metrics_invalid_inputs_raise_clear_errors() -> None:
    """Mảng rỗng, lệch số mẫu, sai số cột hoặc nhãn ngoài biên ném lỗi đúng cây."""
    with pytest.raises(InvalidConfigError):
        accuracy([], [])

    with pytest.raises(ShapeMismatchError):
        accuracy(np.array([0, 1]), np.array([0, 1, 2]))

    with pytest.raises(ShapeMismatchError):
        accuracy(np.eye(2), np.eye(3)[:2])

    with pytest.raises(InvalidConfigError):
        accuracy(np.array([-1, 0]), np.array([0, 0]))

    with pytest.raises(InvalidConfigError):
        accuracy(np.array([True, False]), np.array([1, 0]))

    with pytest.raises(InvalidConfigError):
        accuracy(np.array([0.5, 1.0]), np.array([0, 1]))

    cm = ConfusionMatrix(num_classes=4)
    with pytest.raises(InvalidConfigError):
        cm.update([], [])

    with pytest.raises(ShapeMismatchError):
        cm.update(np.array([0, 1]), np.array([0]))

    with pytest.raises(ShapeMismatchError):
        cm.update(np.array([0, 1]), np.zeros((2, 3), dtype=np.float32))

    with pytest.raises(InvalidConfigError):
        cm.update(np.array([0, 4]), np.array([0, 1]))

    with pytest.raises(InvalidConfigError):
        cm.update(np.array([0, 1]), np.array([0, -1]))
