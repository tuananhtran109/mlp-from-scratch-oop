"""Kiểm thử bài mở rộng Observer: thêm CsvLoggerCallback không sửa code cũ."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError
from nnlib.initializers import HeInitializer, XavierInitializer
from nnlib.layers import Dense, ReLU, Sequential, Sigmoid
from nnlib.losses import MSELoss
from nnlib.optim import SGD
from nnlib.training import EarlyStopping, Trainer
from nnlib.training.csv_logger import CsvLoggerCallback


def _build_xor_trainer(
    callbacks: list[CsvLoggerCallback | EarlyStopping],
) -> tuple[Trainer, np.ndarray, np.ndarray]:
    """Tạo Trainer nhỏ gọn trên dữ liệu XOR phục vụ kiểm thử callback."""
    model = Sequential(
        [
            Dense(2, 4, weight_initializer=HeInitializer(seed=11)),
            ReLU(),
            Dense(4, 1, weight_initializer=XavierInitializer(seed=12)),
            Sigmoid(),
        ],
        name="xor_csv_logger",
    )
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [1], [1], [0]], dtype=np.float32)
    trainer = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(lr=0.1, momentum=0.9),
        callbacks=callbacks,
    )
    return trainer, x, y


def test_csv_logger_with_trainer_writes_header_and_epoch_rows(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tích hợp Trainer + EarlyStopping: ghi đúng header, số dòng và giá trị CSV."""
    csv_path = tmp_path / "nested_logs" / "history.csv"
    logger = logging.getLogger("test.csv_logger")
    csv_cb = CsvLoggerCallback(csv_path, append=False, logger=logger)
    early_stop = EarlyStopping(patience=2, min_delta=1.0, restore_best_weights=False)

    trainer, x, y = _build_xor_trainer([csv_cb, early_stop])
    with caplog.at_level(logging.INFO, logger="test.csv_logger"):
        history = trainer.fit([(x, y)], epochs=6, val_loader=[(x, y)])

    assert csv_path.is_file()
    assert csv_cb.rows_written == len(history)
    assert csv_cb.fieldnames == [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "elapsed_s",
    ]

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == len(history)
    assert [int(row["epoch"]) for row in rows] == list(range(1, len(history) + 1))

    csv_train_losses = [float(row["train_loss"]) for row in rows]
    csv_val_losses = [float(row["val_loss"]) for row in rows]
    np.testing.assert_allclose(
        csv_train_losses, history.get_metric("train_loss"), rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        csv_val_losses, history.get_metric("val_loss"), rtol=1e-6, atol=1e-9
    )
    assert any("history.csv" in rec.message for rec in caplog.records)


def test_csv_logger_overwrite_and_append_modes(tmp_path: Path) -> None:
    """Kiểm tra append=False ghi đè sạch và append=True nối tiếp không lặp header."""
    overwrite_path = tmp_path / "overwrite.csv"
    cb_overwrite = CsvLoggerCallback(overwrite_path, append=False)
    trainer_1, x, y = _build_xor_trainer([cb_overwrite])
    trainer_1.fit([(x, y)], epochs=2)
    trainer_1.fit([(x, y)], epochs=3)

    with overwrite_path.open("r", encoding="utf-8", newline="") as handle:
        overwrite_lines = handle.read().splitlines()
    assert len(overwrite_lines) == 4  # 1 header + 3 epoch của lần fit sau

    append_path = tmp_path / "append.csv"
    cb_first = CsvLoggerCallback(append_path, append=True)
    trainer_2, _, _ = _build_xor_trainer([cb_first])
    trainer_2.fit([(x, y)], epochs=2)

    cb_second = CsvLoggerCallback(append_path, append=True)
    trainer_3, _, _ = _build_xor_trainer([cb_second])
    trainer_3.fit([(x, y)], epochs=2)

    with append_path.open("r", encoding="utf-8", newline="") as handle:
        raw_lines = handle.read().splitlines()
    assert len(raw_lines) == 5  # 1 header duy nhất + 2 dòng cũ + 2 dòng mới
    assert raw_lines[0].startswith("epoch,")
    assert all(not line.startswith("epoch,") for line in raw_lines[1:])


def test_csv_logger_validation_errors(tmp_path: Path) -> None:
    """Tham số khởi tạo sai kiểu hoặc epoch không hợp lệ đều ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback("")
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback("   ")
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback(123)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback(tmp_path)  # truyền thư mục thay vì tệp
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback(tmp_path / "ok.csv", append=1)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        CsvLoggerCallback(
            tmp_path / "ok.csv", logger="not_logger"  # type: ignore[arg-type]
        )

    cb = CsvLoggerCallback(tmp_path / "epoch_err.csv")
    cb.on_train_begin()
    for bad_epoch in (0, -1, True, np.bool_(True), "1"):
        with pytest.raises(InvalidConfigError):
            cb.on_epoch_end(bad_epoch, {"train_loss": 0.5})  # type: ignore[arg-type]
