"""Callback mở rộng ghi lịch sử chỉ số huấn luyện ra tệp CSV."""

from __future__ import annotations

import csv
import logging
import numbers
from pathlib import Path
from typing import Any

import numpy as np

from nnlib.exceptions import InvalidConfigError
from nnlib.training.callbacks import ICallback

_PREFERRED_METRIC_ORDER: tuple[str, ...] = (
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "elapsed_s",
)


class CsvLoggerCallback(ICallback):
    """Ghi nhật ký chỉ số từng epoch ra tệp CSV (Vai trò: Concrete Observer).

    Thuộc tính:
        _trainer (Trainer | None): Tham chiếu Trainer kế thừa từ ``ICallback``.
        _filepath (Path): Đường dẫn tới tệp CSV lưu chỉ số huấn luyện.
        _append (bool): Nếu True thì nối tiếp vào tệp hiện có, ngược lại ghi đè.
        _fieldnames (list[str] | None): Thứ tự danh sách cột của bảng CSV.
        _rows_written (int): Số dòng epoch đã ghi trong lần huấn luyện gần nhất.
        _logger (logging.Logger): Bộ ghi log chuẩn báo trạng thái xuất CSV.
    """

    def __init__(
        self,
        filepath: str | Path,
        append: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        """Khởi tạo CsvLoggerCallback với đường dẫn tệp CSV và chế độ ghi."""
        super().__init__()
        if not isinstance(filepath, (str, Path)):
            raise InvalidConfigError(
                f"filepath phải là chuỗi hoặc Path, nhận được: {filepath!r}."
            )
        raw_path = str(filepath).strip()
        if not raw_path:
            raise InvalidConfigError("filepath không được để trống.")
        if Path(raw_path).exists() and Path(raw_path).is_dir():
            raise InvalidConfigError(
                f"filepath phải trỏ tới tệp CSV, nhận thư mục: '{raw_path}'."
            )
        if not isinstance(append, bool):
            raise InvalidConfigError(
                f"Tham số append phải là kiểu bool, nhận được: {append!r}."
            )
        if logger is not None and not isinstance(logger, logging.Logger):
            raise InvalidConfigError(
                f"logger phải là logging.Logger hoặc None, nhận được: {logger!r}."
            )

        self._filepath: Path = Path(raw_path)
        self._append: bool = append
        self._fieldnames: list[str] | None = None
        self._rows_written: int = 0
        self._logger: logging.Logger = (
            logger if logger is not None else logging.getLogger("nnlib.training")
        )

    @property
    def filepath(self) -> Path:
        """Trả về đường dẫn tệp CSV đích."""
        return self._filepath

    @property
    def append(self) -> bool:
        """Trả về True nếu đang bật chế độ ghi nối tiếp vào tệp CSV cũ."""
        return self._append

    @property
    def fieldnames(self) -> list[str] | None:
        """Trả về bản sao danh sách cột hiện tại của tệp CSV hoặc None."""
        return list(self._fieldnames) if self._fieldnames is not None else None

    @property
    def rows_written(self) -> int:
        """Trả về số dòng epoch đã ghi trong phiên huấn luyện hiện tại."""
        return self._rows_written

    @staticmethod
    def _build_fieldnames(logs: dict[str, Any] | None) -> list[str]:
        """Xác định thứ tự cột ổn định bắt đầu bằng ``epoch``."""
        if not logs:
            return ["epoch"]
        keys = [str(key) for key in logs if str(key) != "epoch"]
        ordered = [key for key in _PREFERRED_METRIC_ORDER if key in keys]
        remaining = sorted(key for key in keys if key not in _PREFERRED_METRIC_ORDER)
        return ["epoch", *ordered, *remaining]

    def _read_existing_header(self) -> list[str] | None:
        """Đọc dòng tiêu đề có sẵn khi nối tiếp vào tệp CSV không rỗng."""
        if not self._filepath.is_file() or self._filepath.stat().st_size == 0:
            return None
        with self._filepath.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
        if not header:
            return None
        return header

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Chuẩn bị thư mục đích và làm mới tệp khi bắt đầu phiên huấn luyện."""
        self._rows_written = 0
        self._fieldnames = None
        self._filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self._append and self._filepath.exists():
            self._filepath.write_text("", encoding="utf-8")

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Ghi một dòng kết quả chỉ số của epoch hiện tại vào tệp CSV."""
        if (
            isinstance(epoch, (bool, np.bool_))
            or not isinstance(epoch, numbers.Integral)
            or int(epoch) <= 0
        ):
            raise InvalidConfigError(
                f"Chỉ số epoch phải là số nguyên dương, nhận được: {epoch!r}."
            )

        epoch_num = int(epoch)
        row_data: dict[str, Any] = {"epoch": epoch_num}
        if logs is not None:
            for key, value in logs.items():
                row_data[str(key)] = value

        need_header = False
        if self._fieldnames is None:
            existing_header = self._read_existing_header() if self._append else None
            if existing_header is not None:
                self._fieldnames = existing_header
            else:
                self._fieldnames = self._build_fieldnames(logs)
                need_header = True

        self._filepath.parent.mkdir(parents=True, exist_ok=True)
        with self._filepath.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=self._fieldnames,
                extrasaction="ignore",
            )
            if need_header:
                writer.writeheader()
            writer.writerow(row_data)

        self._rows_written += 1

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Ghi log thông báo số dòng CSV đã lưu khi kết thúc huấn luyện."""
        self._logger.info(
            "CsvLoggerCallback: đã ghi %d dòng vào '%s'.",
            self._rows_written,
            self._filepath.name,
        )
