"""Các lớp Callback (Observer) theo dõi và điều khiển quá trình huấn luyện."""

from __future__ import annotations

import logging
import math
import numbers
from abc import ABC
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nnlib.exceptions import InvalidConfigError, StateError
from nnlib.models.repository import IModelRepository

if TYPE_CHECKING:
    from nnlib.training.trainer import Trainer


def _validate_non_empty_str(value: object, name: str) -> str:
    """Kiểm tra chuỗi cấu hình không rỗng và trả về chuỗi đã loại khoảng trắng."""
    if not isinstance(value, str) or not value.strip():
        raise InvalidConfigError(
            f"Tham số {name} phải là chuỗi không rỗng, nhận được: {value!r}."
        )
    return value.strip()


def _extract_monitored_metric(
    logs: dict[str, Any] | None,
    monitor: str,
    owner_name: str,
) -> float:
    """Trích xuất và kiểm tra tính hữu hạn của chỉ số cần theo dõi trong logs."""
    if not isinstance(logs, dict) or monitor not in logs:
        raise InvalidConfigError(
            f"{owner_name}: logs thiếu chỉ số '{monitor}' để theo dõi."
        )
    value = logs[monitor]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise InvalidConfigError(
            f"{owner_name}: chỉ số '{monitor}' phải là số thực, nhận được: {value!r}."
        )
    metric = float(value)
    if not math.isfinite(metric):
        raise InvalidConfigError(
            f"{owner_name}: chỉ số '{monitor}' phải hữu hạn, nhận được: {value!r}."
        )
    return metric


class ICallback(ABC):
    """Giao diện theo dõi sự kiện huấn luyện (Vai trò: Observer trong mẫu Observer).

    Các phương thức sự kiện mặc định là rỗng để lớp con chỉ cần ghi đè những
    mốc thời điểm cần dùng.

    Thuộc tính:
        _trainer (Trainer | None): Tham chiếu tới đối tượng Trainer chủ quản.
    """

    def __init__(self) -> None:
        """Khởi tạo callback với tham chiếu Trainer ban đầu là None."""
        self._trainer: Trainer | None = None

    @property
    def trainer(self) -> Trainer | None:
        """Trả về đối tượng Trainer đang gắn với callback này."""
        return self._trainer

    def set_trainer(self, trainer: Trainer) -> None:
        """Gắn tham chiếu Trainer cho callback khi đăng ký với Subject."""
        self._trainer = trainer

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Xử lý sự kiện ngay trước khi bắt đầu vòng lặp huấn luyện."""

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Xử lý sự kiện ngay sau khi kết thúc mỗi epoch huấn luyện."""

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Xử lý sự kiện ngay sau khi kết thúc toàn bộ quá trình huấn luyện."""


class LoggingCallback(ICallback):
    """Ghi nhật ký quá trình huấn luyện qua logging (Vai trò: Concrete Observer).

    Thuộc tính:
        _trainer (Trainer | None): Tham chiếu Trainer kế thừa từ ``ICallback``.
        _logger (logging.Logger): Bộ ghi nhật ký chuẩn của thư viện ``logging``.
        _level (int): Mức độ log (mặc định ``logging.INFO``).
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        level: int = logging.INFO,
    ) -> None:
        """Khởi tạo LoggingCallback với logger và mức log tùy chọn."""
        super().__init__()
        if logger is not None and not isinstance(logger, logging.Logger):
            raise InvalidConfigError(
                f"logger phải là logging.Logger hoặc None, nhận được: {logger!r}."
            )
        if (
            isinstance(level, (bool, np.bool_))
            or not isinstance(level, (int, np.integer))
            or int(level) < 0
        ):
            raise InvalidConfigError(
                f"Mức log phải là số nguyên không âm, nhận được: {level!r}."
            )
        self._logger: logging.Logger = (
            logger if logger is not None else logging.getLogger("nnlib.training")
        )
        self._level: int = int(level)

    @property
    def logger(self) -> logging.Logger:
        """Trả về đối tượng Logger đang sử dụng."""
        return self._logger

    @property
    def level(self) -> int:
        """Trả về mức độ ghi log hiện tại."""
        return self._level

    @staticmethod
    def _format_logs(logs: dict[str, Any] | None) -> str:
        """Định dạng từ điển chỉ số thành chuỗi dễ đọc cho nhật ký."""
        if not logs:
            return ""
        parts: list[str] = []
        for key, value in logs.items():
            if isinstance(value, float):
                parts.append(f"{key}={value:.4f}")
            else:
                parts.append(f"{key}={value}")
        return ", ".join(parts)

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Ghi log thời điểm bắt đầu huấn luyện."""
        summary = self._format_logs(logs)
        if summary:
            self._logger.log(self._level, "Bắt đầu huấn luyện (%s).", summary)
        else:
            self._logger.log(self._level, "Bắt đầu huấn luyện.")

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Ghi log kết quả loss và độ chính xác sau mỗi epoch."""
        summary = self._format_logs(logs)
        if summary:
            self._logger.log(self._level, "Epoch %d: %s", epoch, summary)
        else:
            self._logger.log(self._level, "Epoch %d hoàn tất.", epoch)

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Ghi log tổng kết khi quá trình huấn luyện kết thúc."""
        summary = self._format_logs(logs)
        if summary:
            self._logger.log(self._level, "Kết thúc huấn luyện (%s).", summary)
        else:
            self._logger.log(self._level, "Kết thúc huấn luyện.")


class EarlyStopping(ICallback):
    """Dừng huấn luyện sớm khi ngừng cải thiện (Vai trò: Concrete Observer).

    Thuộc tính:
        _trainer (Trainer | None): Tham chiếu Trainer kế thừa từ ``ICallback``.
        _patience (int): Số epoch chờ tối đa khi không cải thiện (> 0).
        _min_delta (float): Ngưỡng giảm tối thiểu để tính là cải thiện (>= 0).
        _monitor (str): Tên chỉ số theo dõi trong ``logs`` (mặc định ``val_loss``).
        _restore_best_weights (bool): Có khôi phục trọng số tốt nhất khi kết thúc không.
        _best (float | None): Giá trị tốt nhất đã ghi nhận.
        _best_epoch (int | None): Chỉ số epoch đạt giá trị tốt nhất.
        _wait (int): Số epoch liên tiếp chưa đạt cải thiện mới.
        _best_weights (dict[str, np.ndarray] | None): Bản sao trọng số tốt nhất.
        _restored (bool): Cờ đánh dấu đã khôi phục trọng số tốt nhất hay chưa.
    """

    def __init__(
        self,
        patience: numbers.Integral = 3,
        min_delta: numbers.Real = 0.0,
        monitor: str = "val_loss",
        restore_best_weights: bool = True,
    ) -> None:
        """Khởi tạo EarlyStopping với patience và tùy chọn khôi phục trọng số."""
        super().__init__()
        # Rule R8
        if (
            isinstance(patience, (bool, np.bool_))
            or not isinstance(patience, numbers.Integral)
            or int(patience) <= 0
        ):
            raise InvalidConfigError(
                f"patience phải là số nguyên dương, nhận được: {patience!r}."
            )
        if (
            isinstance(min_delta, (bool, np.bool_))
            or not isinstance(min_delta, numbers.Real)
            or not math.isfinite(float(min_delta))
            or float(min_delta) < 0.0
        ):
            raise InvalidConfigError(
                f"min_delta phải là số thực không âm hữu hạn, nhận được: {min_delta!r}."
            )
        if not isinstance(restore_best_weights, bool):
            raise InvalidConfigError(
                "restore_best_weights phải là kiểu bool, "
                f"nhận được: {restore_best_weights!r}."
            )

        self._patience: int = int(patience)
        self._min_delta: float = float(min_delta)
        self._monitor: str = _validate_non_empty_str(monitor, "monitor")
        self._restore_best_weights: bool = restore_best_weights
        self._best: float | None = None
        self._best_epoch: int | None = None
        self._wait: int = 0
        self._best_weights: dict[str, np.ndarray] | None = None
        self._restored: bool = False

    @property
    def patience(self) -> int:
        """Trả về số epoch chờ tối đa trước khi dừng sớm."""
        return self._patience

    @property
    def min_delta(self) -> float:
        """Trả về ngưỡng cải thiện tối thiểu."""
        return self._min_delta

    @property
    def monitor(self) -> str:
        """Trả về tên chỉ số đang theo dõi."""
        return self._monitor

    @property
    def restore_best_weights(self) -> bool:
        """Trả về True nếu tự động khôi phục trọng số tốt nhất."""
        return self._restore_best_weights

    @property
    def best(self) -> float | None:
        """Trả về giá trị tốt nhất đã ghi nhận (hoặc None nếu chưa có)."""
        return self._best

    @property
    def best_epoch(self) -> int | None:
        """Trả về epoch đạt giá trị tốt nhất (hoặc None nếu chưa có)."""
        return self._best_epoch

    @property
    def wait(self) -> int:
        """Trả về số epoch liên tiếp hiện tại chưa có cải thiện."""
        return self._wait

    def _restore_snapshot(self) -> None:
        """Khôi phục bản sao trọng số tốt nhất vào mô hình nếu chưa khôi phục."""
        if (
            self._restore_best_weights
            and self._best_weights is not None
            and self._trainer is not None
            and not self._restored
        ):
            snapshot = {key: arr.copy() for key, arr in self._best_weights.items()}
            self._trainer.model.load_state_dict(snapshot)
            self._restored = True

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Đặt lại trạng thái theo dõi khi bắt đầu phiên huấn luyện mới."""
        self._best = None
        self._best_epoch = None
        self._wait = 0
        self._best_weights = None
        self._restored = False

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Kiểm tra cải thiện val_loss sau mỗi epoch và dừng sớm khi hết patience."""
        # Rule R8
        if self._trainer is None:
            raise StateError("EarlyStopping: callback chưa được gắn với Trainer.")

        current = _extract_monitored_metric(logs, self._monitor, "EarlyStopping")
        if self._best is None or current < (self._best - self._min_delta):
            self._best = current
            self._best_epoch = epoch
            self._wait = 0
            if self._restore_best_weights:
                self._best_weights = {
                    key: arr.copy()
                    for key, arr in self._trainer.model.state_dict().items()
                }
            return

        self._wait += 1
        if self._wait >= self._patience:
            self._trainer.request_stop()
            self._restore_snapshot()

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Bảo đảm khôi phục trọng số tốt nhất khi kết thúc vòng lặp huấn luyện."""
        # Rule R8
        self._restore_snapshot()


class CheckpointCallback(ICallback):
    """Lưu mô hình qua IModelRepository khi huấn luyện (Vai trò: Concrete Observer).

    Thuộc tính:
        _trainer (Trainer | None): Tham chiếu Trainer kế thừa từ ``ICallback``.
        _repository (IModelRepository): Kho lưu trữ trừu tượng lưu/nạp mô hình.
        _save_path (str): Đường dẫn đích lưu tệp mô hình.
        _monitor (str): Tên chỉ số theo dõi khi ``save_best_only=True``.
        _save_best_only (bool): Chỉ lưu khi chỉ số cải thiện tốt hơn trước.
        _best (float | None): Giá trị tốt nhất đã ghi nhận.
    """

    def __init__(
        self,
        repository: IModelRepository,
        save_path: str | Path,
        monitor: str = "val_loss",
        save_best_only: bool = True,
    ) -> None:
        """Khởi tạo CheckpointCallback với repository và đường dẫn lưu mô hình."""
        super().__init__()
        if not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                "repository phải thực thi IModelRepository, "
                f"nhận được: {repository!r}."
            )
        if not isinstance(save_path, (str, Path)) or not str(save_path).strip():
            raise InvalidConfigError(
                f"save_path phải là đường dẫn không rỗng, nhận được: {save_path!r}."
            )
        if not isinstance(save_best_only, bool):
            raise InvalidConfigError(
                f"save_best_only phải là kiểu bool, nhận được: {save_best_only!r}."
            )

        self._repository: IModelRepository = repository
        self._save_path: str = str(save_path).strip()
        self._monitor: str = _validate_non_empty_str(monitor, "monitor")
        self._save_best_only: bool = save_best_only
        self._best: float | None = None

    @property
    def repository(self) -> IModelRepository:
        """Trả về repository dùng để lưu mô hình."""
        return self._repository

    @property
    def save_path(self) -> str:
        """Trả về đường dẫn đích lưu mô hình."""
        return self._save_path

    @property
    def monitor(self) -> str:
        """Trả về tên chỉ số theo dõi."""
        return self._monitor

    @property
    def save_best_only(self) -> bool:
        """Trả về True nếu chỉ lưu khi chỉ số đạt kỷ lục mới."""
        return self._save_best_only

    @property
    def best(self) -> float | None:
        """Trả về giá trị tốt nhất đã lưu (hoặc None nếu chưa lưu)."""
        return self._best

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Đặt lại giá trị tốt nhất khi bắt đầu huấn luyện mới."""
        self._best = None

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Lưu mô hình ở cuối mỗi epoch hoặc chỉ khi chỉ số theo dõi tốt hơn trước."""
        if self._trainer is None:
            raise StateError("CheckpointCallback: callback chưa được gắn với Trainer.")

        if not self._save_best_only:
            self._repository.save(self._trainer.model, self._save_path)
            return

        current = _extract_monitored_metric(logs, self._monitor, "CheckpointCallback")
        if self._best is None or current < self._best:
            self._best = current
            self._repository.save(self._trainer.model, self._save_path)
