"""Các hàm tiện ích dùng chung cho tầng điều khiển (controllers) của digitapp."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from digitapp.common.paths import resource_path
from digitapp.config.app_config import AppConfig
from digitapp.exceptions import DataFormatError
from nnlib.exceptions import InvalidConfigError
from nnlib.io import NpzModelRepository
from nnlib.losses import CrossEntropyLoss, ILossFunction, MSELoss
from nnlib.models import IModelRepository

_LOSS_REGISTRY: dict[str, type[ILossFunction]] = {
    "cross_entropy": CrossEntropyLoss,
    "mse": MSELoss,
}

_IDX_PREFIXES: dict[str, str] = {
    "train": "train",
    "test": "t10k",
}


def validate_positive_int(value: object, name: str) -> int:
    """Kiểm tra giá trị là số nguyên dương (loại trừ bool) và trả về int."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise InvalidConfigError(
            f"Tham số {name} phải là số nguyên dương, nhận được: {value!r}."
        )
    return int(value)


def resolve_loss(loss_name: str) -> ILossFunction:
    """Tạo thực thể hàm mất mát từ tên cấu hình (cross_entropy hoặc mse)."""
    if not isinstance(loss_name, str) or not loss_name.strip():
        raise InvalidConfigError(
            f"Tên hàm mất mát phải là chuỗi không rỗng, nhận được: {loss_name!r}."
        )
    key = loss_name.strip().lower()
    loss_cls = _LOSS_REGISTRY.get(key)
    if loss_cls is None:
        supported = ", ".join(sorted(_LOSS_REGISTRY))
        raise InvalidConfigError(
            f"Hàm mất mát không được hỗ trợ: {loss_name!r}. Hỗ trợ: [{supported}]."
        )
    return loss_cls()


def find_idx_pair(raw_dir: str | Path, split: str) -> tuple[Path, Path]:
    """Tìm cặp tệp IDX (.gz ưu tiên hoặc không nén) cho tập train hoặc test."""
    if split not in _IDX_PREFIXES:
        raise InvalidConfigError(
            f"split chỉ hỗ trợ 'train' hoặc 'test', nhận được: {split!r}."
        )
    if not isinstance(raw_dir, (str, Path)) or (
        isinstance(raw_dir, str) and not raw_dir.strip()
    ):
        raise InvalidConfigError(
            f"Đường dẫn thư mục dữ liệu phải hợp lệ, nhận được: {raw_dir!r}."
        )

    prefix = _IDX_PREFIXES[split]
    resolved_dir = resource_path(raw_dir)
    candidates = (
        (f"{prefix}-images-idx3-ubyte.gz", f"{prefix}-labels-idx1-ubyte.gz"),
        (f"{prefix}-images-idx3-ubyte", f"{prefix}-labels-idx1-ubyte"),
    )
    for img_name, lbl_name in candidates:
        img_path = resolved_dir / img_name
        lbl_path = resolved_dir / lbl_name
        if img_path.is_file() and lbl_path.is_file():
            return img_path, lbl_path

    raise DataFormatError(
        f"Không tìm thấy dữ liệu MNIST '{split}' trong '{resolved_dir}'. "
        "Hãy chạy 'python scripts/download_mnist.py' hoặc kiểm tra đường dẫn."
    )


def resolve_idx_paths(
    raw_dir: str | Path,
    split: str,
    images_path: str | Path | None = None,
    labels_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Xác định cặp tệp IDX từ đường dẫn tường minh hoặc thư mục raw_dir."""
    if (images_path is None) != (labels_path is None):
        raise InvalidConfigError(
            "Phải truyền đồng thời cả images_path và labels_path hoặc để cả hai None."
        )
    if images_path is not None and labels_path is not None:
        return resource_path(images_path), resource_path(labels_path)
    return find_idx_pair(raw_dir, split=split)


def load_app_config(
    config: AppConfig | Mapping[str, Any] | str | Path | None,
) -> AppConfig:
    """Nạp và xác thực AppConfig từ đối tượng có sẵn, từ điển hoặc đường dẫn."""
    if config is None or isinstance(config, (str, Path)):
        app_cfg = AppConfig(config)
        app_cfg.load()
        return app_cfg
    if isinstance(config, AppConfig):
        _ = config.values
        return config
    if isinstance(config, Mapping):
        return AppConfig.from_dict(config)
    raise InvalidConfigError(
        "config phải là AppConfig, dict, đường dẫn hoặc None, "
        f"nhận được: {config!r}."
    )


def resolve_repo_target(repository: IModelRepository, path: str | Path) -> str:
    """Chuẩn hóa đường dẫn mô hình theo cấu hình repository và resource_path."""
    if not isinstance(path, (str, Path)):
        raise InvalidConfigError(
            f"Đường dẫn mô hình phải là str hoặc Path, nhận được: {path!r}."
        )
    raw = str(path).strip()
    if not raw:
        raise InvalidConfigError("Đường dẫn mô hình không được để trống.")

    if isinstance(repository, NpzModelRepository) and repository.base_path is None:
        return str(resource_path(raw))
    return raw
