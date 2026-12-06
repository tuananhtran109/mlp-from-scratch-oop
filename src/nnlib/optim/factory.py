"""Nhà máy OptimizerFactory tạo thuật toán tối ưu theo tên (Factory Pattern)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from nnlib.exceptions import InvalidConfigError
from nnlib.optim.adam import Adam
from nnlib.optim.base import IOptimizer
from nnlib.optim.sgd import SGD

OptT = TypeVar("OptT", bound=IOptimizer)


class OptimizerFactory:
    """Nhà máy đăng ký và khởi tạo IOptimizer (Vai trò: Creator trong mẫu Factory).

    Thuộc tính:
        _registry (dict[str, type[IOptimizer]]): Bảng ánh xạ tên optimizer
            (chữ thường) sang lớp cài đặt cụ thể kế thừa ``IOptimizer``.
    """

    _registry: dict[str, type[IOptimizer]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[OptT]], type[OptT]]:
        """Decorator đăng ký một lớp con cụ thể của IOptimizer theo tên chuỗi."""
        if not isinstance(name, str) or not name.strip():
            raise InvalidConfigError(
                f"Tên đăng ký optimizer phải là chuỗi không rỗng, nhận được {name!r}."
            )
        key = name.strip().lower()

        def decorator(optimizer_cls: type[OptT]) -> type[OptT]:
            if (
                not isinstance(optimizer_cls, type)
                or not issubclass(optimizer_cls, IOptimizer)
                or inspect.isabstract(optimizer_cls)
            ):
                raise InvalidConfigError(
                    "Chỉ có thể đăng ký lớp con cụ thể của IOptimizer, "
                    f"nhận được {optimizer_cls!r}."
                )
            existing = cls._registry.get(key)
            if existing is not None and existing is not optimizer_cls:
                raise InvalidConfigError(
                    f"Tên optimizer '{key}' đã được đăng ký cho {existing.__name__}."
                )
            cls._registry[key] = optimizer_cls
            return optimizer_cls

        return decorator

    @classmethod
    def get_optimizer_class(cls, optimizer_name: str) -> type[IOptimizer]:
        """Tra cứu lớp IOptimizer đã đăng ký theo tên chuỗi."""
        if not isinstance(optimizer_name, str) or not optimizer_name.strip():
            raise InvalidConfigError(
                "Tên loại optimizer phải là chuỗi không rỗng, "
                f"nhận được {optimizer_name!r}."
            )
        key = optimizer_name.strip().lower()
        optimizer_cls = cls._registry.get(key)
        if optimizer_cls is None:
            available = ", ".join(sorted(cls._registry))
            raise InvalidConfigError(
                f"Optimizer không được hỗ trợ: {optimizer_name!r}. "
                f"Các optimizer hợp lệ: [{available}]."
            )
        return optimizer_cls

    @classmethod
    def available_types(cls) -> list[str]:
        """Trả về danh sách tên các optimizer đã đăng ký (đã sắp xếp)."""
        return sorted(cls._registry.keys())

    @classmethod
    def get_type_name(cls, optimizer_cls: type[IOptimizer]) -> str:
        """Tra cứu tên đăng ký trong Factory ứng với một lớp IOptimizer cụ thể."""
        for name, registered_cls in cls._registry.items():
            if registered_cls is optimizer_cls:
                return name
        raise InvalidConfigError(
            f"Lớp '{optimizer_cls.__name__}' chưa được đăng ký trong OptimizerFactory."
        )

    @classmethod
    def create(cls, optimizer_name: str, **kwargs: Any) -> IOptimizer:
        """Tạo đối tượng IOptimizer từ tên đăng ký và tham số khởi tạo."""
        optimizer_cls = cls.get_optimizer_class(optimizer_name)
        try:
            return optimizer_cls(**kwargs)
        except TypeError as exc:
            raise InvalidConfigError(
                f"Tham số khởi tạo không hợp lệ cho optimizer '{optimizer_name}': {exc}"
            ) from exc

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> IOptimizer:
        """Tạo đối tượng IOptimizer từ từ điển cấu hình có khóa ``name``."""
        if not isinstance(config, Mapping):
            raise InvalidConfigError(
                f"Cấu hình optimizer phải là ánh xạ (dict), "
                f"nhận {type(config).__name__}."
            )
        if "name" not in config:
            raise InvalidConfigError("Cấu hình optimizer thiếu khóa bắt buộc 'name'.")

        optimizer_name = config["name"]
        params = {key: val for key, val in config.items() if key != "name"}
        if not all(isinstance(key, str) for key in params):
            raise InvalidConfigError("Tên tham số cấu hình optimizer phải là chuỗi.")
        return cls.create(optimizer_name, **params)


OptimizerFactory.register("sgd")(SGD)
OptimizerFactory.register("adam")(Adam)
