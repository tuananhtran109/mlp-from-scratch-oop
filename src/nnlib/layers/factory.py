"""Nhà máy LayerFactory tạo các lớp mạng theo tên đăng ký (Factory Pattern)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from nnlib.exceptions import InvalidConfigError
from nnlib.initializers import (
    HeInitializer,
    IInitializer,
    XavierInitializer,
    ZerosInitializer,
)
from nnlib.layers.activations import ReLU, Sigmoid, Softmax, Tanh
from nnlib.layers.base import Layer
from nnlib.layers.dense import Dense
from nnlib.layers.dropout import Dropout
from nnlib.layers.sequential import Sequential

L = TypeVar("L", bound=Layer)


class LayerFactory:
    """Nhà máy đăng ký và khởi tạo Layer (Vai trò: Creator trong mẫu Factory)."""

    _registry: dict[str, type[Layer]] = {}
    _initializer_registry: dict[str, type[IInitializer]] = {
        "he": HeInitializer,
        "xavier": XavierInitializer,
        "zeros": ZerosInitializer,
    }

    @classmethod
    def register(cls, name: str) -> Callable[[type[L]], type[L]]:
        """Decorator đăng ký một lớp con cụ thể của Layer theo tên chuỗi."""
        if not isinstance(name, str) or not name.strip():
            raise InvalidConfigError(
                f"Tên đăng ký lớp phải là chuỗi không rỗng, nhận được {name!r}."
            )
        key = name.strip().lower()

        def decorator(layer_cls: type[L]) -> type[L]:
            if (
                not isinstance(layer_cls, type)
                or not issubclass(layer_cls, Layer)
                or inspect.isabstract(layer_cls)
            ):
                raise InvalidConfigError(
                    f"Chỉ có thể đăng ký lớp con cụ thể của Layer, "
                    f"nhận được {layer_cls!r}."
                )
            existing = cls._registry.get(key)
            if existing is not None and existing is not layer_cls:
                raise InvalidConfigError(
                    f"Tên lớp '{key}' đã được đăng ký cho {existing.__name__}."
                )
            cls._registry[key] = layer_cls
            return layer_cls

        return decorator

    @classmethod
    def get_layer_class(cls, layer_type: str) -> type[Layer]:
        """Tra cứu lớp Layer đã đăng ký theo tên chuỗi."""
        if not isinstance(layer_type, str) or not layer_type.strip():
            raise InvalidConfigError(
                f"Tên loại lớp phải là chuỗi không rỗng, nhận được {layer_type!r}."
            )
        key = layer_type.strip().lower()
        layer_cls = cls._registry.get(key)
        if layer_cls is None:
            available = ", ".join(sorted(cls._registry))
            raise InvalidConfigError(
                f"Loại lớp không được hỗ trợ: {layer_type!r}. "
                f"Các lớp hợp lệ: [{available}]."
            )
        return layer_cls

    @classmethod
    def available_types(cls) -> list[str]:
        """Trả về danh sách tên các loại lớp đã đăng ký (đã sắp xếp)."""
        return sorted(cls._registry.keys())

    @classmethod
    def get_type_name(cls, layer_cls: type[Layer]) -> str:
        """Tra cứu tên đăng ký trong Factory ứng với một lớp Layer cụ thể."""
        for name, registered_cls in cls._registry.items():
            if registered_cls is layer_cls:
                return name
        raise InvalidConfigError(
            f"Lớp '{layer_cls.__name__}' chưa được đăng ký trong LayerFactory."
        )

    @classmethod
    def _resolve_initializer(
        cls,
        spec: object,
        seed: int | None = None,
    ) -> IInitializer:
        """Chuyển tên chiến lược khởi tạo ('he', 'xavier', 'zeros') thành object."""
        if isinstance(spec, IInitializer):
            if seed is not None:
                raise InvalidConfigError(
                    "Không thể truyền thêm 'init_seed' khi đã truyền sẵn IInitializer."
                )
            return spec
        if not isinstance(spec, str) or not spec.strip():
            raise InvalidConfigError(
                "Chiến lược khởi tạo phải là chuỗi tên hoặc IInitializer, "
                f"nhận {spec!r}."
            )
        key = spec.strip().lower()
        init_cls = cls._initializer_registry.get(key)
        if init_cls is None:
            available = ", ".join(sorted(cls._initializer_registry))
            raise InvalidConfigError(
                f"Chiến lược khởi tạo không hợp lệ: {spec!r}. Hỗ trợ: [{available}]."
            )
        return init_cls(seed=seed)

    @classmethod
    def _prepare_kwargs(
        cls,
        layer_cls: type[Layer],
        raw_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Chuẩn hóa các tham số cấu hình (như ``init`` -> ``weight_initializer``)."""
        kwargs = dict(raw_kwargs)
        accepted_params = inspect.signature(layer_cls.__init__).parameters

        if "init" in kwargs:
            if "weight_initializer" in kwargs:
                raise InvalidConfigError(
                    "Không truyền đồng thời cả 'init' và 'weight_initializer'."
                )
            init_spec = kwargs.pop("init")
            init_seed = kwargs.pop("init_seed", None)
            if "seed" in kwargs and "seed" not in accepted_params and init_seed is None:
                init_seed = kwargs.pop("seed")
            kwargs["weight_initializer"] = cls._resolve_initializer(
                init_spec, seed=init_seed
            )
        elif isinstance(kwargs.get("weight_initializer"), str):
            init_seed = kwargs.pop("init_seed", None)
            kwargs["weight_initializer"] = cls._resolve_initializer(
                kwargs["weight_initializer"], seed=init_seed
            )
        elif "init_seed" in kwargs:
            raise InvalidConfigError(
                "Tham số 'init_seed' chỉ dùng kèm khi cấu hình 'init' dạng chuỗi."
            )

        if "bias_init" in kwargs:
            if "bias_initializer" in kwargs:
                raise InvalidConfigError(
                    "Không truyền đồng thời cả 'bias_init' và 'bias_initializer'."
                )
            kwargs["bias_initializer"] = cls._resolve_initializer(
                kwargs.pop("bias_init")
            )
        elif isinstance(kwargs.get("bias_initializer"), str):
            kwargs["bias_initializer"] = cls._resolve_initializer(
                kwargs["bias_initializer"]
            )

        return kwargs

    @classmethod
    def create(cls, layer_type: str, **kwargs: Any) -> Layer:
        """Tạo một đối tượng Layer từ tên loại lớp và tham số khởi tạo."""
        layer_cls = cls.get_layer_class(layer_type)
        resolved_kwargs = cls._prepare_kwargs(layer_cls, kwargs)
        try:
            return layer_cls(**resolved_kwargs)
        except TypeError as exc:
            raise InvalidConfigError(
                f"Tham số khởi tạo không hợp lệ cho lớp '{layer_type}': {exc}"
            ) from exc

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Layer:
        """Tạo một đối tượng Layer từ từ điển cấu hình có khóa ``type``."""
        if not isinstance(config, Mapping):
            raise InvalidConfigError(
                f"Cấu hình lớp phải là ánh xạ (dict), nhận {type(config).__name__}."
            )
        if "type" not in config:
            raise InvalidConfigError("Cấu hình lớp thiếu khóa bắt buộc 'type'.")

        layer_type = config["type"]
        params = {key: val for key, val in config.items() if key != "type"}
        if not all(isinstance(key, str) for key in params):
            raise InvalidConfigError("Tên tham số cấu hình lớp phải là chuỗi.")
        return cls.create(layer_type, **params)


LayerFactory.register("dense")(Dense)
LayerFactory.register("relu")(ReLU)
LayerFactory.register("sigmoid")(Sigmoid)
LayerFactory.register("tanh")(Tanh)
LayerFactory.register("softmax")(Softmax)
LayerFactory.register("dropout")(Dropout)
LayerFactory.register("sequential")(Sequential)
