"""Lớp ModelBuilder dựng mô hình Sequential từng bước và từ cấu hình JSON."""

from __future__ import annotations

import inspect
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.layers.base import Layer
from nnlib.layers.dense import Dense
from nnlib.layers.factory import LayerFactory
from nnlib.layers.sequential import Sequential


class ModelBuilder:
    """Xây dựng mô hình Sequential từng bước và kiểm tra khớp kích thước (R5)."""

    def __init__(
        self,
        input_dim: numbers.Integral | None = None,
        name: str | None = None,
    ) -> None:
        """Khởi tạo ModelBuilder với số chiều đầu vào tùy chọn input_dim."""
        resolved_dim: int | None = None
        if input_dim is not None:
            if (
                isinstance(input_dim, (bool, np.bool_))
                or not isinstance(input_dim, numbers.Integral)
                or int(input_dim) <= 0
            ):
                raise InvalidConfigError(
                    f"input_dim phải là số nguyên dương hoặc None, nhận {input_dim!r}."
                )
            resolved_dim = int(input_dim)

        self._input_dim: int | None = resolved_dim
        self._current_dim: int | None = resolved_dim
        self._name: str | None = name
        self._layers: list[Layer] = []

    @property
    def input_dim(self) -> int | None:
        """Trả về số chiều đầu vào đã cấu hình ban đầu (hoặc None)."""
        return self._input_dim

    @property
    def current_dim(self) -> int | None:
        """Trả về số chiều đầu ra hiện tại sau lớp cuối cùng đã thêm."""
        return self._current_dim

    @property
    def layers(self) -> list[Layer]:
        """Trả về bản sao danh sách các lớp đã thêm vào builder."""
        return list(self._layers)

    @classmethod
    def _validate_and_advance_dim(
        cls,
        layer: Layer,
        expected_dim: int | None,
    ) -> int | None:
        """Kiểm tra khớp kích thước đầu vào/ra theo quy tắc R5 và trả về chiều mới."""
        if isinstance(layer, Dense):
            if expected_dim is not None and layer.in_features != expected_dim:
                raise ShapeMismatchError(
                    f"Lệch kích thước tại lớp '{layer.name}': đầu ra trước là "
                    f"{expected_dim} nhưng in_features={layer.in_features}."
                )
            return layer.out_features

        if isinstance(layer, Sequential):
            if not layer.layers:
                raise InvalidConfigError(
                    "Không thể thêm Sequential rỗng vào ModelBuilder."
                )
            dim = expected_dim
            for sub_layer in layer.layers:
                dim = cls._validate_and_advance_dim(sub_layer, dim)
            return dim

        return expected_dim

    def _create_layer(self, layer_type: str, params: dict[str, Any]) -> Layer:
        """Tạo lớp qua LayerFactory và tự điền in_features nếu được bỏ qua."""
        layer_cls = LayerFactory.get_layer_class(layer_type)
        init_params = inspect.signature(layer_cls.__init__).parameters
        if (
            "in_features" in init_params
            and "in_features" not in params
            and self._current_dim is not None
        ):
            params["in_features"] = self._current_dim
        return LayerFactory.create(layer_type, **params)

    def add(
        self,
        layer_or_type: Layer | str | Mapping[str, Any],
        **kwargs: Any,
    ) -> ModelBuilder:
        """Thêm một Layer (hoặc tên/cấu hình lớp qua LayerFactory) và kiểm tra R5."""
        # Rule R5
        if isinstance(layer_or_type, Layer):
            if kwargs:
                raise InvalidConfigError(
                    "Không truyền thêm tham số từ khóa khi truyền trực tiếp Layer."
                )
            layer = layer_or_type
        elif isinstance(layer_or_type, Mapping):
            if kwargs:
                raise InvalidConfigError(
                    "Không truyền thêm tham số từ khóa khi truyền từ điển cấu hình lớp."
                )
            if "type" not in layer_or_type:
                raise InvalidConfigError("Cấu hình lớp thiếu khóa bắt buộc 'type'.")
            layer_type = layer_or_type["type"]
            params = {k: v for k, v in layer_or_type.items() if k != "type"}
            if not all(isinstance(k, str) for k in params):
                raise InvalidConfigError("Tên tham số cấu hình lớp phải là chuỗi.")
            layer = self._create_layer(layer_type, params)
        elif isinstance(layer_or_type, str):
            layer = self._create_layer(layer_or_type, dict(kwargs))
        else:
            raise InvalidConfigError(
                "ModelBuilder.add nhận Layer, tên lớp (str) hoặc cấu hình (dict), "
                f"nhận được {layer_or_type!r}."
            )

        next_dim = self._validate_and_advance_dim(layer, self._current_dim)
        self._layers.append(layer)
        self._current_dim = next_dim
        return self

    def build(self) -> Sequential:
        """Kiểm tra lại chuỗi kích thước và trả về mô hình Sequential hoàn chỉnh."""
        # Rule R5
        if not self._layers:
            raise InvalidConfigError(
                "ModelBuilder chưa có lớp nào để xây dựng mô hình Sequential."
            )
        dim = self._input_dim
        for layer in self._layers:
            dim = self._validate_and_advance_dim(layer, dim)
        return Sequential(self._layers, name=self._name)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        input_dim: numbers.Integral | None = None,
        name: str | None = None,
    ) -> Sequential:
        """Dựng mô hình Sequential từ cấu hình tổng, ``model`` dict hoặc list lớp."""
        layers_cfg: Any
        if isinstance(config, Mapping):
            model_section = config.get("model") if "model" in config else config
            if not isinstance(model_section, Mapping):
                raise InvalidConfigError("Mục 'model' trong cấu hình phải là một dict.")
            layers_cfg = model_section.get("layers")
        elif isinstance(config, Sequence) and not isinstance(config, (str, bytes)):
            layers_cfg = config
        else:
            raise InvalidConfigError(
                "Cấu hình mô hình phải là dict hoặc danh sách các dict mô tả lớp."
            )

        if (
            isinstance(layers_cfg, (str, bytes))
            or not isinstance(layers_cfg, Sequence)
            or len(layers_cfg) == 0
        ):
            raise InvalidConfigError(
                "Danh sách 'layers' trong cấu hình phải là chuỗi không rỗng."
            )

        builder = cls(input_dim=input_dim, name=name)
        for idx, layer_cfg in enumerate(layers_cfg):
            if not isinstance(layer_cfg, Mapping):
                raise InvalidConfigError(
                    f"Cấu hình lớp tại vị trí {idx} phải là dict, nhận {layer_cfg!r}."
                )
            builder.add(layer_cfg)
        return builder.build()
