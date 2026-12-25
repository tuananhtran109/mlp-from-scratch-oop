"""Cài đặt NpzModelRepository lưu/nạp mô hình bằng JSON và NumPy .npz."""

from __future__ import annotations

import inspect
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from nnlib.exceptions import InvalidConfigError, ModelFileError, ShapeMismatchError
from nnlib.layers.base import Layer
from nnlib.layers.factory import LayerFactory
from nnlib.layers.sequential import Sequential
from nnlib.models.builder import ModelBuilder
from nnlib.models.repository import IModelRepository


class NpzModelRepository(IModelRepository):
    """Lưu và nạp mô hình dạng ``.json`` + ``.npz`` (Vai trò: ConcreteRepository)."""

    FORMAT_VERSION: int = 1

    def __init__(self, base_path: str | Path | None = None) -> None:
        """Khởi tạo NpzModelRepository với thư mục gốc tùy chọn base_path."""
        resolved_base: Path | None = None
        if base_path is not None:
            if not isinstance(base_path, (str, Path)) or (
                isinstance(base_path, str) and not base_path.strip()
            ):
                raise InvalidConfigError(
                    f"base_path phải là chuỗi không rỗng hoặc Path, nhận {base_path!r}."
                )
            resolved_base = Path(base_path)
        self._base_path: Path | None = resolved_base

    @property
    def base_path(self) -> Path | None:
        """Trả về thư mục gốc mặc định cho đường dẫn tương đối (hoặc None)."""
        return self._base_path

    def _resolve_paths(self, path: str | Path) -> tuple[Path, Path]:
        """Chuẩn hóa đường dẫn đầu vào thành cặp tệp (.json, .npz)."""
        if not isinstance(path, (str, Path)):
            raise ModelFileError(
                f"Đường dẫn mô hình phải là chuỗi hoặc Path, nhận {path!r}."
            )
        raw_str = str(path).strip()
        if not raw_str:
            raise ModelFileError("Đường dẫn mô hình không được để trống.")

        target = Path(raw_str)
        if not target.is_absolute() and self._base_path is not None:
            target = self._base_path / target

        if target.exists() and target.is_dir():
            raise ModelFileError(
                f"Đường dẫn mô hình phải trỏ tới tệp, nhận thư mục: {target}"
            )

        stem_path = (
            target.with_suffix("")
            if target.suffix.lower() in {".json", ".npz"}
            else target
        )
        return Path(f"{stem_path}.json"), Path(f"{stem_path}.npz")

    @classmethod
    def _serialize_layer(cls, layer: Layer) -> dict[str, Any]:
        """Chuyển cấu trúc Layer (và các lớp con nếu là Sequential) sang JSON dict."""
        try:
            layer_type = LayerFactory.get_type_name(type(layer))
        except InvalidConfigError as exc:
            raise ModelFileError(str(exc)) from exc

        if isinstance(layer, Sequential):
            if not layer.layers:
                raise ModelFileError("Không thể lưu mô hình Sequential rỗng.")
            return {
                "type": layer_type,
                "name": layer.name,
                "training": layer.training,
                "layers": [cls._serialize_layer(child) for child in layer.layers],
            }

        spec: dict[str, Any] = {
            "type": layer_type,
            "training": layer.training,
        }
        sig = inspect.signature(type(layer).__init__)
        for param_name in sig.parameters:
            if param_name in {"self", "weight_initializer", "bias_initializer"}:
                continue
            if param_name == "dtype":
                params = layer.parameters()
                if params:
                    spec["dtype"] = str(params[0].dtype)
                continue
            if hasattr(layer, param_name):
                val = getattr(layer, param_name)
                if val is None or isinstance(val, (bool, int, float, str)):
                    spec[param_name] = val
                elif isinstance(val, np.integer):
                    spec[param_name] = int(val)
                elif isinstance(val, np.floating):
                    spec[param_name] = float(val)
        return spec

    @classmethod
    def _deserialize_layer(cls, spec: Mapping[str, Any]) -> Layer:
        """Dựng lại đối tượng Layer từ cấu hình JSON thông qua LayerFactory."""
        if not isinstance(spec, Mapping):
            raise ModelFileError("Đặc tả kiến trúc lớp trong tệp JSON không hợp lệ.")

        config = dict(spec)
        training = config.pop("training", True)
        if not isinstance(training, bool):
            raise ModelFileError(
                f"Trường 'training' phải là bool, nhận được {training!r}."
            )

        layer_type = config.get("type")
        if not isinstance(layer_type, str) or not layer_type.strip():
            raise ModelFileError("Đặc tả lớp trong tệp JSON thiếu khóa 'type' hợp lệ.")

        if layer_type.strip().lower() == "sequential":
            child_specs = config.get("layers")
            if not isinstance(child_specs, list) or not child_specs:
                raise ModelFileError(
                    "Khối Sequential trong tệp JSON phải có 'layers' khác rỗng."
                )
            seq_name = config.get("name")
            if seq_name is not None and not isinstance(seq_name, str):
                raise ModelFileError("Tên lớp Sequential trong tệp JSON phải là chuỗi.")

            children = [cls._deserialize_layer(child) for child in child_specs]
            builder = ModelBuilder(name=seq_name)
            for child in children:
                builder.add(child)
            layer: Layer = builder.build()
        else:
            try:
                layer = LayerFactory.from_config(config)
            except InvalidConfigError as exc:
                raise ModelFileError(
                    f"Cấu hình lớp trong tệp mô hình không hợp lệ: {exc}"
                ) from exc

        if not training:
            layer.eval()
        return layer

    def save(self, model: Layer, path: str | Path) -> None:
        """Lưu kiến trúc JSON và trọng số .npz một cách nguyên tử."""
        if not isinstance(model, Layer):
            raise ModelFileError(
                f"Đối tượng lưu phải kế thừa Layer, nhận được {model!r}."
            )

        json_path, npz_path = self._resolve_paths(path)
        arch = self._serialize_layer(model)
        state = model.state_dict()
        parameters_meta = {
            key: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            for key, arr in state.items()
        }
        metadata = {
            "format_version": self.FORMAT_VERSION,
            "architecture": arch,
            "parameters": parameters_meta,
        }

        try:
            json_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ModelFileError(
                f"Không thể tạo thư mục lưu mô hình '{json_path.parent}': {exc}"
            ) from exc

        token = uuid4().hex
        tmp_json = json_path.parent / f".{json_path.name}.{token}.tmp"
        tmp_npz = npz_path.parent / f".{npz_path.name}.{token}.tmp"
        try:
            with open(tmp_json, "w", encoding="utf-8") as json_file:
                json.dump(metadata, json_file, indent=2, ensure_ascii=False)
            with open(tmp_npz, "wb") as npz_file:
                np.savez(npz_file, **state)

            tmp_json.replace(json_path)
            tmp_npz.replace(npz_path)
        except OSError as exc:
            raise ModelFileError(f"Lỗi khi ghi tệp mô hình '{path}': {exc}") from exc
        finally:
            for tmp_file in (tmp_json, tmp_npz):
                if tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)

    @staticmethod
    def _validate_param_metadata(
        params_meta: Mapping[str, Any],
        expected_state: dict[str, np.ndarray],
    ) -> None:
        """Kiểm tra danh sách và shape tham số ghi trong JSON khớp với mô hình."""
        if set(params_meta.keys()) != set(expected_state.keys()):
            raise ModelFileError(
                "Danh sách tham số trong tệp JSON không khớp kiến trúc mô hình."
            )

        for key, expected_arr in expected_state.items():
            entry = params_meta.get(key)
            if not isinstance(entry, Mapping):
                raise ModelFileError(
                    f"Thông tin tham số '{key}' trong JSON không hợp lệ."
                )
            raw_shape = entry.get("shape")
            if not isinstance(raw_shape, list) or any(
                isinstance(dim, bool) or not isinstance(dim, int) for dim in raw_shape
            ):
                raise ModelFileError(
                    f"Shape tham số '{key}' trong JSON không hợp lệ: {raw_shape!r}."
                )
            meta_shape = tuple(raw_shape)
            if meta_shape != expected_arr.shape:
                raise ShapeMismatchError(
                    f"Tham số '{key}': shape trong JSON {meta_shape} "
                    f"khác cấu hình lớp {expected_arr.shape}."
                )

    def load(self, path: str | Path) -> Layer:
        """Nạp mô hình từ cặp tệp .json + .npz và kiểm tra toàn vẹn (R6)."""
        # Rule R6
        json_path, npz_path = self._resolve_paths(path)
        if not json_path.is_file():
            raise ModelFileError(f"Không tìm thấy tệp kiến trúc mô hình: {json_path}")
        if not npz_path.is_file():
            raise ModelFileError(f"Không tìm thấy tệp trọng số mô hình: {npz_path}")

        try:
            with open(json_path, encoding="utf-8") as json_file:
                metadata = json.load(json_file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelFileError(
                f"Không thể đọc tệp kiến trúc JSON '{json_path}': {exc}"
            ) from exc

        if not isinstance(metadata, dict):
            raise ModelFileError("Nội dung tệp JSON mô hình phải là một object.")

        version = metadata.get("format_version")
        if isinstance(version, bool) or version != self.FORMAT_VERSION:
            raise ModelFileError(
                f"Phiên bản định dạng mô hình không được hỗ trợ: {version!r} "
                f"(kỳ vọng {self.FORMAT_VERSION})."
            )

        arch = metadata.get("architecture")
        params_meta = metadata.get("parameters")
        if not isinstance(arch, Mapping) or not isinstance(params_meta, Mapping):
            raise ModelFileError(
                "Tệp JSON mô hình thiếu khóa 'architecture' hoặc 'parameters' hợp lệ."
            )

        model = self._deserialize_layer(arch)
        expected_state = model.state_dict()
        self._validate_param_metadata(params_meta, expected_state)

        loaded_state: dict[str, np.ndarray] = {}
        try:
            with np.load(npz_path, allow_pickle=False) as npz_data:
                if set(npz_data.files) != set(expected_state.keys()):
                    raise ModelFileError(
                        "Tập khóa trọng số trong tệp .npz không khớp kiến trúc mô hình."
                    )
                for key, expected_arr in expected_state.items():
                    arr = np.asarray(npz_data[key])
                    if arr.shape != expected_arr.shape:
                        raise ShapeMismatchError(
                            f"Trọng số '{key}' trong .npz có shape {arr.shape}, "
                            f"không khớp cấu hình {expected_arr.shape}."
                        )
                    if arr.dtype != expected_arr.dtype:
                        raise ModelFileError(
                            f"Trọng số '{key}' trong .npz có dtype {arr.dtype}, "
                            f"không khớp dtype {expected_arr.dtype}."
                        )
                    loaded_state[key] = arr.copy()
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise ModelFileError(
                f"Tệp trọng số .npz '{npz_path}' bị hỏng hoặc không hợp lệ: {exc}"
            ) from exc

        model.load_state_dict(loaded_state)
        return model
