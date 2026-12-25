"""Bộ điều khiển ModelController điều phối các ca sử dụng UC1–UC4 trên mô hình."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from digitapp.config.app_config import AppConfig
from nnlib.exceptions import (
    InvalidConfigError,
    ModelFileError,
    ShapeMismatchError,
    StateError,
)
from nnlib.gradcheck import GradientChecker
from nnlib.io import NpzModelRepository
from nnlib.layers.base import Layer
from nnlib.layers.sequential import Sequential
from nnlib.losses import CrossEntropyLoss, ILossFunction
from nnlib.models import IModelRepository, ModelBuilder
from nnlib.tensor import Tensor

logger = logging.getLogger(__name__)


class ModelController:
    """Bộ điều khiển tầng ứng dụng cho xây dựng, suy luận, gradcheck và lưu/nạp."""

    def __init__(
        self,
        repository: IModelRepository | None = None,
        grad_checker: GradientChecker | None = None,
        loss_fn: ILossFunction | None = None,
    ) -> None:
        """Khởi tạo ModelController với repository, GradientChecker và loss mặc định."""
        if repository is not None and not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                f"repository phải thực thi IModelRepository, nhận được {repository!r}."
            )
        if grad_checker is not None and not isinstance(grad_checker, GradientChecker):
            raise InvalidConfigError(
                f"grad_checker phải là GradientChecker, nhận được {grad_checker!r}."
            )
        if loss_fn is not None and not isinstance(loss_fn, ILossFunction):
            raise InvalidConfigError(
                f"loss_fn phải thực thi ILossFunction, nhận được {loss_fn!r}."
            )

        self._repository: IModelRepository = (
            repository if repository is not None else NpzModelRepository()
        )
        self._grad_checker: GradientChecker = (
            grad_checker if grad_checker is not None else GradientChecker()
        )
        self._loss_fn: ILossFunction = (
            loss_fn if loss_fn is not None else CrossEntropyLoss()
        )

    @property
    def repository(self) -> IModelRepository:
        """Trả về repository lưu/nạp mô hình đang được sử dụng."""
        return self._repository

    @property
    def grad_checker(self) -> GradientChecker:
        """Trả về công cụ kiểm tra gradient đang được sử dụng."""
        return self._grad_checker

    @property
    def loss_fn(self) -> ILossFunction:
        """Trả về hàm mất mát mặc định dùng cho kiểm tra gradient."""
        return self._loss_fn

    @staticmethod
    def _to_tensor(data: Tensor | np.ndarray, label: str) -> Tensor:
        """Chuyển đổi mảng NumPy sang Tensor hoặc xác thực Tensor đầu vào."""
        if isinstance(data, Tensor):
            return data
        if isinstance(data, np.ndarray):
            return Tensor(data)
        raise InvalidConfigError(
            f"Tham số {label} phải là Tensor hoặc np.ndarray, "
            f"nhận được {type(data).__name__}."
        )

    @staticmethod
    def _validate_path(path: str | Path) -> str:
        """Kiểm tra đường dẫn tệp mô hình không rỗng và trả về chuỗi chuẩn."""
        if not isinstance(path, (str, Path)):
            raise InvalidConfigError(
                f"Đường dẫn mô hình phải là str hoặc Path, nhận được {path!r}."
            )
        raw = str(path).strip()
        if not raw:
            raise InvalidConfigError("Đường dẫn mô hình không được để trống.")
        return raw

    def build_model(
        self,
        config: (
            AppConfig | Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path
        ),
        input_dim: int | None = None,
        name: str | None = None,
    ) -> Sequential:
        """UC1: Xây dựng mô hình Sequential hợp lệ từ cấu hình hoặc đường dẫn JSON."""
        try:
            resolved_cfg: Mapping[str, Any] | Sequence[Mapping[str, Any]]
            if isinstance(config, AppConfig):
                resolved_cfg = config.model_layers
            elif isinstance(config, (str, Path)):
                app_cfg = AppConfig(config)
                app_cfg.load()
                resolved_cfg = app_cfg.model_layers
            else:
                resolved_cfg = config

            model = ModelBuilder.from_config(
                resolved_cfg,
                input_dim=input_dim,
                name=name,
            )
        except StateError as exc:
            logger.error("UC1 build_model thất bại do cấu hình chưa được nạp: %s", exc)
            raise
        except ShapeMismatchError as exc:
            logger.error("UC1 build_model thất bại do lệch kích thước lớp: %s", exc)
            raise
        except InvalidConfigError as exc:
            logger.error("UC1 build_model thất bại do cấu hình không hợp lệ: %s", exc)
            raise

        logger.info(
            "UC1 build_model thành công: %d lớp, %d tham số.",
            len(model),
            len(model.parameters()),
        )
        return model

    def forward(
        self,
        model: Layer,
        x: Tensor | np.ndarray,
        *,
        eval_mode: bool = True,
    ) -> Tensor:
        """UC2: Lan truyền thuận trên lô dữ liệu và trả về Tensor đầu ra."""
        if not isinstance(model, Layer):
            exc = InvalidConfigError(
                f"model phải là thực thể của Layer, nhận được {model!r}."
            )
            logger.error("UC2 forward thất bại: %s", exc)
            raise exc

        was_training = model.training
        try:
            x_tensor = self._to_tensor(x, "x")
            if eval_mode:
                model.eval()
            output = model.forward(x_tensor)
        except ShapeMismatchError as exc:
            logger.error("UC2 forward thất bại do sai kích thước đầu vào: %s", exc)
            raise
        except StateError as exc:
            logger.error(
                "UC2 forward thất bại do trạng thái mô hình không hợp lệ: %s", exc
            )
            raise
        except InvalidConfigError as exc:
            logger.error(
                "UC2 forward thất bại do cấu hình/dữ liệu không hợp lệ: %s", exc
            )
            raise
        finally:
            if eval_mode and was_training:
                model.train()

        logger.debug("UC2 forward hoàn tất với đầu ra shape %s.", output.shape)
        return output

    def check_gradients(
        self,
        model: Layer,
        x: Tensor | np.ndarray,
        y: Tensor | np.ndarray,
        *,
        loss_fn: ILossFunction | None = None,
        check_inputs: bool = False,
    ) -> dict[str, Any]:
        """UC3: Kiểm tra gradient giải tích của từng tham số trên float64."""
        if not isinstance(model, Layer):
            exc = InvalidConfigError(
                f"model phải là thực thể của Layer, nhận được {model!r}."
            )
            logger.error("UC3 check_gradients thất bại: %s", exc)
            raise exc

        active_loss = loss_fn if loss_fn is not None else self._loss_fn
        if not isinstance(active_loss, ILossFunction):
            exc = InvalidConfigError(
                f"loss_fn phải thực thi ILossFunction, nhận được {active_loss!r}."
            )
            logger.error("UC3 check_gradients thất bại: %s", exc)
            raise exc

        was_training = model.training
        try:
            x_tensor = self._to_tensor(x, "x")
            y_tensor = self._to_tensor(y, "y")
            # Chuyển eval() tạm thời để Dropout (nếu có) mang tính tất định khi sai phân
            model.eval()
            param_errors = self._grad_checker.check_parameters(
                model, active_loss, x_tensor, y_tensor
            )
            input_error: float | None = None
            if check_inputs:
                input_error = self._grad_checker.check_input(
                    model, active_loss, x_tensor, y_tensor
                )
        except InvalidConfigError as exc:
            logger.error(
                "UC3 check_gradients thất bại do dữ liệu/cấu hình sai: %s",
                exc,
            )
            raise
        except ShapeMismatchError as exc:
            logger.error("UC3 check_gradients thất bại do lệch kích thước: %s", exc)
            raise
        except StateError as exc:
            logger.error("UC3 check_gradients thất bại do sai trạng thái: %s", exc)
            raise
        finally:
            if was_training:
                model.train()

        all_errors = list(param_errors.values())
        if input_error is not None:
            all_errors.append(input_error)
        max_error = max(all_errors) if all_errors else 0.0
        passed = self._grad_checker.is_valid(param_errors) and (
            input_error is None or self._grad_checker.is_valid(input_error)
        )

        if passed:
            logger.info(
                "UC3 check_gradients đạt: sai số lớn nhất = %.3e (< %.3e).",
                max_error,
                self._grad_checker.tolerance,
            )
        else:
            logger.warning(
                "UC3 check_gradients không đạt: sai số lớn nhất = %.3e (>= %.3e).",
                max_error,
                self._grad_checker.tolerance,
            )

        return {
            "parameter_errors": param_errors,
            "input_error": input_error,
            "max_error": max_error,
            "tolerance": self._grad_checker.tolerance,
            "passed": passed,
        }

    def save_model(self, model: Layer, path: str | Path) -> None:
        """UC4: Lưu kiến trúc và trọng số mô hình ra tệp .json + .npz."""
        if not isinstance(model, Layer):
            exc = InvalidConfigError(
                f"model phải là thực thể của Layer, nhận được {model!r}."
            )
            logger.error("UC4 save_model thất bại: %s", exc)
            raise exc

        try:
            target = self._validate_path(path)
            self._repository.save(model, target)
        except InvalidConfigError as exc:
            logger.error("UC4 save_model thất bại do đường dẫn không hợp lệ: %s", exc)
            raise
        except ModelFileError as exc:
            logger.error("UC4 save_model thất bại khi ghi tệp mô hình: %s", exc)
            raise

        logger.info("UC4 save_model đã lưu mô hình tới '%s'.", target)

    def load_model(self, path: str | Path) -> Layer:
        """UC4: Nạp lại mô hình từ cặp tệp .json + .npz đã lưu."""
        try:
            target = self._validate_path(path)
            model = self._repository.load(target)
        except InvalidConfigError as exc:
            logger.error("UC4 load_model thất bại do đường dẫn không hợp lệ: %s", exc)
            raise
        except ModelFileError as exc:
            logger.error("UC4 load_model thất bại do lỗi tệp mô hình: %s", exc)
            raise
        except ShapeMismatchError as exc:
            logger.error("UC4 load_model thất bại do sai kích thước trọng số: %s", exc)
            raise

        logger.info("UC4 load_model đã nạp mô hình từ '%s'.", target)
        return model
