"""Bộ điều khiển RecognitionController điều phối UC7 và UC8."""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from digitapp.common.paths import resource_path, writable_path
from digitapp.config.app_config import AppConfig
from digitapp.controllers._common import load_app_config, resolve_repo_target
from digitapp.data.preprocessor import DigitPreprocessor
from digitapp.data.transforms import ITransform
from digitapp.exceptions import AppError, DataFormatError, EmptyCanvasError
from digitapp.predictor import Prediction, Predictor
from nnlib.exceptions import (
    InvalidConfigError,
    ModelFileError,
    ShapeMismatchError,
    StateError,
)
from nnlib.io import NpzModelRepository
from nnlib.models import IModelRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecognitionResult:
    """Kết quả bất biến trả về cho giao diện sau khi nhận diện chữ số.

    Vai trò: DTO bất biến đóng gói kết quả nhận diện trả về cho tầng
    giao diện (CLI/GUI).

    Thuộc tính:
        digit: Chữ số dự đoán (0..9) hoặc None nếu canvas trống.
        probabilities: Tuple xác suất cho từng lớp đầu ra.
        confidence: Xác suất cao nhất tại lớp ``digit`` (0.0 nếu trống).
        is_confident: True nếu đạt ngưỡng tự tin và canvas không trống.
        is_empty: True nếu khung vẽ trống theo Rule R12.
        message: Thông điệp thân thiện hiển thị cho người dùng.
        prediction: Đối tượng ``Prediction`` gốc nếu có suy luận.
        processed_image: Ảnh 2D ``(28, 28)`` đã chuẩn hóa hoặc None.
    """

    digit: int | None
    probabilities: tuple[float, ...]
    confidence: float
    is_confident: bool
    is_empty: bool
    message: str
    prediction: Prediction | None = None
    processed_image: np.ndarray | None = field(
        default=None,
        compare=False,
        repr=False,
    )


class RecognitionController:
    """Điều phối UC7 (nhận diện nét vẽ) và UC8 (nhận diện tệp ảnh).

    Vai trò: Controller tầng ứng dụng điều phối ca sử dụng UC7
    (nhận diện nét vẽ) và UC8 (nhận diện tệp ảnh).

    Thuộc tính:
        _predictor: Bộ suy luận ``Predictor`` hoặc None khi chưa nạp mô hình.
        _preprocessor: Bộ tiền xử lý thực thi ``ITransform``.
        _repository: Kho lưu trữ dùng để nạp mô hình theo giao diện trừu tượng.
        _model_path: Đường dẫn mô hình đã nạp gần nhất hoặc None.
        _confidence_threshold: Ngưỡng độ tự tin mặc định trong ``[0.0, 1.0]``.
    """

    EMPTY_CANVAS_MESSAGE: str = "Vui lòng vẽ một chữ số trước khi nhận diện."

    def __init__(
        self,
        predictor: Predictor | None = None,
        preprocessor: ITransform | None = None,
        repository: IModelRepository | None = None,
        *,
        confidence_threshold: numbers.Real | None = None,
    ) -> None:
        """Khởi tạo RecognitionController với các thành phần phụ thuộc tùy chọn."""
        if predictor is not None and not isinstance(predictor, Predictor):
            raise InvalidConfigError(
                f"predictor phải là Predictor hoặc None, nhận được {predictor!r}."
            )
        if preprocessor is not None and not isinstance(preprocessor, ITransform):
            raise InvalidConfigError(
                "preprocessor phải thực thi ITransform, " f"nhận được {preprocessor!r}."
            )
        if repository is not None and not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                "repository phải thực thi IModelRepository, "
                f"nhận được {repository!r}."
            )

        resolved_threshold: float
        if confidence_threshold is not None:
            resolved_threshold = self._validate_threshold(confidence_threshold)
        elif predictor is not None:
            resolved_threshold = predictor.threshold
        else:
            resolved_threshold = 0.6

        self._predictor: Predictor | None = predictor
        self._preprocessor: ITransform = (
            preprocessor if preprocessor is not None else DigitPreprocessor()
        )
        self._repository: IModelRepository = (
            repository if repository is not None else NpzModelRepository()
        )
        self._model_path: str | None = None
        self._confidence_threshold: float = resolved_threshold

    @staticmethod
    def _validate_threshold(value: numbers.Real) -> float:
        """Kiểm tra ngưỡng tự tin là số thực hữu hạn trong đoạn [0.0, 1.0]."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise InvalidConfigError(
                f"confidence_threshold phải là số thực trong [0, 1], nhận {value!r}."
            )
        val = float(value)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise InvalidConfigError(
                f"confidence_threshold phải hữu hạn trong [0, 1], nhận {val}."
            )
        return val

    @property
    def predictor(self) -> Predictor | None:
        """Trả về bộ suy luận Predictor hiện tại hoặc None."""
        return self._predictor

    @property
    def preprocessor(self) -> ITransform:
        """Trả về bộ tiền xử lý ảnh đang sử dụng."""
        return self._preprocessor

    @property
    def repository(self) -> IModelRepository:
        """Trả về kho lưu trữ dùng để nạp mô hình."""
        return self._repository

    @property
    def model_path(self) -> str | None:
        """Trả về đường dẫn mô hình đã nạp gần nhất hoặc None."""
        return self._model_path

    @property
    def confidence_threshold(self) -> float:
        """Trả về ngưỡng độ tự tin hiện tại trong đoạn [0.0, 1.0]."""
        return self._confidence_threshold

    @property
    def is_model_loaded(self) -> bool:
        """Trả về True nếu controller đã sẵn sàng Predictor để suy luận."""
        return self._predictor is not None

    def load_app_settings(
        self,
        config: AppConfig | Mapping[str, Any] | str | Path | None = None,
    ) -> dict[str, Any]:
        """Nạp các tham số ứng dụng cho GUI/CLI từ cấu hình JSON."""
        try:
            cfg = load_app_config(config)
            return {
                "model_path": cfg.model_path,
                "confidence_threshold": cfg.confidence_threshold,
                "canvas_size": cfg.canvas_size,
                "brush_width": cfg.brush_width,
                "log_dir": cfg.log_dir,
                "resolved_log_dir": str(writable_path(cfg.log_dir)),
            }
        except (InvalidConfigError, StateError, AppError) as exc:
            logger.error("RecognitionController load_app_settings thất bại: %s", exc)
            raise

    def load_model(
        self,
        model_path: str | Path | None = None,
        *,
        config: AppConfig | Mapping[str, Any] | str | Path | None = None,
        confidence_threshold: numbers.Real | None = None,
    ) -> Predictor:
        """Nạp mô hình từ repository/cấu hình và khởi tạo bộ Predictor."""
        try:
            need_cfg = config is not None or model_path is None
            cfg = load_app_config(config) if need_cfg else None

            resolved_model_path = (
                model_path
                if model_path is not None
                else (cfg.model_path if cfg is not None else None)
            )
            if resolved_model_path is None:
                raise InvalidConfigError("Thiếu đường dẫn mô hình để nạp.")

            resolved_threshold: numbers.Real = (
                confidence_threshold
                if confidence_threshold is not None
                else (
                    cfg.confidence_threshold
                    if cfg is not None
                    else self._confidence_threshold
                )
            )
            validated_threshold = self._validate_threshold(resolved_threshold)
            target_path = resolve_repo_target(self._repository, resolved_model_path)

            logger.debug(
                "RecognitionController: bắt đầu nạp mô hình từ '%s' (threshold=%.2f).",
                target_path,
                validated_threshold,
            )
            predictor = Predictor.from_repository(
                self._repository,
                target_path,
                threshold=validated_threshold,
            )
            self._predictor = predictor
            self._model_path = target_path
            self._confidence_threshold = predictor.threshold
        except (
            InvalidConfigError,
            ShapeMismatchError,
            StateError,
            ModelFileError,
            AppError,
        ) as exc:
            logger.error("RecognitionController load_model thất bại: %s", exc)
            raise

        logger.info(
            "RecognitionController: đã nạp mô hình '%s' (threshold=%.2f).",
            target_path,
            predictor.threshold,
        )
        return predictor

    @staticmethod
    def _resolve_image_file(image_path: str | Path) -> Path:
        """Kiểm tra đường dẫn tệp ảnh tồn tại và trả về Path tuyệt đối."""
        if not isinstance(image_path, (str, Path)):
            raise InvalidConfigError(
                f"Đường dẫn ảnh phải là chuỗi hoặc Path, nhận được {image_path!r}."
            )
        raw = str(image_path).strip()
        if not raw:
            raise InvalidConfigError("Đường dẫn tệp ảnh không được để trống.")

        direct = Path(raw)
        if direct.is_file():
            return direct.resolve()
        if not direct.is_absolute():
            fallback = resource_path(raw)
            if fallback.is_file():
                return fallback.resolve()

        raise DataFormatError(f"Không tìm thấy tệp ảnh tại: {raw}")

    def recognize_drawing(
        self,
        image: Image.Image | np.ndarray,
        *,
        center_by_mass: bool = True,
        auto_invert: bool = False,
    ) -> RecognitionResult:
        """UC7: Tiền xử lý ảnh vẽ tay và nhận diện chữ số (tuân thủ Rule R12)."""
        if not isinstance(center_by_mass, bool):
            raise InvalidConfigError("center_by_mass phải là bool.")
        if not isinstance(auto_invert, bool):
            raise InvalidConfigError("auto_invert phải là bool.")

        if self._predictor is None:
            exc = StateError(
                "Chưa nạp mô hình nhận diện. Vui lòng gọi load_model() trước."
            )
            logger.error("UC7 recognize_drawing thất bại: %s", exc)
            raise exc

        logger.debug(
            "RecognitionController(UC7): tiền xử lý nét vẽ "
            "(center_by_mass=%s, auto_invert=%s).",
            center_by_mass,
            auto_invert,
        )

        img_2d: np.ndarray | None = None
        try:
            if isinstance(self._preprocessor, DigitPreprocessor):
                img_2d = self._preprocessor.process_to_2d(
                    image,
                    center_by_mass=center_by_mass,
                    auto_invert=auto_invert,
                )
                vector = img_2d.reshape(1, -1)
            else:
                vector = self._preprocessor(image)
        except EmptyCanvasError:
            # Rule R12: canvas trống trả về thông báo, không gọi model.forward
            logger.debug("RecognitionController(R12): canvas trống, bỏ qua suy luận.")
            return RecognitionResult(
                digit=None,
                probabilities=(),
                confidence=0.0,
                is_confident=False,
                is_empty=True,
                message=self.EMPTY_CANVAS_MESSAGE,
                prediction=None,
                processed_image=None,
            )
        except (InvalidConfigError, ShapeMismatchError, StateError, AppError) as exc:
            logger.error("UC7 recognize_drawing thất bại khi tiền xử lý: %s", exc)
            raise

        try:
            prediction = self._predictor.predict(vector)
        except (
            InvalidConfigError,
            ShapeMismatchError,
            StateError,
            DataFormatError,
        ) as exc:
            logger.error("UC7 recognize_drawing thất bại khi suy luận: %s", exc)
            raise

        logger.debug(
            "RecognitionController(UC7): digit=%d confidence=%.4f is_confident=%s.",
            prediction.digit,
            prediction.confidence,
            prediction.is_confident,
        )
        return RecognitionResult(
            digit=prediction.digit,
            probabilities=prediction.probabilities,
            confidence=prediction.confidence,
            is_confident=prediction.is_confident,
            is_empty=False,
            message=prediction.message,
            prediction=prediction,
            processed_image=img_2d,
        )

    def recognize_file(
        self,
        image_path: str | Path,
        *,
        auto_invert: bool = True,
        center_by_mass: bool = True,
        model_path: str | Path | None = None,
        config: AppConfig | Mapping[str, Any] | str | Path | None = None,
        confidence_threshold: numbers.Real | None = None,
    ) -> RecognitionResult:
        """UC8: Đọc tệp ảnh từ đĩa, nạp mô hình nếu cần và nhận diện chữ số."""
        try:
            resolved_img_path = self._resolve_image_file(image_path)
            logger.debug(
                "RecognitionController(UC8): mở tệp ảnh '%s'.",
                resolved_img_path,
            )
            try:
                with Image.open(resolved_img_path) as opened:
                    opened.load()
                    image = opened.copy()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise DataFormatError(
                    f"Không thể đọc tệp ảnh hợp lệ tại '{resolved_img_path}': {exc}"
                ) from exc

            if model_path is not None or config is not None or self._predictor is None:
                self.load_model(
                    model_path=model_path,
                    config=config,
                    confidence_threshold=confidence_threshold,
                )
            elif confidence_threshold is not None:
                validated = self._validate_threshold(confidence_threshold)
                self._predictor = Predictor(
                    model=self._predictor.model,
                    threshold=validated,
                )
                self._confidence_threshold = self._predictor.threshold

            result = self.recognize_drawing(
                image,
                center_by_mass=center_by_mass,
                auto_invert=auto_invert,
            )
        except (
            InvalidConfigError,
            ShapeMismatchError,
            StateError,
            ModelFileError,
            AppError,
        ) as exc:
            logger.error("UC8 recognize_file thất bại: %s", exc)
            raise

        logger.info(
            "UC8 recognize_file '%s': is_empty=%s, message=%s",
            resolved_img_path,
            result.is_empty,
            result.message,
        )
        return result
