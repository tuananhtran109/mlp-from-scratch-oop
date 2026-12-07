"""Lớp trình bày RecognitionPresenter và giao diện View theo mẫu MVP."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from PIL import Image

from digitapp.controllers import NNError, RecognitionController, RecognitionResult

logger = logging.getLogger(__name__)


class IRecognitionView(ABC):
    """Giao diện trừu tượng cho màn hình nhận diện chữ số viết tay.

    Vai trò: Interface View trong mẫu MVP tách tầng hiển thị khỏi
    logic điều phối.
    """

    @abstractmethod
    def get_canvas_image(self) -> Image.Image:
        """Lấy bản sao ảnh hiện tại trên khung vẽ canvas."""

    @abstractmethod
    def clear_canvas(self) -> None:
        """Xóa sạch nét vẽ trên canvas và đặt lại hiển thị kết quả."""

    @abstractmethod
    def show_result(self, result: RecognitionResult) -> None:
        """Hiển thị kết quả dự đoán, độ tự tin và phân phối xác suất."""

    @abstractmethod
    def show_warning(self, message: str) -> None:
        """Hiển thị thông báo cảnh báo thân thiện tới người dùng."""

    @abstractmethod
    def show_error(self, message: str) -> None:
        """Hiển thị thông báo lỗi tới người dùng khi thao tác thất bại."""

    @abstractmethod
    def set_status(self, message: str) -> None:
        """Cập nhật dòng trạng thái ở thanh dưới cùng của giao diện."""


class RecognitionPresenter:
    """Presenter điều phối tương tác giữa View và RecognitionController.

    Vai trò: Presenter trong mẫu MVP nhận sự kiện từ View, gọi
    RecognitionController và cập nhật lại View.

    Thuộc tính:
        _view: Thực thể cài đặt giao diện ``IRecognitionView``.
        _controller: Bộ điều phối nghiệp vụ ``RecognitionController``.
        _last_result: Kết quả nhận diện gần nhất hoặc None khi chưa có.
        _settings: Từ điển tham số cấu hình ứng dụng đã nạp.
    """

    def __init__(
        self,
        view: IRecognitionView,
        controller: RecognitionController,
    ) -> None:
        """Khởi tạo RecognitionPresenter với View và Controller (DI)."""
        if not isinstance(view, IRecognitionView):
            raise TypeError(f"view phải cài đặt IRecognitionView, nhận được {view!r}.")
        if not isinstance(controller, RecognitionController):
            raise TypeError(
                f"controller phải là RecognitionController, nhận được {controller!r}."
            )
        self._view: IRecognitionView = view
        self._controller: RecognitionController = controller
        self._last_result: RecognitionResult | None = None
        self._settings: dict[str, Any] = {}

    @property
    def view(self) -> IRecognitionView:
        """Trả về View đang gắn với Presenter."""
        return self._view

    @property
    def controller(self) -> RecognitionController:
        """Trả về RecognitionController đang được điều phối."""
        return self._controller

    @property
    def last_result(self) -> RecognitionResult | None:
        """Trả về kết quả nhận diện gần nhất hoặc None."""
        return self._last_result

    @property
    def settings(self) -> dict[str, Any]:
        """Trả về bản sao cấu hình ứng dụng đã nạp khi khởi tạo."""
        return dict(self._settings)

    def initialize(
        self,
        *,
        config: str | Path | None = None,
        model_path: str | Path | None = None,
    ) -> bool:
        """Nạp cấu hình và mô hình nhận diện ban đầu cho giao diện."""
        try:
            self._settings = self._controller.load_app_settings(config)
            if (
                not self._controller.is_model_loaded
                or model_path is not None
                or config is not None
            ):
                self._controller.load_model(model_path=model_path, config=config)

            threshold_pct = self._controller.confidence_threshold * 100.0
            self._view.set_status(f"Sẵn sàng | Ngưỡng tin cậy: {threshold_pct:.0f}%")
            logger.debug(
                "RecognitionPresenter: khởi tạo thành công (model=%s).",
                self._controller.model_path,
            )
            return True
        except (NNError, OSError) as exc:
            logger.error("RecognitionPresenter initialize thất bại: %s", exc)
            self._view.set_status("Chưa nạp được mô hình")
            self._view.show_error(str(exc))
            return False

    def on_predict_drawing(self) -> RecognitionResult | None:
        """Xử lý sự kiện nhấn Dự đoán nét vẽ trên canvas (UC7 và Rule R12)."""
        logger.debug("RecognitionPresenter: nhận sự kiện dự đoán nét vẽ.")
        try:
            image = self._view.get_canvas_image()
            result = self._controller.recognize_drawing(image, auto_invert=False)
            self._last_result = result
            if result.is_empty:
                self._view.show_warning(result.message)
                self._view.set_status(result.message)
            else:
                self._view.show_result(result)
                self._view.set_status(result.message)
            return result
        except (NNError, OSError) as exc:
            logger.error("RecognitionPresenter on_predict_drawing thất bại: %s", exc)
            self._view.show_error(str(exc))
            self._view.set_status("Lỗi khi nhận diện nét vẽ")
            return None

    def on_predict_file(
        self,
        image_path: str | Path | None,
    ) -> RecognitionResult | None:
        """Xử lý sự kiện chọn tệp ảnh từ đĩa để nhận diện (UC8)."""
        if image_path is None or not str(image_path).strip():
            logger.debug("RecognitionPresenter: người dùng hủy chọn tệp ảnh.")
            return None

        logger.debug(
            "RecognitionPresenter: nhận sự kiện mở tệp ảnh '%s'.",
            image_path,
        )
        try:
            result = self._controller.recognize_file(image_path, auto_invert=True)
            self._last_result = result
            if result.is_empty:
                self._view.show_warning(result.message)
                self._view.set_status(result.message)
            else:
                self._view.show_result(result)
                filename = Path(image_path).name
                self._view.set_status(f"{filename} — {result.message}")
            return result
        except (NNError, OSError) as exc:
            logger.error("RecognitionPresenter on_predict_file thất bại: %s", exc)
            self._view.show_error(str(exc))
            self._view.set_status("Lỗi khi đọc hoặc nhận diện tệp ảnh")
            return None

    def on_clear(self) -> None:
        """Xử lý sự kiện xóa khung vẽ về trạng thái ban đầu."""
        self._last_result = None
        self._view.clear_canvas()
        self._view.set_status("Đã xóa khung vẽ. Hãy vẽ chữ số từ 0 đến 9.")
        logger.debug("RecognitionPresenter: đã xóa canvas theo yêu cầu người dùng.")
