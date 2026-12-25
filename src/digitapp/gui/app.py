"""Điểm lắp ghép ứng dụng GUI Tkinter nhận diện chữ số viết tay."""

from __future__ import annotations

import argparse
import logging
import numbers
import sys
import tkinter as tk
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from digitapp.controllers import NNError, RecognitionController
from digitapp.gui.canvas_view import DrawingCanvasView
from digitapp.gui.presenter import RecognitionPresenter

logger = logging.getLogger(__name__)


@contextmanager
def _managed_gui_logging(log_dir: str | Path | None) -> Iterator[None]:
    """Cấu hình logging cho GUI vào stdout/tệp gui.log và đóng an toàn khi thoát."""
    root_logger = logging.getLogger()
    prev_level = root_logger.level
    added_handlers: list[logging.Handler] = []
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)
        root_logger.setLevel(logging.INFO)
        added_handlers.append(stream_handler)

    if log_dir is not None and str(log_dir).strip():
        target_dir = Path(str(log_dir).strip())
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_dir / "gui.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        added_handlers.append(file_handler)

    try:
        yield
    finally:
        for handler in added_handlers:
            root_logger.removeHandler(handler)
            handler.close()
        root_logger.setLevel(prev_level)


def verify_numpy_runtime() -> str:
    """Kiểm tra nhanh thư viện NumPy hoạt động bình thường trong môi trường chạy."""
    sample = np.array([1.0, 2.0], dtype=np.float32)
    total = float(np.sum(sample))
    return f"NumPy {np.__version__} sẵn sàng (dtype={sample.dtype}, sum={total:.1f})"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho điểm vào ứng dụng GUI."""
    parser = argparse.ArgumentParser(
        description="Mở ứng dụng Tkinter nhận diện chữ số viết tay."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Đường dẫn tới tệp cấu hình JSON tùy chọn.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Đường dẫn mô hình MLP đã huấn luyện tùy chọn.",
    )
    parser.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Tự động đóng cửa sổ sau N mili-giây (phục vụ kiểm tra tự động).",
    )
    return parser.parse_args(argv)


class DigitRecognizerApp:
    """Ứng dụng GUI Tkinter hoàn chỉnh ghép nối View, Presenter và Controller.

    Vai trò: Composition Root khởi tạo và ghép nối View, Presenter và
    RecognitionController cho giao diện Tkinter.

    Thuộc tính:
        _controller: Bộ điều phối nhận diện chữ số ``RecognitionController``.
        _config_path: Đường dẫn cấu hình JSON tùy chọn hoặc None (dùng mặc định).
        _model_path: Đường dẫn mô hình tùy chọn ghi đè cấu hình.
        _show_dialogs: Bật/tắt hộp thoại ``messagebox`` (tắt khi kiểm thử).
        _root: Cửa sổ ``tk.Tk`` sau khi dựng giao diện hoặc None.
        _view: Thực thể ``DrawingCanvasView`` sau khi dựng hoặc None.
        _presenter: Thực thể ``RecognitionPresenter`` sau khi dựng hoặc None.
    """

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        model_path: str | Path | None = None,
        controller: RecognitionController | None = None,
        show_dialogs: bool = True,
    ) -> None:
        """Khởi tạo ứng dụng GUI với đường dẫn cấu hình, mô hình và DI tùy chọn."""
        if controller is not None and not isinstance(controller, RecognitionController):
            raise TypeError(
                "controller phải là RecognitionController hoặc None, "
                f"nhận được {controller!r}."
            )
        if not isinstance(show_dialogs, bool):
            raise ValueError("show_dialogs phải là kiểu bool.")

        self._controller: RecognitionController = (
            controller if controller is not None else RecognitionController()
        )
        self._config_path: str | Path | None = config_path
        self._model_path: str | Path | None = model_path
        self._show_dialogs: bool = show_dialogs
        self._root: tk.Tk | None = None
        self._view: DrawingCanvasView | None = None
        self._presenter: RecognitionPresenter | None = None

    @property
    def controller(self) -> RecognitionController:
        """Trả về RecognitionController gắn với ứng dụng."""
        return self._controller

    @property
    def view(self) -> DrawingCanvasView | None:
        """Trả về DrawingCanvasView sau khi build() hoặc None."""
        return self._view

    @property
    def presenter(self) -> RecognitionPresenter | None:
        """Trả về RecognitionPresenter sau khi build() hoặc None."""
        return self._presenter

    def _resolve_startup_settings(self) -> tuple[int, int, str | None]:
        """Đọc cấu hình khởi động GUI hoặc trả về giá trị mặc định an toàn."""
        try:
            settings = self._controller.load_app_settings(self._config_path)
            return (
                int(settings["canvas_size"]),
                int(settings["brush_width"]),
                str(settings["resolved_log_dir"]),
            )
        except (NNError, OSError) as exc:
            logger.warning(
                "Không thể đọc cấu hình GUI lúc khởi động, dùng mặc định: %s",
                exc,
            )
            return 280, 20, None

    def build(
        self,
        *,
        withdraw: bool = False,
    ) -> tuple[tk.Tk, DrawingCanvasView, RecognitionPresenter]:
        """Dựng cửa sổ Tkinter, ghép nối MVP và nạp mô hình ban đầu."""
        canvas_size, brush_width, _ = self._resolve_startup_settings()
        root = tk.Tk()
        root.title("Nhận diện chữ số viết tay - MLP")
        root.resizable(False, False)
        if withdraw:
            root.withdraw()

        view = DrawingCanvasView(
            root,
            canvas_size=canvas_size,
            brush_width=brush_width,
            show_dialogs=self._show_dialogs,
        )
        presenter = RecognitionPresenter(view=view, controller=self._controller)
        view.bind_actions(
            on_predict=presenter.on_predict_drawing,
            on_clear=presenter.on_clear,
            on_open_file=presenter.on_predict_file,
        )
        presenter.initialize(config=self._config_path, model_path=self._model_path)

        self._root = root
        self._view = view
        self._presenter = presenter
        return root, view, presenter

    def run(
        self,
        *,
        auto_close_ms: int | None = None,
        withdraw: bool = False,
    ) -> int:
        """Khởi chạy vòng lặp giao diện Tkinter và trả về mã thoát."""
        if auto_close_ms is not None and (
            isinstance(auto_close_ms, (bool, np.bool_))
            or not isinstance(auto_close_ms, numbers.Integral)
            or int(auto_close_ms) <= 0
        ):
            raise ValueError("auto_close_ms phải là số nguyên dương.")

        _, _, log_dir = self._resolve_startup_settings()
        with _managed_gui_logging(log_dir):
            root, _, _ = self.build(withdraw=withdraw)
            if auto_close_ms is not None:
                root.after(int(auto_close_ms), root.destroy)
            root.mainloop()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào chính khởi chạy giao diện đồ họa nhận diện chữ số."""
    args = _parse_args(argv)
    if args.auto_close_ms is not None and (
        isinstance(args.auto_close_ms, bool) or args.auto_close_ms <= 0
    ):
        raise ValueError("--auto-close-ms phải là số nguyên dương.")

    app = DigitRecognizerApp(
        config_path=args.config,
        model_path=args.model_path,
    )
    return app.run(auto_close_ms=args.auto_close_ms)
