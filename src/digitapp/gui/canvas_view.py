"""Giao diện vẽ tay và hiển thị kết quả bằng Tkinter theo mẫu MVP."""

from __future__ import annotations

import logging
import numbers
import tkinter as tk
from collections.abc import Callable
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from digitapp.controllers import RecognitionResult
from digitapp.gui.presenter import IRecognitionView

logger = logging.getLogger(__name__)


def _validate_positive_int(value: object, name: str) -> int:
    """Kiểm tra tham số kích thước là số nguyên dương (loại trừ bool)."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
        raise ValueError(f"{name} phải là số nguyên dương, nhận được {value!r}.")
    return int(value)


def _noop() -> None:
    """Hàm callback mặc định trước khi gắn Presenter."""


def _noop_open(_path: str | None) -> None:
    """Hàm callback mặc định cho thao tác mở tệp trước khi gắn Presenter."""


class DrawingCanvasView(IRecognitionView):
    """Màn hình vẽ chữ số và trực quan hóa xác suất bằng Tkinter.

    Vai trò: Concrete View trong mẫu MVP xây dựng khung vẽ Tkinter,
    đồng bộ bộ đệm PIL và hiển thị kết quả nhận diện.

    Thuộc tính:
        _root: Cửa sổ hoặc widget cha Tkinter.
        _canvas_size: Cạnh vuông khung vẽ tính bằng pixel.
        _brush_width: Độ dày nét bút vẽ tính bằng pixel.
        _show_dialogs: Cờ bật/tắt hộp thoại ``messagebox`` khi cảnh báo/lỗi.
        _canvas: Widget ``tk.Canvas`` tiếp nhận nét vẽ chuột.
        _image: Bộ đệm ảnh thang xám PIL đồng bộ nét vẽ nền đen mực trắng.
        _draw: Đối tượng ``ImageDraw.ImageDraw`` thao tác trên ``_image``.
        _last_point: Tọa độ điểm chuột trước đó khi kéo nét vẽ.
        _prob_canvas: ``tk.Canvas`` vẽ biểu đồ xác suất 10 chữ số 0..9.
        _preview_label: Nhãn hiển thị ảnh đã chuẩn hóa 28x28 phóng to.
        _preview_photo: Giữ tham chiếu ``ImageTk.PhotoImage`` tránh bị GC thu hồi.
        _result_var: Biến chuỗi hiển thị chữ số dự đoán chính.
        _detail_var: Biến chuỗi hiển thị thông điệp độ tự tin.
        _status_var: Biến chuỗi hiển thị trạng thái ở đáy cửa sổ.
        _on_predict: Callback gọi khi người dùng nhấn Dự đoán.
        _on_clear: Callback gọi khi người dùng nhấn Xóa.
        _on_open_file: Callback gọi sau khi chọn tệp ảnh từ đĩa.
    """

    def __init__(
        self,
        root: tk.Misc,
        *,
        canvas_size: int = 280,
        brush_width: int = 20,
        show_dialogs: bool = True,
    ) -> None:
        """Khởi tạo giao diện Tkinter và bộ đệm ảnh cho khung vẽ."""
        if not isinstance(show_dialogs, bool):
            raise ValueError("show_dialogs phải là kiểu bool.")

        self._root: tk.Misc = root
        self._canvas_size: int = _validate_positive_int(canvas_size, "canvas_size")
        self._brush_width: int = _validate_positive_int(brush_width, "brush_width")
        self._show_dialogs: bool = show_dialogs

        self._image: Image.Image = Image.new(
            "L",
            (self._canvas_size, self._canvas_size),
            color=0,
        )
        self._draw: ImageDraw.ImageDraw = ImageDraw.Draw(self._image)
        self._last_point: tuple[int, int] | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._on_predict: Callable[[], object] = _noop
        self._on_clear: Callable[[], object] = _noop
        self._on_open_file: Callable[[str | None], object] = _noop_open

        self._result_var = tk.StringVar(master=root, value="—")
        self._detail_var = tk.StringVar(
            master=root,
            value="Vẽ chữ số hoặc mở tệp ảnh để bắt đầu",
        )
        self._status_var = tk.StringVar(master=root, value="Đang khởi tạo...")

        self._build_layout()
        self._bind_canvas_events()
        self._draw_probabilities((), highlight_digit=None)

    def _build_layout(self) -> None:
        """Dựng bố cục 2 cột (khung vẽ bên trái, kết quả bên phải) và thanh đáy."""
        container = ttk.Frame(self._root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(container)
        left_frame.grid(row=0, column=0, sticky="nw", padx=(0, 16))

        ttk.Label(
            left_frame,
            text="Khung vẽ chữ số (nền tối, nét trắng)",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        self._canvas = tk.Canvas(
            left_frame,
            width=self._canvas_size,
            height=self._canvas_size,
            bg="#111111",
            cursor="crosshair",
            highlightthickness=2,
            highlightbackground="#475569",
        )
        self._canvas.pack()

        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(
            btn_frame,
            text="Dự đoán",
            command=self._handle_predict_click,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(
            btn_frame,
            text="Xóa",
            command=self._handle_clear_click,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=4)
        ttk.Button(
            btn_frame,
            text="Mở ảnh...",
            command=self._handle_open_file_click,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        right_frame = ttk.Frame(container)
        right_frame.grid(row=0, column=1, sticky="nsew")

        ttk.Label(
            right_frame,
            text="Kết quả nhận diện",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self._result_label = tk.Label(
            right_frame,
            textvariable=self._result_var,
            font=("Segoe UI", 36, "bold"),
            fg="#1E293B",
            pady=2,
        )
        self._result_label.pack(anchor="w")

        self._detail_label = tk.Label(
            right_frame,
            textvariable=self._detail_var,
            font=("Segoe UI", 10),
            fg="#334155",
            wraplength=250,
            justify=tk.LEFT,
        )
        self._detail_label.pack(anchor="w", pady=(0, 8))

        ttk.Label(
            right_frame,
            text="Ảnh chuẩn hóa 28x28:",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        # Đặt kích thước pixel cố định 116x116 bằng một khung bọc bên ngoài
        preview_box = ttk.Frame(right_frame, width=116, height=116)
        preview_box.pack(anchor="w", pady=(4, 10))
        preview_box.pack_propagate(False)
        self._preview_label = tk.Label(
            preview_box,
            text="Chưa có dữ liệu",
            bg="#0F172A",
            fg="#94A3B8",
            relief=tk.SUNKEN,
            font=("Segoe UI", 8),
        )
        self._preview_label.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            right_frame,
            text="Xác suất từng chữ số (0–9):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        self._prob_canvas = tk.Canvas(
            right_frame,
            width=240,
            height=210,
            bg="#F8FAFC",
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        self._prob_canvas.pack(anchor="w", pady=(4, 0))

        status_bar = ttk.Label(
            self._root,
            textvariable=self._status_var,
            relief=tk.SUNKEN,
            anchor="w",
            padding=(8, 4),
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _bind_canvas_events(self) -> None:
        """Gắn sự kiện chuột trên khung vẽ và phím tắt trên cửa sổ gốc."""
        self._canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self._canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        if isinstance(self._root, (tk.Tk, tk.Toplevel)):
            self._root.bind("<Return>", self._handle_predict_shortcut)
            self._root.bind("<Escape>", self._handle_clear_shortcut)
            self._root.bind("<Control-o>", self._handle_open_shortcut)

    @property
    def canvas_size(self) -> int:
        """Trả về cạnh vuông khung vẽ tính bằng pixel."""
        return self._canvas_size

    @property
    def brush_width(self) -> int:
        """Trả về độ dày nét vẽ tính bằng pixel."""
        return self._brush_width

    @property
    def result_text(self) -> str:
        """Trả về chuỗi chữ số kết quả đang hiển thị."""
        return self._result_var.get()

    @property
    def detail_text(self) -> str:
        """Trả về thông điệp chi tiết kết quả đang hiển thị."""
        return self._detail_var.get()

    @property
    def status_text(self) -> str:
        """Trả về dòng trạng thái hiện tại ở đáy cửa sổ."""
        return self._status_var.get()

    def bind_actions(
        self,
        *,
        on_predict: Callable[[], object],
        on_clear: Callable[[], object],
        on_open_file: Callable[[str | None], object],
    ) -> None:
        """Gắn các hàm xử lý sự kiện từ Presenter cho nút bấm và phím tắt."""
        self._on_predict = on_predict
        self._on_clear = on_clear
        self._on_open_file = on_open_file

    def _on_mouse_down(self, event: tk.Event[tk.Canvas]) -> None:
        """Bắt đầu nét vẽ tại điểm nhấn chuột."""
        self._last_point = (int(event.x), int(event.y))
        self.draw_stroke(int(event.x), int(event.y), int(event.x), int(event.y))

    def _on_mouse_drag(self, event: tk.Event[tk.Canvas]) -> None:
        """Nối nét vẽ liên tục khi kéo chuột trên canvas."""
        x1, y1 = int(event.x), int(event.y)
        if self._last_point is None:
            self._last_point = (x1, y1)
        x0, y0 = self._last_point
        self.draw_stroke(x0, y0, x1, y1)
        self._last_point = (x1, y1)

    def _on_mouse_up(self, _event: tk.Event[tk.Canvas]) -> None:
        """Kết thúc nét vẽ khi nhả chuột."""
        self._last_point = None

    def _handle_predict_click(self) -> None:
        """Chuyển tiếp sự kiện nhấn nút Dự đoán."""
        self._on_predict()

    def _handle_clear_click(self) -> None:
        """Chuyển tiếp sự kiện nhấn nút Xóa."""
        self._on_clear()

    def _handle_open_file_click(self) -> None:
        """Mở hộp thoại chọn ảnh và chuyển đường dẫn cho Presenter."""
        selected = filedialog.askopenfilename(
            parent=self._root,
            title="Chọn ảnh chữ số viết tay",
            filetypes=[
                ("Tệp ảnh", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        self._on_open_file(selected if selected else None)

    def _handle_predict_shortcut(self, _event: tk.Event[tk.Misc]) -> None:
        """Xử lý phím tắt Enter để nhận diện."""
        self._on_predict()

    def _handle_clear_shortcut(self, _event: tk.Event[tk.Misc]) -> None:
        """Xử lý phím tắt Esc để xóa khung vẽ."""
        self._on_clear()

    def _handle_open_shortcut(self, _event: tk.Event[tk.Misc]) -> None:
        """Xử lý phím tắt Ctrl+O để mở ảnh."""
        self._handle_open_file_click()

    def draw_stroke(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Vẽ đồng thời nét mực trắng lên Tk Canvas và bộ đệm PIL."""
        self._canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            fill="white",
            width=self._brush_width,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self._draw.line([(x0, y0), (x1, y1)], fill=255, width=self._brush_width)
        radius = self._brush_width / 2.0
        for cx, cy in ((x0, y0), (x1, y1)):
            self._draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                fill=255,
            )

    def _draw_probabilities(
        self,
        probabilities: tuple[float, ...],
        *,
        highlight_digit: int | None,
    ) -> None:
        """Vẽ biểu đồ thanh ngang phân phối xác suất cho các lớp 0..9."""
        self._prob_canvas.delete("all")
        row_height = 20
        top_pad = 6
        bar_x0 = 24
        bar_max_w = 144

        for digit in range(10):
            prob = probabilities[digit] if digit < len(probabilities) else 0.0
            prob_clamped = max(0.0, min(1.0, float(prob)))
            y0 = top_pad + digit * row_height + 2
            y1 = y0 + 14
            y_mid = (y0 + y1) / 2.0

            self._prob_canvas.create_text(
                12,
                y_mid,
                text=str(digit),
                font=("Segoe UI", 9, "bold"),
                fill="#0F172A",
            )
            self._prob_canvas.create_rectangle(
                bar_x0,
                y0,
                bar_x0 + bar_max_w,
                y1,
                fill="#E2E8F0",
                outline="",
            )
            fill_w = bar_max_w * prob_clamped
            if fill_w > 0.0:
                bar_color = "#2563EB" if digit == highlight_digit else "#94A3B8"
                self._prob_canvas.create_rectangle(
                    bar_x0,
                    y0,
                    bar_x0 + fill_w,
                    y1,
                    fill=bar_color,
                    outline="",
                )
            self._prob_canvas.create_text(
                174,
                y_mid,
                text=f"{prob_clamped * 100:5.1f}%",
                anchor="w",
                font=("Consolas", 9),
                fill="#1E293B",
            )

    def get_canvas_image(self) -> Image.Image:
        """Trả về bản sao ảnh thang xám hiện tại trên khung vẽ."""
        return self._image.copy()

    def clear_canvas(self) -> None:
        """Xóa sạch canvas vẽ tay, ảnh xem trước và kết quả hiển thị."""
        self._canvas.delete("all")
        self._image = Image.new(
            "L",
            (self._canvas_size, self._canvas_size),
            color=0,
        )
        self._draw = ImageDraw.Draw(self._image)
        self._last_point = None
        self._preview_photo = None
        self._preview_label.configure(image="", text="Chưa có dữ liệu")
        self._result_var.set("—")
        self._result_label.configure(fg="#1E293B")
        self._detail_var.set("Vẽ chữ số hoặc mở tệp ảnh để bắt đầu")
        self._detail_label.configure(fg="#334155")
        self._draw_probabilities((), highlight_digit=None)

    def show_result(self, result: RecognitionResult) -> None:
        """Cập nhật chữ số dự đoán, ảnh 28x28 chuẩn hóa và thanh xác suất."""
        if result.is_confident and result.digit is not None:
            self._result_var.set(str(result.digit))
            self._result_label.configure(fg="#15803D")
            self._detail_var.set(result.message)
            self._detail_label.configure(fg="#15803D")
        else:
            self._result_var.set("?")
            self._result_label.configure(fg="#D97706")
            if result.digit is not None:
                detail = (
                    f"{result.message} "
                    f"(cao nhất: {result.digit}, {result.confidence * 100:.1f}%)"
                )
            else:
                detail = result.message
            self._detail_var.set(detail)
            self._detail_label.configure(fg="#D97706")

        if result.processed_image is not None:
            scaled = np.clip(
                np.rint(result.processed_image * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8)
            preview_img = Image.fromarray(scaled, mode="L").resize(
                (112, 112),
                Image.Resampling.NEAREST,
            )
            self._preview_photo = ImageTk.PhotoImage(
                preview_img,
                master=self._root,
            )
            self._preview_label.configure(image=self._preview_photo, text="")
        else:
            self._preview_photo = None
            self._preview_label.configure(image="", text="Không có ảnh 28x28")

        self._draw_probabilities(
            result.probabilities,
            highlight_digit=result.digit,
        )

    def show_warning(self, message: str) -> None:
        """Hiển thị cảnh báo trạng thái (ví dụ canvas trống)."""
        self._result_var.set("!")
        self._result_label.configure(fg="#D97706")
        self._detail_var.set(message)
        self._detail_label.configure(fg="#D97706")
        if self._show_dialogs:
            messagebox.showwarning("Cảnh báo", message, parent=self._root)

    def show_error(self, message: str) -> None:
        """Hiển thị thông báo lỗi nghiệp vụ hoặc lỗi đọc tệp."""
        self._result_var.set("Lỗi")
        self._result_label.configure(fg="#DC2626")
        self._detail_var.set(message)
        self._detail_label.configure(fg="#DC2626")
        if self._show_dialogs:
            messagebox.showerror("Lỗi", message, parent=self._root)

    def set_status(self, message: str) -> None:
        """Cập nhật dòng chữ trên thanh trạng thái đáy cửa sổ."""
        self._status_var.set(message)
