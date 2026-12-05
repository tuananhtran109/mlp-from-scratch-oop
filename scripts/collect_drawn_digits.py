"""Công cụ Tkinter thu thập bộ ảnh chữ số vẽ tay 280x280 (nền đen, nét trắng)."""

from __future__ import annotations

import argparse
import re
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CANVAS_SIZE: int = 280
DEFAULT_BRUSH_WIDTH: int = 20
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validate_author(author: str) -> str:
    """Chuẩn hóa mã tác giả dùng để đặt tên tệp (vd 'a' hoặc 'b')."""
    if not isinstance(author, str):
        raise ValueError(f"author phải là chuỗi, nhận được {author!r}.")
    cleaned = author.strip().lower()
    if not cleaned or not re.fullmatch(r"[a-z0-9_-]+", cleaned):
        raise ValueError(
            f"author chỉ được chứa chữ, số, '-' hoặc '_', nhận được {author!r}."
        )
    return cleaned


def scan_existing_samples(
    output_dir: Path,
    author: str,
) -> tuple[dict[int, int], dict[int, int]]:
    """Đếm số mẫu hiện có và chỉ số lớn nhất theo từng chữ số 0..9."""
    author_key = validate_author(author)
    counts = {digit: 0 for digit in range(10)}
    max_indices = {digit: 0 for digit in range(10)}
    if not output_dir.is_dir():
        return counts, max_indices

    pattern = re.compile(rf"^([0-9])_{re.escape(author_key)}_(\d+)\.png$")
    for file_path in output_dir.iterdir():
        if not file_path.is_file():
            continue
        match = pattern.match(file_path.name)
        if match:
            digit = int(match.group(1))
            index = int(match.group(2))
            counts[digit] += 1
            if index > max_indices[digit]:
                max_indices[digit] = index
    return counts, max_indices


def next_sample_path(
    output_dir: Path,
    digit: int,
    author: str,
) -> Path:
    """Sinh đường dẫn tệp tiếp theo không bị trùng cho chữ số digit."""
    if isinstance(digit, bool) or not (0 <= digit <= 9):
        raise ValueError(f"Chữ số phải thuộc 0..9, nhận được {digit!r}.")
    author_key = validate_author(author)
    _, max_indices = scan_existing_samples(output_dir, author_key)
    next_idx = max_indices[digit] + 1
    return output_dir / f"{digit}_{author_key}_{next_idx:02d}.png"


def create_blank_pil_image(size: int = CANVAS_SIZE) -> Image.Image:
    """Tạo ảnh PIL thang xám (mode 'L') nền đen thuần kích thước size x size."""
    return Image.new("L", (size, size), color=0)


def draw_stroke_segment(
    draw: ImageDraw.ImageDraw,
    x0: int | float,
    y0: int | float,
    x1: int | float,
    y1: int | float,
    brush_width: int = DEFAULT_BRUSH_WIDTH,
) -> None:
    """Vẽ đoạn nét tròn màu trắng (255) mượt trên đối tượng ImageDraw."""
    radius = brush_width / 2.0
    draw.line([(x0, y0), (x1, y1)], fill=255, width=brush_width)
    draw.ellipse([x0 - radius, y0 - radius, x0 + radius, y0 + radius], fill=255)
    draw.ellipse([x1 - radius, y1 - radius, x1 + radius, y1 + radius], fill=255)


def has_ink(image: Image.Image) -> bool:
    """Kiểm tra ảnh vẽ có nét mực trắng hay đang trống hoàn toàn."""
    return bool(np.any(np.asarray(image) > 0))


def save_digit_image(
    image: Image.Image,
    output_dir: Path,
    digit: int,
    author: str,
) -> Path:
    """Lưu ảnh chữ số 280x280 nền đen nét trắng dạng PNG vào output_dir."""
    if not has_ink(image):
        raise ValueError("Canvas đang trống, không thể lưu ảnh rỗng.")
    if image.size != (CANVAS_SIZE, CANVAS_SIZE):
        raise ValueError(
            f"Ảnh phải có kích thước {CANVAS_SIZE}x{CANVAS_SIZE}, nhận {image.size}."
        )

    gray = image.convert("L")
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = next_sample_path(output_dir, digit=digit, author=author)
    gray.save(target_path, format="PNG")
    return target_path


def find_next_incomplete_digit(
    counts: dict[int, int],
    target_per_digit: int,
    current_digit: int = 0,
) -> int:
    """Chọn chữ số tiếp theo chưa đủ chỉ tiêu (ưu tiên giữ current nếu chưa đủ)."""
    if counts.get(current_digit, 0) < target_per_digit:
        return current_digit
    for offset in range(1, 11):
        candidate = (current_digit + offset) % 10
        if counts.get(candidate, 0) < target_per_digit:
            return candidate
    return current_digit


class DigitCollectorApp:
    """Giao diện Tkinter vẽ chữ số 280x280 và lưu song song bằng Pillow."""

    def __init__(
        self,
        root: tk.Tk,
        output_dir: Path,
        *,
        author: str = "a",
        target_per_digit: int = 5,
        brush_width: int = DEFAULT_BRUSH_WIDTH,
    ) -> None:
        self._root = root
        self._output_dir = output_dir
        self._author = validate_author(author)
        self._target_per_digit = target_per_digit
        self._brush_width = brush_width

        self._pil_image = create_blank_pil_image(CANVAS_SIZE)
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        self._last_pos: tuple[int, int] | None = None
        self._saved_history: list[tuple[int, Path]] = []

        counts, _ = scan_existing_samples(self._output_dir, self._author)
        self._counts = counts
        self._active_digit = find_next_incomplete_digit(
            self._counts, self._target_per_digit, current_digit=0
        )

        self._root.title(
            f"Thu thập ảnh vẽ tay ({self._author.upper()}) - 280x280 MNIST"
        )
        self._root.resizable(False, False)

        self._digit_buttons: dict[int, tk.Button] = {}
        self._summary_var = tk.StringVar()
        self._status_var = tk.StringVar()
        self._build_ui()
        self._bind_events()
        self._refresh_labels(
            "Vẽ bằng chuột trái; Space/Enter để lưu; chuột phải/C để xóa."
        )

    def _build_ui(self) -> None:
        """Dựng bố cục cửa sổ Tkinter gồm canvas 280x280, bảng chữ số và nút bấm."""
        top_frame = tk.Frame(self._root, padx=12, pady=8)
        top_frame.pack(fill=tk.X)

        tk.Label(
            top_frame,
            textvariable=self._summary_var,
            font=("Segoe UI", 11, "bold"),
        ).pack()

        main_frame = tk.Frame(self._root, padx=12, pady=4)
        main_frame.pack()

        self._canvas = tk.Canvas(
            main_frame,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="crosshair",
            highlightthickness=2,
            highlightbackground="#666666",
        )
        self._canvas.grid(row=0, column=0, padx=(0, 12), pady=4)

        side_frame = tk.Frame(main_frame)
        side_frame.grid(row=0, column=1, sticky="n")

        tk.Label(
            side_frame,
            text="Chọn chữ số (0–9):",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))

        digits_grid = tk.Frame(side_frame)
        digits_grid.pack()
        for digit in range(10):
            btn = tk.Button(
                digits_grid,
                width=11,
                pady=4,
                font=("Segoe UI", 9, "bold"),
                command=lambda d=digit: self._select_digit(d),
            )
            btn.grid(row=digit // 2, column=digit % 2, padx=3, pady=3)
            self._digit_buttons[digit] = btn

        action_frame = tk.Frame(side_frame, pady=10)
        action_frame.pack(fill=tk.X)

        tk.Button(
            action_frame,
            text="Lưu mẫu (Space)",
            bg="#1f7a3e",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            pady=6,
            command=self.save_current,
        ).pack(fill=tk.X, pady=(0, 6))

        tk.Button(
            action_frame,
            text="Xóa canvas (C)",
            font=("Segoe UI", 9),
            pady=4,
            command=self.clear_canvas,
        ).pack(fill=tk.X, pady=(0, 6))

        tk.Button(
            action_frame,
            text="Hoàn tác ảnh vừa lưu (Z)",
            font=("Segoe UI", 9),
            pady=4,
            command=self.undo_last,
        ).pack(fill=tk.X)

        bottom_frame = tk.Frame(self._root, padx=12, pady=8)
        bottom_frame.pack(fill=tk.X)

        tk.Label(
            bottom_frame,
            textvariable=self._status_var,
            fg="#1e40af",
            font=("Segoe UI", 9),
            wraplength=500,
            justify=tk.LEFT,
        ).pack(anchor="w")

        tk.Label(
            bottom_frame,
            text=(
                "Phím tắt: Chuột trái vẽ | Chuột phải hoặc C xóa | "
                "Space/Enter lưu & tự chuyển | 0–9 đổi chữ số | Z hoàn tác"
            ),
            fg="#555555",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(4, 0))

    def _bind_events(self) -> None:
        """Gắn sự kiện chuột vẽ trên canvas và phím tắt thao tác nhanh."""
        self._canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self._canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self._canvas.bind("<ButtonPress-3>", lambda _evt: self.clear_canvas())

        self._root.bind("<space>", lambda _evt: self.save_current())
        self._root.bind("<Return>", lambda _evt: self.save_current())
        self._root.bind("<c>", lambda _evt: self.clear_canvas())
        self._root.bind("<C>", lambda _evt: self.clear_canvas())
        self._root.bind("<Delete>", lambda _evt: self.clear_canvas())
        self._root.bind("<z>", lambda _evt: self.undo_last())
        self._root.bind("<Z>", lambda _evt: self.undo_last())
        self._root.bind("<Control-z>", lambda _evt: self.undo_last())

        for digit in range(10):
            self._root.bind(str(digit), lambda _evt, d=digit: self._select_digit(d))
            self._root.bind(
                f"<KP_{digit}>", lambda _evt, d=digit: self._select_digit(d)
            )

    def _draw_point_or_segment(self, x: int, y: int) -> None:
        """Vẽ đồng thời lên Tk Canvas và ảnh PIL nội bộ."""
        x0, y0 = self._last_pos if self._last_pos is not None else (x, y)
        r = self._brush_width / 2.0
        self._canvas.create_line(
            x0,
            y0,
            x,
            y,
            fill="white",
            width=self._brush_width,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self._canvas.create_oval(
            x - r, y - r, x + r, y + r, fill="white", outline="white"
        )
        draw_stroke_segment(self._pil_draw, x0, y0, x, y, brush_width=self._brush_width)
        self._last_pos = (x, y)

    def _on_mouse_down(self, event: tk.Event[tk.Canvas]) -> None:
        """Bắt đầu nét vẽ tại vị trí nhấn chuột."""
        self._last_pos = (event.x, event.y)
        self._draw_point_or_segment(event.x, event.y)

    def _on_mouse_drag(self, event: tk.Event[tk.Canvas]) -> None:
        """Kéo chuột tiếp tục vẽ nét liền mạch."""
        self._draw_point_or_segment(event.x, event.y)

    def _on_mouse_up(self, _event: tk.Event[tk.Canvas]) -> None:
        """Kết thúc nét vẽ hiện tại."""
        self._last_pos = None

    def _select_digit(self, digit: int) -> None:
        """Đổi nhãn chữ số đang vẽ."""
        self._active_digit = digit
        self._refresh_labels(f"Đang chọn vẽ chữ số {digit}.")

    def clear_canvas(self) -> None:
        """Xóa trắng canvas và đặt lại ảnh PIL nền đen."""
        self._canvas.delete("all")
        self._pil_image = create_blank_pil_image(CANVAS_SIZE)
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        self._last_pos = None
        self._refresh_labels(f"Đã xóa canvas. Đang chọn chữ số {self._active_digit}.")

    def save_current(self) -> None:
        """Lưu ảnh hiện tại vào đĩa, xóa canvas và tự chuyển sang chữ số tiếp theo."""
        digit = self._active_digit
        try:
            saved_path = save_digit_image(
                self._pil_image,
                self._output_dir,
                digit=digit,
                author=self._author,
            )
        except ValueError as exc:
            self._refresh_labels(f"[Cảnh báo] {exc}")
            return

        self._saved_history.append((digit, saved_path))
        self._counts[digit] += 1
        self._canvas.delete("all")
        self._pil_image = create_blank_pil_image(CANVAS_SIZE)
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        self._last_pos = None

        self._active_digit = find_next_incomplete_digit(
            self._counts, self._target_per_digit, current_digit=digit
        )
        total = sum(self._counts.values())
        goal = 10 * self._target_per_digit
        if total >= goal and all(
            v >= self._target_per_digit for v in self._counts.values()
        ):
            self._refresh_labels(
                f"Đã lưu {saved_path.name} — Hoàn tất đủ {goal}/{goal} ảnh!"
            )
        else:
            self._refresh_labels(
                f"Đã lưu {saved_path.name}. Tiếp theo: vẽ chữ số {self._active_digit}."
            )

    def undo_last(self) -> None:
        """Xóa ảnh vừa lưu gần nhất trong phiên hiện tại để vẽ lại."""
        if not self._saved_history:
            self._refresh_labels("Chưa có ảnh nào trong phiên hiện tại để hoàn tác.")
            return
        digit, last_path = self._saved_history.pop()
        if last_path.exists():
            last_path.unlink()
        self._counts[digit] = max(0, self._counts[digit] - 1)
        self._active_digit = digit
        self._refresh_labels(
            f"Đã hoàn tác và xóa {last_path.name}. Hãy vẽ lại số {digit}."
        )

    def _refresh_labels(self, status_text: str) -> None:
        """Cập nhật bộ đếm tiến độ và màu sắc các nút chữ số."""
        total = sum(self._counts.values())
        goal = 10 * self._target_per_digit
        self._summary_var.set(
            f"Đang vẽ số: {self._active_digit}   |   "
            f"Tiến độ ({self._author}): {total}/{goal} ảnh"
        )
        self._status_var.set(status_text)

        for digit, btn in self._digit_buttons.items():
            cnt = self._counts[digit]
            btn.configure(text=f"Số {digit}: {cnt}/{self._target_per_digit}")
            if digit == self._active_digit:
                btn.configure(bg="#2563eb", fg="white")
            elif cnt >= self._target_per_digit:
                btn.configure(bg="#dcfce7", fg="#166534")
            else:
                btn.configure(bg="#f3f4f6", fg="#111827")


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh mở giao diện thu thập ảnh chữ số vẽ tay."""
    parser = argparse.ArgumentParser(
        description="Mở canvas Tkinter 280x280 thu thập bộ ảnh chữ số vẽ tay."
    )
    parser.add_argument(
        "--author",
        default="a",
        help="Ký hiệu người vẽ đặt trong tên tệp (mặc định: a).",
    )
    parser.add_argument(
        "--target-per-digit",
        type=int,
        default=5,
        help="Số ảnh mục tiêu cho mỗi chữ số 0..9 (mặc định: 5 -> 50 ảnh).",
    )
    parser.add_argument(
        "--brush-width",
        type=int,
        default=DEFAULT_BRUSH_WIDTH,
        help="Độ dày nét vẽ tính theo pixel (mặc định: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "tests" / "fixtures" / "drawn_digits",
        help="Thư mục lưu tệp PNG (mặc định: tests/fixtures/drawn_digits).",
    )
    parser.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Tự động đóng cửa sổ sau N mili-giây (phục vụ kiểm tra).",
    )
    args = parser.parse_args(argv)

    if args.target_per_digit <= 0:
        print("[LỖI]: --target-per-digit phải là số nguyên dương.", file=sys.stderr)
        return 1
    if args.brush_width <= 0:
        print("[LỖI]: --brush-width phải là số nguyên dương.", file=sys.stderr)
        return 1

    try:
        validate_author(args.author)
    except ValueError as exc:
        print(f"[LỖI]: {exc}", file=sys.stderr)
        return 1

    root = tk.Tk()
    _ = DigitCollectorApp(
        root,
        args.output_dir,
        author=args.author,
        target_per_digit=args.target_per_digit,
        brush_width=args.brush_width,
    )
    if args.auto_close_ms is not None:
        root.after(args.auto_close_ms, root.destroy)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
