"""Điểm vào tạm thời cho cửa sổ Tkinter rỗng có import numpy (thử đóng gói sớm)."""

from __future__ import annotations

import argparse
import tkinter as tk
from collections.abc import Sequence

import numpy as np


def verify_numpy_runtime() -> str:
    """Kiểm tra nhanh thư viện NumPy hoạt động bình thường trong môi trường chạy."""
    sample = np.array([1.0, 2.0], dtype=np.float32)
    total = float(np.sum(sample))
    return f"NumPy {np.__version__} sẵn sàng (dtype={sample.dtype}, sum={total:.1f})"


def create_smoke_window(
    title: str = "Nhận diện chữ số viết tay - Kiểm tra đóng gói",
) -> tk.Tk:
    """Khởi tạo cửa sổ Tkinter rỗng tối thiểu kèm thông tin kiểm tra NumPy."""
    root = tk.Tk()
    root.title(title)
    root.geometry("420x180")
    root.resizable(False, False)

    status_text = verify_numpy_runtime()
    label = tk.Label(
        root,
        text=f"Cửa sổ Tkinter khởi động thành công\n{status_text}",
        padx=16,
        pady=24,
        justify=tk.CENTER,
    )
    label.pack(expand=True, fill=tk.BOTH)
    return root


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho điểm vào GUI thử nghiệm."""
    parser = argparse.ArgumentParser(
        description="Mở cửa sổ Tkinter thử nghiệm đóng gói PyInstaller."
    )
    parser.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Tự động đóng cửa sổ sau N mili-giây (phục vụ kiểm tra tự động).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Khởi chạy vòng lặp giao diện Tkinter và trả về mã thoát."""
    args = _parse_args(argv)
    if args.auto_close_ms is not None and args.auto_close_ms <= 0:
        raise ValueError("--auto-close-ms phải là số nguyên dương.")

    root = create_smoke_window()
    if args.auto_close_ms is not None:
        root.after(args.auto_close_ms, root.destroy)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
