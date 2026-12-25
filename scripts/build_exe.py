"""Script đóng gói ứng dụng GUI bằng PyInstaller (hỗ trợ onefile và onedir)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def get_project_root() -> Path:
    """Trả về đường dẫn gốc dự án tính tương đối từ vị trí script."""
    return Path(__file__).resolve().parents[1]


def build_pyinstaller_command(
    mode: str = "onefile",
    name: str = "digitapp_gui",
    entry: str = "src/digitapp/gui/__main__.py",
    console: bool = False,
    project_root: Path | None = None,
) -> list[str]:
    """Tạo danh sách tham số dòng lệnh an toàn để gọi PyInstaller."""
    if mode not in ("onefile", "onedir"):
        raise ValueError(f"mode phải là 'onefile' hoặc 'onedir', nhận được: {mode!r}.")
    if not name.strip():
        raise ValueError("Tên tệp thực thi đầu ra không được rỗng.")

    root = (project_root or get_project_root()).resolve()
    entry_path = (root / entry).resolve()
    if not entry_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp điểm vào: {entry_path}")

    src_dir = (root / "src").resolve()
    build_dir = (root / "build").resolve()
    dist_dir = (root / "dist").resolve()

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        f"--{mode}",
        "--name",
        name,
        "--paths",
        str(src_dir),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(build_dir),
        "--specpath",
        str(build_dir),
    ]

    if not console:
        cmd.append("--noconsole")

    for data_folder in ("config", "models"):
        folder_path = (root / data_folder).resolve()
        if folder_path.is_dir():
            cmd.extend(["--add-data", f"{folder_path}{os.pathsep}{data_folder}"])

    cmd.append(str(entry_path))
    return cmd


def main(argv: list[str] | None = None) -> int:
    """Phân tích tham số và chạy PyInstaller đóng gói ứng dụng."""
    parser = argparse.ArgumentParser(
        description="Đóng gói digitapp GUI thành tệp thực thi bằng PyInstaller."
    )
    parser.add_argument(
        "--mode",
        choices=("onefile", "onedir"),
        default="onefile",
        help="Chế độ đóng gói PyInstaller (mặc định: onefile).",
    )
    parser.add_argument(
        "--name",
        default="digitapp_gui",
        help="Tên tệp thực thi đầu ra (mặc định: digitapp_gui).",
    )
    parser.add_argument(
        "--entry",
        default="src/digitapp/gui/__main__.py",
        help="Đường dẫn tương đối tới tệp điểm vào Python.",
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Giữ cửa sổ console để gỡ lỗi khi cần.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in lệnh PyInstaller sẽ chạy mà không thực thi.",
    )
    args = parser.parse_args(argv)

    cmd = build_pyinstaller_command(
        mode=args.mode,
        name=args.name,
        entry=args.entry,
        console=args.console,
    )
    print("Lệnh PyInstaller:", " ".join(cmd))
    if args.dry_run:
        return 0

    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
