"""Kiểm thử cấu trúc import GUI và cấu hình script đóng gói PyInstaller."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from digitapp.common.paths import get_project_root
from scripts.build_exe import build_pyinstaller_command


def test_gui_module_import_safe_and_numpy_probe() -> None:
    """Import digitapp.gui.__main__ không mở cửa sổ và kiểm tra NumPy hợp lệ."""
    from digitapp.gui import __main__ as gui_main

    summary = gui_main.verify_numpy_runtime()
    assert "NumPy" in summary
    assert "float32" in summary

    args = gui_main._parse_args(["--auto-close-ms", "150"])
    assert args.auto_close_ms == 150


def test_gui_obeys_four_layer_import_rule() -> None:
    """Các tệp trong digitapp.gui chỉ được import digitapp.controllers trong dự án."""
    gui_dir = get_project_root() / "src" / "digitapp" / "gui"
    py_files = list(gui_dir.glob("*.py"))
    assert py_files

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("nnlib")
                    if alias.name.startswith("digitapp."):
                        assert alias.name.startswith("digitapp.controllers")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("nnlib")
                if node.module.startswith("digitapp."):
                    assert node.module.startswith("digitapp.controllers")


def test_build_exe_command_construction(tmp_path: Path) -> None:
    """build_pyinstaller_command dựng đúng cờ --onefile/--onedir và --add-data."""
    entry_file = tmp_path / "src" / "digitapp" / "gui" / "__main__.py"
    entry_file.parent.mkdir(parents=True)
    entry_file.write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "config").mkdir()
    (tmp_path / "models").mkdir()

    cmd_onefile = build_pyinstaller_command(
        mode="onefile",
        name="demo_app",
        entry="src/digitapp/gui/__main__.py",
        project_root=tmp_path,
    )
    assert "--onefile" in cmd_onefile
    assert "--noconsole" in cmd_onefile
    assert f"{(tmp_path / 'config').resolve()}{os.pathsep}config" in cmd_onefile
    assert f"{(tmp_path / 'models').resolve()}{os.pathsep}models" in cmd_onefile
    assert str(entry_file.resolve()) == cmd_onefile[-1]

    cmd_onedir = build_pyinstaller_command(
        mode="onedir",
        name="demo_app",
        entry="src/digitapp/gui/__main__.py",
        console=True,
        project_root=tmp_path,
    )
    assert "--onedir" in cmd_onedir
    assert "--noconsole" not in cmd_onedir


def test_build_exe_invalid_inputs(tmp_path: Path) -> None:
    """Tham số mode sai hoặc thiếu entry phải ném lỗi rõ ràng."""
    with pytest.raises(ValueError):
        build_pyinstaller_command(mode="invalid", project_root=tmp_path)

    with pytest.raises(ValueError):
        build_pyinstaller_command(name="   ", project_root=tmp_path)

    with pytest.raises(FileNotFoundError):
        build_pyinstaller_command(entry="missing.py", project_root=tmp_path)
