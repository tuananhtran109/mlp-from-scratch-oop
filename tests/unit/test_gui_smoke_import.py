"""Kiểm thử cấu trúc import GUI, smoke ứng dụng Tkinter và script đóng gói."""

from __future__ import annotations

import ast
import json
import os
import tkinter as tk
from pathlib import Path
from typing import Any

import pytest

from digitapp.common.paths import get_project_root, resource_path
from scripts.build_exe import build_pyinstaller_command


def test_gui_module_import_safe_and_numpy_probe() -> None:
    """Import digitapp.gui và __main__ không mở cửa sổ và parse tham số chuẩn."""
    from digitapp.gui import (
        DigitRecognizerApp,
        DrawingCanvasView,
        IRecognitionView,
        RecognitionPresenter,
        main,
    )
    from digitapp.gui import __main__ as gui_main

    assert DigitRecognizerApp is not None
    assert DrawingCanvasView is not None
    assert IRecognitionView is not None
    assert RecognitionPresenter is not None
    assert callable(main)

    summary = gui_main.verify_numpy_runtime()
    assert "NumPy" in summary
    assert "float32" in summary

    args = gui_main._parse_args(
        ["--config", "cfg.json", "--model-path", "m", "--auto-close-ms", "150"]
    )
    assert args.config == "cfg.json"
    assert args.model_path == "m"
    assert args.auto_close_ms == 150


def test_gui_obeys_four_layer_import_rule() -> None:
    """Các tệp trong digitapp.gui chỉ được import digitapp.controllers hoặc gui."""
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
                        assert alias.name.startswith(
                            "digitapp.controllers"
                        ) or alias.name.startswith("digitapp.gui")
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0
                if node.module:
                    assert not node.module.startswith("nnlib")
                    if node.module.startswith("digitapp."):
                        assert node.module.startswith(
                            "digitapp.controllers"
                        ) or node.module.startswith("digitapp.gui")


def test_gui_app_withdrawn_smoke_and_logging(tmp_path: Path) -> None:
    """Smoke test DigitRecognizerApp với cửa sổ ẩn: vẽ, dự đoán, xóa và ghi log."""
    from digitapp.gui import DigitRecognizerApp

    model_path = resource_path("models/mnist_mlp")
    log_dir = tmp_path / "logs"
    cfg_data: dict[str, Any] = {
        "data": {"raw_dir": "data/raw", "val_ratio": 0.1, "seed": 42},
        "model": {
            "layers": [
                {
                    "type": "dense",
                    "in_features": 784,
                    "out_features": 10,
                    "init": "xavier",
                },
                {"type": "softmax"},
            ]
        },
        "training": {
            "epochs": 1,
            "batch_size": 8,
            "loss": "cross_entropy",
            "optimizer": {"name": "adam", "lr": 0.001},
        },
        "app": {
            "model_path": str(model_path),
            "confidence_threshold": 0.6,
            "canvas_size": 280,
            "brush_width": 20,
            "log_dir": str(log_dir),
        },
    }
    cfg_path = tmp_path / "gui_config.json"
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    try:
        app = DigitRecognizerApp(config_path=cfg_path, show_dialogs=False)
        root, view, presenter = app.build(withdraw=True)
    except tk.TclError as exc:
        pytest.skip(f"Môi trường không hỗ trợ hiển thị Tkinter: {exc}")

    try:
        assert presenter.controller.is_model_loaded is True
        assert view.canvas_size == 280
        assert view.brush_width == 20

        empty_res = presenter.on_predict_drawing()
        assert empty_res is not None
        assert empty_res.is_empty is True

        view.draw_stroke(140, 40, 140, 240)
        drawn_res = presenter.on_predict_drawing()
        assert drawn_res is not None
        assert drawn_res.is_empty is False
        assert len(drawn_res.probabilities) == 10

        presenter.on_clear()
        assert presenter.last_result is None
        assert view.result_text == "—"
    finally:
        root.destroy()

    assert app.run(auto_close_ms=80, withdraw=True) == 0
    assert (log_dir / "gui.log").is_file()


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
