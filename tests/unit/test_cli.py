"""Kiểm thử đơn vị cho giao diện dòng lệnh digitapp.cli và quy tắc 4 tầng."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from digitapp.cli import CliApp, build_parser, main
from digitapp.common.paths import get_project_root, resource_path
from digitapp.controllers import RecognitionController


def _prepare_cli_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Chuẩn bị thư mục dữ liệu IDX fixture và tệp config.json tạm cho test offline."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    src_img = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    src_lbl = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")
    for prefix in ("train", "t10k"):
        shutil.copy2(src_img, raw_dir / f"{prefix}-images-idx3-ubyte")
        shutil.copy2(src_lbl, raw_dir / f"{prefix}-labels-idx1-ubyte")

    model_path = tmp_path / "models" / "cli_mlp"
    cfg_data: dict[str, Any] = {
        "data": {"raw_dir": str(raw_dir), "val_ratio": 0.2, "seed": 42},
        "model": {
            "layers": [
                {"type": "dense", "in_features": 784, "out_features": 16, "init": "he"},
                {"type": "relu"},
                {
                    "type": "dense",
                    "in_features": 16,
                    "out_features": 10,
                    "init": "xavier",
                },
                {"type": "softmax"},
            ]
        },
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "loss": "cross_entropy",
            "optimizer": {"name": "adam", "lr": 0.01},
            "early_stopping": {"patience": 2},
        },
        "app": {"model_path": str(model_path), "confidence_threshold": 0.6},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    return cfg_path, model_path


def test_cli_obeys_four_layer_import_rule() -> None:
    """Các tệp trong digitapp.cli chỉ được import digitapp.controllers."""
    cli_dir = get_project_root() / "src" / "digitapp" / "cli"
    py_files = list(cli_dir.glob("*.py"))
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
                        ) or alias.name.startswith("digitapp.cli")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("nnlib")
                if node.module.startswith("digitapp."):
                    assert node.module.startswith(
                        "digitapp.controllers"
                    ) or node.module.startswith("digitapp.cli")


def test_cli_parser_supports_train_evaluate_predict() -> None:
    """Parser nhận đúng 3 lệnh con train, evaluate, predict và các cờ tùy chọn."""
    parser = build_parser()

    train_args = parser.parse_args(
        ["train", "--epochs", "5", "--optimizer", "sgd", "--lr", "0.1"]
    )
    assert train_args.command == "train"
    assert train_args.epochs == 5
    assert train_args.optimizer_name == "sgd"
    assert train_args.lr == 0.1

    eval_args = parser.parse_args(["evaluate", "--batch-size", "64"])
    assert eval_args.command == "evaluate"
    assert eval_args.batch_size == 64

    pred_args = parser.parse_args(
        ["predict", "sample.png", "--threshold", "0.75", "--no-auto-invert"]
    )
    assert pred_args.command == "predict"
    assert pred_args.image_path == "sample.png"
    assert pred_args.threshold == 0.75
    assert pred_args.no_auto_invert is True


def test_cli_train_and_evaluate_offline_roundtrip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lệnh CLI train và evaluate chạy thông suốt offline, ghi log và trả mã thoát 0."""
    cfg_path, model_path = _prepare_cli_workspace(tmp_path)
    log_file = tmp_path / "logs" / "cli.log"

    exit_train = main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--epochs",
            "2",
            "--optimizer",
            "sgd",
            "--lr",
            "0.05",
            "--momentum",
            "0.5",
            "--no-early-stopping",
            "--log-file",
            str(log_file),
        ]
    )
    assert exit_train == 0
    assert model_path.with_suffix(".json").is_file()
    assert model_path.with_suffix(".npz").is_file()
    assert log_file.is_file()
    assert "UC5 train hoàn tất" in log_file.read_text(encoding="utf-8")

    train_out = capsys.readouterr().out
    assert "Huấn luyện hoàn tất" in train_out

    exit_eval = main(
        [
            "evaluate",
            "--config",
            str(cfg_path),
            "--batch-size",
            "4",
        ]
    )
    assert exit_eval == 0
    eval_out = capsys.readouterr().out
    assert "Đánh giá hoàn tất trên 10 mẫu" in eval_out
    assert "Ma trận nhầm lẫn" in eval_out


def test_cli_errors_return_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI trả mã thoát khác 0 và ghi thông báo ra stderr khi có lỗi nghiệp vụ."""
    exit_missing_cfg = main(
        ["train", "--config", str(tmp_path / "missing_config.json")]
    )
    assert exit_missing_cfg != 0
    assert "Lỗi:" in capsys.readouterr().err

    cfg_path, _ = _prepare_cli_workspace(tmp_path)
    exit_missing_model = main(
        [
            "evaluate",
            "--config",
            str(cfg_path),
            "--model-path",
            str(tmp_path / "no_such_model"),
        ]
    )
    assert exit_missing_model != 0
    assert "Lỗi:" in capsys.readouterr().err

    exit_pred_no_img = main(["predict"])
    assert exit_pred_no_img != 0
    assert "Lỗi:" in capsys.readouterr().err

    exit_pred_missing_img = main(
        ["predict", str(tmp_path / "missing_digit.png"), "--config", str(cfg_path)]
    )
    assert exit_pred_missing_img != 0
    assert "Lỗi:" in capsys.readouterr().err


def test_cli_predict_end_to_end_and_edge_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lệnh CLI predict chạy UC8 thông suốt, hỗ trợ --threshold và cảnh báo rỗng."""
    cfg_path, model_path = _prepare_cli_workspace(tmp_path)
    log_file = tmp_path / "logs" / "predict.log"

    assert (
        main(
            [
                "train",
                "--config",
                str(cfg_path),
                "--epochs",
                "1",
                "--no-early-stopping",
            ]
        )
        == 0
    )
    capsys.readouterr()

    img_path = tmp_path / "digit_sample.png"
    img = Image.new("L", (140, 140), color=255)
    draw = ImageDraw.Draw(img)
    draw.line([(70, 25), (70, 115)], fill=0, width=14)
    img.save(img_path)

    exit_ok = main(
        [
            "predict",
            str(img_path),
            "--config",
            str(cfg_path),
            "--log-file",
            str(log_file),
        ]
    )
    assert exit_ok == 0
    out_ok = capsys.readouterr().out
    assert "Tệp ảnh:" in out_ok
    assert "Top-3 xác suất:" in out_ok
    assert ("Dự đoán:" in out_ok) or ("Không chắc chắn" in out_ok)
    assert log_file.is_file()
    assert "UC8 recognize_file" in log_file.read_text(encoding="utf-8")

    exit_uncertain = main(
        [
            "predict",
            "--image",
            str(img_path),
            "--config",
            str(cfg_path),
            "--model-path",
            str(model_path),
            "--threshold",
            "0.9999",
        ]
    )
    assert exit_uncertain == 0
    out_uncertain = capsys.readouterr().out
    assert "Không chắc chắn" in out_uncertain
    assert "Lớp cao nhất:" in out_uncertain

    empty_img = tmp_path / "empty_canvas.png"
    Image.new("L", (100, 100), color=0).save(empty_img)
    exit_empty = main(
        ["predict", str(empty_img), "--config", str(cfg_path), "--no-auto-invert"]
    )
    assert exit_empty != 0
    assert "Cảnh báo:" in capsys.readouterr().err

    custom_controller = RecognitionController()
    app = CliApp(recognition_controller=custom_controller)
    assert app.recognition_controller is custom_controller
    assert app.run(["predict", str(img_path), "--config", str(cfg_path)]) == 0
    assert custom_controller.is_model_loaded is True
