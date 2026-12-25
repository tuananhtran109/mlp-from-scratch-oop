"""Kiểm thử tính đồng bộ của 2 sơ đồ tuần tự phân hệ B với nhật ký chạy thực tế."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from digitapp.common.paths import get_project_root
from digitapp.config.app_config import AppConfig
from digitapp.controllers import (
    RecognitionController,
    RecognitionResult,
    TrainController,
)
from digitapp.gui.presenter import IRecognitionView, RecognitionPresenter
from nnlib.initializers import ZerosInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Sequential, Softmax


class _StubRecognitionView(IRecognitionView):
    """View giả lập phục vụ kiểm thử luồng MVP của sơ đồ tuần tự (4)."""

    def __init__(self, image: Image.Image) -> None:
        self.image = image
        self.results: list[RecognitionResult] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.statuses: list[str] = []

    def get_canvas_image(self) -> Image.Image:
        return self.image.copy()

    def clear_canvas(self) -> None:
        self.image = Image.new("L", self.image.size, color=0)

    def show_result(self, result: RecognitionResult) -> None:
        self.results.append(result)

    def show_warning(self, message: str) -> None:
        self.warnings.append(message)

    def show_error(self, message: str) -> None:
        self.errors.append(message)

    def set_status(self, message: str) -> None:
        self.statuses.append(message)


def _make_minimal_train_config(
    raw_dir: Path,
    model_path: Path,
) -> AppConfig:
    """Tạo cấu hình nhỏ gọn chạy nhanh trên fixture idx_sample."""
    raw_cfg: dict[str, Any] = {
        "data": {"raw_dir": str(raw_dir), "val_ratio": 0.2, "seed": 42},
        "model": {
            "layers": [
                {
                    "type": "dense",
                    "in_features": 784,
                    "out_features": 10,
                    "init": "xavier",
                    "seed": 42,
                },
                {"type": "softmax"},
            ]
        },
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "loss": "cross_entropy",
            "optimizer": {"name": "sgd", "lr": 0.1, "momentum": 0.9},
            "early_stopping": {"patience": 3},
        },
        "app": {
            "model_path": str(model_path),
            "confidence_threshold": 0.6,
            "canvas_size": 280,
            "brush_width": 20,
            "log_dir": "logs",
        },
    }
    return AppConfig.from_dict(raw_cfg)


def test_sequence_diagrams_b_file_has_two_mermaid_diagrams() -> None:
    """Checklist #7: Tài liệu sơ đồ tuần tự B có đủ 2 khối sequenceDiagram hợp lệ."""
    seq_file = get_project_root() / "docs" / "uml" / "sequence_diagrams_b.md"
    assert seq_file.is_file()

    content = seq_file.read_text(encoding="utf-8")
    assert content.count("sequenceDiagram") >= 2

    for symbol in (
        "TrainController",
        "Trainer",
        "LoggingCallback",
        "EarlyStopping",
        "DrawingCanvasView",
        "RecognitionPresenter",
        "RecognitionController",
        "DigitPreprocessor",
        "Predictor",
    ):
        assert symbol in content


def test_sequence_diagram_3_training_step_matches_runtime_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sơ đồ tuần tự (3): Luồng huấn luyện khớp thứ tự log thực tế."""
    idx_dir = get_project_root() / "tests" / "fixtures" / "idx_sample"
    model_target = tmp_path / "trained_seq3"
    cfg = _make_minimal_train_config(idx_dir, model_target)

    controller = TrainController(repository=NpzModelRepository(tmp_path))
    with caplog.at_level(logging.DEBUG):
        result = controller.train(
            cfg,
            images_path=idx_dir / "t10k-images-idx3-ubyte",
            labels_path=idx_dir / "t10k-labels-idx1-ubyte",
        )

    assert len(result["history"]) == 2
    assert (tmp_path / "trained_seq3.json").is_file()

    relevant = [
        (rec.name, rec.levelname, rec.message)
        for rec in caplog.records
        if rec.name in {"digitapp.controllers.model_controller", "digitapp.training"}
    ]
    assert len(relevant) == 6
    assert "UC1 build_model thành công" in relevant[0][2]
    assert "Bắt đầu huấn luyện" in relevant[1][2]
    assert "Epoch 1:" in relevant[2][2]
    assert "Epoch 2:" in relevant[3][2]
    assert "Kết thúc huấn luyện" in relevant[4][2]
    assert "UC4 save_model đã lưu mô hình" in relevant[5][2]


def test_sequence_diagram_4_gui_recognition_matches_debug_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sơ đồ tuần tự (4): Luồng vẽ tay -> tiền xử lý -> dự đoán khớp log DEBUG."""
    repo = NpzModelRepository(tmp_path)
    model = Sequential(
        [
            Dense(784, 10, weight_initializer=ZerosInitializer()),
            Softmax(),
        ],
        name="seq4_toy",
    )
    repo.save(model, "seq4_toy")

    drawn_img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(drawn_img)
    draw.line([(120, 60), (140, 220)], fill=255, width=20)

    view = _StubRecognitionView(drawn_img)
    ctrl = RecognitionController(repository=repo)
    presenter = RecognitionPresenter(view=view, controller=ctrl)
    assert presenter.initialize(model_path="seq4_toy") is True

    watched_loggers = {
        "digitapp.gui.presenter",
        "digitapp.controllers.recognition_controller",
        "digitapp.data.preprocessor",
        "digitapp.predictor",
    }

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        res_ok = presenter.on_predict_drawing()

    assert res_ok is not None
    assert not res_ok.is_empty
    assert len(view.results) == 1

    trace_ok = [
        (rec.name, rec.levelname, rec.message)
        for rec in caplog.records
        if rec.name in watched_loggers
    ]
    assert [name for name, _, _ in trace_ok] == [
        "digitapp.gui.presenter",
        "digitapp.controllers.recognition_controller",
        "digitapp.data.preprocessor",
        "digitapp.predictor",
        "digitapp.controllers.recognition_controller",
    ]
    assert "nhận sự kiện dự đoán nét vẽ" in trace_ok[0][2]
    assert "RecognitionController(UC7): tiền xử lý nét vẽ" in trace_ok[1][2]
    assert "DigitPreprocessor(R10):" in trace_ok[2][2]
    assert "Predictor(R11):" in trace_ok[3][2]
    assert "RecognitionController(UC7): digit=" in trace_ok[4][2]

    # Nhánh 2 (R12): canvas trống không gọi Predictor/model.forward
    view.clear_canvas()
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        res_empty = presenter.on_predict_drawing()

    assert res_empty is not None
    assert res_empty.is_empty is True
    assert len(view.warnings) == 1

    trace_empty = [
        (rec.name, rec.levelname, rec.message)
        for rec in caplog.records
        if rec.name in watched_loggers
    ]
    assert [name for name, _, _ in trace_empty] == [
        "digitapp.gui.presenter",
        "digitapp.controllers.recognition_controller",
        "digitapp.controllers.recognition_controller",
    ]
    assert "RecognitionController(R12): canvas trống, bỏ qua suy luận." in (
        trace_empty[2][2]
    )
