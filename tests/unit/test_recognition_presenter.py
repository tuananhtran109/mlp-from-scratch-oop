"""Kiểm thử đơn vị độc lập màn hình cho RecognitionPresenter (mẫu MVP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitapp.common.paths import resource_path
from digitapp.controllers import RecognitionController, RecognitionResult
from digitapp.gui import IRecognitionView, RecognitionPresenter
from digitapp.predictor import Predictor
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Layer, Sequential, Softmax
from nnlib.tensor import Tensor


class _SpyLayer(Layer):
    """Lớp giả lập đếm số lần gọi forward để kiểm chứng Rule R12."""

    def __init__(self, probabilities: list[float]) -> None:
        super().__init__(name="spy_presenter_layer")
        self._probs = np.array([probabilities], dtype=np.float32)
        self.forward_calls: int = 0

    def forward(self, x: Tensor) -> Tensor:
        self.forward_calls += 1
        return Tensor(self._probs.copy())

    def backward(self, grad_out: Tensor) -> Tensor:
        return grad_out


class _FakeRecognitionView(IRecognitionView):
    """View giả lập ghi nhận tương tác MVP mà không cần màn hình Tkinter."""

    def __init__(self, image: Image.Image | None = None) -> None:
        self.canvas_image: Image.Image = (
            image if image is not None else Image.new("L", (280, 280), color=0)
        )
        self.results: list[RecognitionResult] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.statuses: list[str] = []
        self.clear_calls: int = 0

    def get_canvas_image(self) -> Image.Image:
        return self.canvas_image.copy()

    def clear_canvas(self) -> None:
        self.clear_calls += 1
        self.canvas_image = Image.new("L", self.canvas_image.size, color=0)

    def show_result(self, result: RecognitionResult) -> None:
        self.results.append(result)

    def show_warning(self, message: str) -> None:
        self.warnings.append(message)

    def show_error(self, message: str) -> None:
        self.errors.append(message)

    def set_status(self, message: str) -> None:
        self.statuses.append(message)


def _make_drawn_digit_image(size: int = 280) -> Image.Image:
    """Tạo ảnh PIL nền đen nét trắng có nét vẽ chữ số đơn giản."""
    img = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(img)
    draw.line([(120, 50), (120, 230)], fill=255, width=22)
    return img


def _write_temp_config(
    tmp_path: Path,
    model_path: str | Path,
    *,
    threshold: float = 0.6,
) -> Path:
    """Ghi tệp config.json tạm để kiểm thử khởi tạo Presenter."""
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
            "confidence_threshold": threshold,
            "canvas_size": 300,
            "brush_width": 22,
            "log_dir": str(tmp_path / "logs"),
        },
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(cfg_data), encoding="utf-8")
    return cfg_file


class TestRecognitionPresenterInit:
    """Kiểm thử khởi tạo DI và initialize() của RecognitionPresenter."""

    def test_init_rejects_invalid_dependencies(self) -> None:
        """Từ chối view hoặc controller không đúng kiểu/giao diện."""
        fake_view = _FakeRecognitionView()
        ctrl = RecognitionController()

        with pytest.raises(TypeError):
            RecognitionPresenter(
                view="not_a_view",  # type: ignore[arg-type]
                controller=ctrl,
            )
        with pytest.raises(TypeError):
            RecognitionPresenter(
                view=fake_view,
                controller="not_a_controller",  # type: ignore[arg-type]
            )

    def test_initialize_loads_model_and_settings_or_reports_error(
        self, tmp_path: Path
    ) -> None:
        """initialize() nạp thành công từ config hoặc báo lỗi qua View."""
        repo = NpzModelRepository()
        model = Sequential([Dense(784, 10), Softmax()])
        saved_model = tmp_path / "demo_mlp"
        repo.save(model, str(saved_model))
        cfg_file = _write_temp_config(tmp_path, saved_model, threshold=0.65)

        fake_view = _FakeRecognitionView()
        ctrl = RecognitionController(repository=repo)
        presenter = RecognitionPresenter(view=fake_view, controller=ctrl)

        assert presenter.view is fake_view
        assert presenter.controller is ctrl
        assert presenter.initialize(config=cfg_file) is True
        assert ctrl.is_model_loaded is True
        assert presenter.settings["canvas_size"] == 300
        assert presenter.settings["brush_width"] == 22
        assert fake_view.errors == []
        assert any("Sẵn sàng" in s for s in fake_view.statuses)

        bad_view = _FakeRecognitionView()
        bad_presenter = RecognitionPresenter(
            view=bad_view,
            controller=RecognitionController(),
        )
        assert bad_presenter.initialize(config=tmp_path / "missing.json") is False
        assert len(bad_view.errors) == 1
        assert bad_view.statuses[-1] == "Chưa nạp được mô hình"


class TestRecognitionPresenterActions:
    """Kiểm thử luồng UC7, UC8, R11, R12 và xóa canvas qua Presenter."""

    def test_on_predict_drawing_confident_and_uncertain(self) -> None:
        """UC7 cập nhật show_result cho cả trường hợp tự tin và không chắc chắn."""
        probs_high = [0.02] * 10
        probs_high[4] = 0.82
        spy_high = _SpyLayer(probs_high)
        view_high = _FakeRecognitionView(_make_drawn_digit_image())
        pres_high = RecognitionPresenter(
            view=view_high,
            controller=RecognitionController(predictor=Predictor(spy_high, 0.6)),
        )

        res_high = pres_high.on_predict_drawing()
        assert res_high is not None
        assert res_high.digit == 4
        assert res_high.is_confident is True
        assert pres_high.last_result == res_high
        assert spy_high.forward_calls == 1
        assert len(view_high.results) == 1
        assert view_high.warnings == []
        assert view_high.errors == []
        assert "Dự đoán: 4" in view_high.statuses[-1]

        probs_low = [0.1] * 10
        probs_low[8] = 0.42
        spy_low = _SpyLayer(probs_low)
        view_low = _FakeRecognitionView(_make_drawn_digit_image())
        pres_low = RecognitionPresenter(
            view=view_low,
            controller=RecognitionController(predictor=Predictor(spy_low, 0.6)),
        )

        res_low = pres_low.on_predict_drawing()
        assert res_low is not None
        assert res_low.digit == 8
        assert res_low.is_confident is False
        assert res_low.message == "Không chắc chắn"
        assert len(view_low.results) == 1
        assert view_low.statuses[-1] == "Không chắc chắn"

    def test_on_predict_drawing_empty_canvas_respects_r12(self) -> None:
        """R12: Canvas trống hiển thị cảnh báo, không gọi show_result và forward."""
        probs = [0.1] * 10
        spy = _SpyLayer(probs)
        view = _FakeRecognitionView(Image.new("L", (280, 280), color=0))
        presenter = RecognitionPresenter(
            view=view,
            controller=RecognitionController(predictor=Predictor(spy, 0.6)),
        )

        result = presenter.on_predict_drawing()
        assert result is not None
        assert result.is_empty is True
        assert spy.forward_calls == 0
        assert view.results == []
        assert view.warnings == [RecognitionController.EMPTY_CANVAS_MESSAGE]
        assert view.statuses[-1] == RecognitionController.EMPTY_CANVAS_MESSAGE
        assert view.errors == []

    def test_on_predict_file_flows_and_real_fixture(self, tmp_path: Path) -> None:
        """UC8 xử lý hủy chọn, PNG hợp lệ, PNG trống, PNG hỏng và mẫu thật."""
        probs = [0.01] * 10
        probs[6] = 0.91
        spy = _SpyLayer(probs)
        view = _FakeRecognitionView()
        presenter = RecognitionPresenter(
            view=view,
            controller=RecognitionController(predictor=Predictor(spy, 0.6)),
        )

        assert presenter.on_predict_file(None) is None
        assert presenter.on_predict_file("   ") is None
        assert view.errors == []
        assert view.warnings == []
        assert view.results == []

        valid_png = tmp_path / "digit_6.png"
        dark_on_white = Image.new("L", (140, 140), color=255)
        draw = ImageDraw.Draw(dark_on_white)
        draw.ellipse((45, 25, 95, 115), outline=0, width=14)
        dark_on_white.save(valid_png)

        res_file = presenter.on_predict_file(valid_png)
        assert res_file is not None
        assert res_file.digit == 6
        assert spy.forward_calls == 1
        assert len(view.results) == 1
        assert "digit_6.png" in view.statuses[-1]

        empty_png = tmp_path / "blank.png"
        Image.new("L", (120, 120), color=255).save(empty_png)
        res_empty = presenter.on_predict_file(empty_png)
        assert res_empty is not None
        assert res_empty.is_empty is True
        assert spy.forward_calls == 1
        assert len(view.warnings) == 1

        assert presenter.on_predict_file(tmp_path / "no_such_file.png") is None
        assert len(view.errors) == 1
        assert "Lỗi" in view.statuses[-1]

        corrupt_png = tmp_path / "bad.png"
        corrupt_png.write_bytes(b"corrupt")
        assert presenter.on_predict_file(corrupt_png) is None
        assert len(view.errors) == 2

        real_view = _FakeRecognitionView()
        real_ctrl = RecognitionController()
        real_pres = RecognitionPresenter(view=real_view, controller=real_ctrl)
        assert real_pres.initialize(model_path="models/mnist_mlp") is True
        fixture_0 = resource_path("tests/fixtures/drawn_digits/0_a_01.png")
        real_res = real_pres.on_predict_file(fixture_0)
        assert real_res is not None
        assert real_res.digit == 0
        assert real_res.is_confident is True

    def test_on_clear_and_unloaded_model_error(self) -> None:
        """on_clear xóa canvas; dự đoán khi chưa nạp mô hình báo show_error."""
        unloaded_view = _FakeRecognitionView(_make_drawn_digit_image())
        unloaded_pres = RecognitionPresenter(
            view=unloaded_view,
            controller=RecognitionController(),
        )
        assert unloaded_pres.on_predict_drawing() is None
        assert len(unloaded_view.errors) == 1
        assert unloaded_view.statuses[-1] == "Lỗi khi nhận diện nét vẽ"

        probs = [0.05] * 10
        probs[1] = 0.75
        view = _FakeRecognitionView(_make_drawn_digit_image())
        pres = RecognitionPresenter(
            view=view,
            controller=RecognitionController(predictor=Predictor(_SpyLayer(probs))),
        )
        assert pres.on_predict_drawing() is not None
        assert pres.last_result is not None

        pres.on_clear()
        assert pres.last_result is None
        assert view.clear_calls == 1
        assert "Đã xóa khung vẽ" in view.statuses[-1]
