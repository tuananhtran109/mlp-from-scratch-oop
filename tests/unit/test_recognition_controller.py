"""Kiểm thử đơn vị cho RecognitionController (UC7, UC8, R12 / T21)."""

from __future__ import annotations

import json
import logging
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitapp.common.paths import resource_path
from digitapp.config.app_config import AppConfig
from digitapp.controllers import RecognitionController, RecognitionResult
from digitapp.data.transforms import ITransform
from digitapp.exceptions import DataFormatError
from digitapp.predictor import Predictor
from nnlib.exceptions import InvalidConfigError, StateError
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Layer, Sequential, Softmax
from nnlib.models import IModelRepository
from nnlib.tensor import Tensor


class _SpyLayer(Layer):
    """Lớp giả lập đếm số lần gọi forward để kiểm chứng Rule R12 (T21)."""

    def __init__(self, probabilities: list[float]) -> None:
        super().__init__(name="spy_layer")
        self._probs = np.array([probabilities], dtype=np.float32)
        self.forward_calls: int = 0

    def forward(self, x: Tensor) -> Tensor:
        self.forward_calls += 1
        return Tensor(self._probs.copy())

    def backward(self, grad_out: Tensor) -> Tensor:
        return grad_out


class _SpyRepository(IModelRepository):
    """Kho lưu trữ giả lập ghi nhận số lần nạp mô hình."""

    def __init__(self, model: Layer) -> None:
        self._model = model
        self.load_calls: list[str] = []

    def save(self, model: Layer, path: str) -> None:
        raise NotImplementedError("Không dùng trong kiểm thử RecognitionController.")

    def load(self, path: str) -> Layer:
        self.load_calls.append(path)
        return self._model


class _DummyTransform(ITransform):
    """Phép biến đổi giả lập cài đặt ITransform để kiểm tra DI."""

    def __init__(self, output: np.ndarray) -> None:
        self._output = output
        self.calls: int = 0

    def __call__(self, x: Any) -> np.ndarray:
        self.calls += 1
        return self._output


def _make_stroke_array(size: int = 280) -> np.ndarray:
    """Tạo ảnh NumPy đen trắng có nét vẽ rõ ràng ở giữa."""
    img = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(img)
    draw.line([(90, 60), (90, 220)], fill=255, width=20)
    draw.line([(90, 60), (180, 60)], fill=255, width=20)
    return np.asarray(img, dtype=np.uint8)


class TestRecognitionControllerR12:
    """Bộ kiểm thử T21 cho Rule R12 trên canvas trống."""

    def test_t21_empty_canvas_never_calls_model_forward(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """T21 (R12): Canvas trống trả is_empty=True và forward_calls == 0."""
        spy_layer = _SpyLayer([0.1] * 10)
        predictor = Predictor(model=spy_layer, threshold=0.6)
        controller = RecognitionController(predictor=predictor)

        empty_inputs: list[tuple[Image.Image | np.ndarray, bool]] = [
            (np.zeros((280, 280), dtype=np.uint8), False),
            (Image.new("L", (120, 120), color=0), False),
            (Image.new("L", (120, 120), color=255), True),
            (Image.new("RGBA", (64, 64), color=(0, 0, 0, 0)), False),
        ]

        with caplog.at_level(
            logging.DEBUG,
            logger="digitapp.controllers.recognition_controller",
        ):
            for sample, invert in empty_inputs:
                res = controller.recognize_drawing(sample, auto_invert=invert)
                assert isinstance(res, RecognitionResult)
                assert res.is_empty is True
                assert res.digit is None
                assert res.probabilities == ()
                assert res.confidence == 0.0
                assert res.is_confident is False
                assert res.prediction is None
                assert res.processed_image is None
                assert res.message == RecognitionController.EMPTY_CANVAS_MESSAGE

        assert spy_layer.forward_calls == 0
        assert any("RecognitionController(R12)" in r.message for r in caplog.records)


class TestRecognitionControllerUC7AndUC8:
    """Kiểm thử UC7 nhận diện nét vẽ và UC8 nhận diện từ tệp ảnh."""

    def test_uc7_recognize_drawing_confident_and_uncertain(self) -> None:
        """UC7 trả kết quả đầy đủ, hỗ trợ R11 và bất biến RecognitionResult."""
        confident_probs = [0.02] * 10
        confident_probs[7] = 0.82
        spy_high = _SpyLayer(confident_probs)
        ctrl_high = RecognitionController(predictor=Predictor(spy_high, threshold=0.6))

        stroke = _make_stroke_array()
        res_high = ctrl_high.recognize_drawing(stroke)
        assert spy_high.forward_calls == 1
        assert res_high.is_empty is False
        assert res_high.digit == 7
        assert res_high.confidence == pytest.approx(0.82)
        assert res_high.is_confident is True
        assert res_high.message == "Dự đoán: 7 (82.0%)"
        assert res_high.prediction is not None
        assert res_high.processed_image is not None
        assert res_high.processed_image.shape == (28, 28)
        assert res_high.processed_image.dtype == np.float32
        assert 0.0 <= float(res_high.processed_image.min())
        assert float(res_high.processed_image.max()) <= 1.0

        res_same = ctrl_high.recognize_drawing(stroke)
        assert res_high == res_same

        with pytest.raises(FrozenInstanceError):
            res_high.digit = 1  # type: ignore[misc]

        uncertain_probs = [0.1] * 10
        uncertain_probs[3] = 0.45
        spy_low = _SpyLayer(uncertain_probs)
        ctrl_low = RecognitionController(predictor=Predictor(spy_low, threshold=0.6))
        res_low = ctrl_low.recognize_drawing(stroke)
        assert spy_low.forward_calls == 1
        assert res_low.is_empty is False
        assert res_low.digit == 3
        assert res_low.is_confident is False
        assert res_low.message == "Không chắc chắn"

    def test_uc7_accepts_custom_itransform(self) -> None:
        """DI preprocessor kiểu ITransform vẫn chạy qua Predictor bình thường."""
        probs = [0.05] * 10
        probs[2] = 0.55
        spy = _SpyLayer(probs)
        dummy_tf = _DummyTransform(np.ones((1, 784), dtype=np.float32))
        ctrl = RecognitionController(
            predictor=Predictor(spy, threshold=0.5),
            preprocessor=dummy_tf,
        )

        res = ctrl.recognize_drawing(np.zeros((10, 10), dtype=np.uint8))
        assert dummy_tf.calls == 1
        assert spy.forward_calls == 1
        assert res.digit == 2
        assert res.processed_image is None

    def test_uc8_recognize_file_with_npz_and_empty_png(self, tmp_path: Path) -> None:
        """UC8 đọc ảnh từ đĩa, tự đảo nền sáng và xử lý PNG trống theo R12."""
        repo = NpzModelRepository(base_path=tmp_path)
        model = Sequential([Dense(784, 10), Softmax()])
        repo.save(model, "tiny_mlp")

        dark_on_light = Image.new("L", (140, 140), color=255)
        draw = ImageDraw.Draw(dark_on_light)
        draw.ellipse((40, 25, 100, 115), outline=0, width=12)
        img_path = tmp_path / "digit_light_bg.png"
        dark_on_light.save(img_path)

        ctrl = RecognitionController(repository=repo)
        res = ctrl.recognize_file(img_path, model_path="tiny_mlp", auto_invert=True)
        assert ctrl.is_model_loaded is True
        assert ctrl.model_path == "tiny_mlp"
        assert res.is_empty is False
        assert len(res.probabilities) == 10
        assert sum(res.probabilities) == pytest.approx(1.0, abs=1e-5)

        white_img = tmp_path / "blank_white.png"
        black_img = tmp_path / "blank_black.png"
        Image.new("L", (100, 100), color=255).save(white_img)
        Image.new("L", (100, 100), color=0).save(black_img)

        probs = [0.1] * 10
        probs[0] = 0.8
        spy = _SpyLayer(probs)
        spy_repo = _SpyRepository(spy)
        ctrl_spy = RecognitionController(repository=spy_repo)
        res_white = ctrl_spy.recognize_file(
            white_img, model_path="mock_model", auto_invert=True
        )
        res_black = ctrl_spy.recognize_file(black_img, auto_invert=False)
        assert res_white.is_empty is True
        assert res_black.is_empty is True
        assert spy.forward_calls == 0
        assert spy_repo.load_calls == ["mock_model"]

    def test_uc8_recognize_file_reuses_loaded_predictor_and_real_fixture(
        self, tmp_path: Path
    ) -> None:
        """Tái sử dụng Predictor sẵn có khi chỉ đổi threshold; nhận đúng 0_a_01."""
        probs = [0.05] * 10
        probs[5] = 0.75
        spy_layer = _SpyLayer(probs)
        spy_repo = _SpyRepository(spy_layer)
        ctrl = RecognitionController(
            predictor=Predictor(spy_layer, threshold=0.6),
            repository=spy_repo,
        )

        img_file = tmp_path / "stroke.png"
        Image.fromarray(_make_stroke_array()).save(img_file)

        res_updated = ctrl.recognize_file(
            img_file, auto_invert=False, confidence_threshold=0.9
        )
        assert spy_repo.load_calls == []
        assert ctrl.confidence_threshold == pytest.approx(0.9)
        assert res_updated.is_confident is False
        assert res_updated.message == "Không chắc chắn"

        real_ctrl = RecognitionController()
        fixture_0 = resource_path("tests/fixtures/drawn_digits/0_a_01.png")
        real_res = real_ctrl.recognize_file(
            fixture_0, model_path="models/mnist_mlp", confidence_threshold=0.6
        )
        assert real_res.is_empty is False
        assert real_res.digit == 0
        assert real_res.is_confident is True

    def test_load_model_and_app_settings_from_configs(self, tmp_path: Path) -> None:
        """Nạp mô hình và tham số GUI/CLI từ dict, AppConfig và JSON tạm."""
        repo = NpzModelRepository()
        model = Sequential([Dense(784, 10), Softmax()])
        saved_path = tmp_path / "saved_mlp"
        repo.save(model, str(saved_path))

        cfg_data = {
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
                "batch_size": 16,
                "loss": "cross_entropy",
                "optimizer": {"name": "adam", "lr": 0.001},
            },
            "app": {
                "model_path": str(saved_path),
                "confidence_threshold": 0.72,
                "canvas_size": 320,
                "brush_width": 24,
                "log_dir": "logs",
            },
        }
        cfg_file = tmp_path / "cfg.json"
        cfg_file.write_text(json.dumps(cfg_data), encoding="utf-8")

        ctrl = RecognitionController()
        settings = ctrl.load_app_settings(cfg_file)
        assert settings["canvas_size"] == 320
        assert settings["brush_width"] == 24
        assert settings["confidence_threshold"] == pytest.approx(0.72)
        assert settings["log_dir"] == "logs"
        assert settings["resolved_log_dir"]

        loaded_from_dict = ctrl.load_model(config=cfg_data, confidence_threshold=0.55)
        assert loaded_from_dict.threshold == pytest.approx(0.55)
        assert ctrl.is_model_loaded is True

        app_cfg = AppConfig(cfg_file)
        app_cfg.load()
        loaded_from_cfg = ctrl.load_model(config=app_cfg)
        assert loaded_from_cfg.threshold == pytest.approx(0.72)


class TestRecognitionControllerValidationErrors:
    """Kiểm thử kiểm tra hợp lệ tham số và xử lý ngoại lệ ở controller."""

    def test_recognize_drawing_requires_loaded_model_and_bool_flags(self) -> None:
        """Gọi recognize_drawing trước khi load_model -> StateError; cờ sai -> lỗi."""
        ctrl = RecognitionController()
        with pytest.raises(StateError):
            ctrl.recognize_drawing(_make_stroke_array())

        ready_ctrl = RecognitionController(predictor=Predictor(_SpyLayer([0.5, 0.5])))
        with pytest.raises(InvalidConfigError):
            ready_ctrl.recognize_drawing(
                _make_stroke_array(),
                center_by_mass="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(InvalidConfigError):
            ready_ctrl.recognize_drawing(
                _make_stroke_array(),
                auto_invert=1,  # type: ignore[arg-type]
            )

    def test_init_and_load_reject_invalid_dependencies_and_thresholds(self) -> None:
        """Từ chối dependency sai interface hoặc threshold không hợp lệ."""
        with pytest.raises(InvalidConfigError):
            RecognitionController(predictor="bad")  # type: ignore[arg-type]
        with pytest.raises(InvalidConfigError):
            RecognitionController(preprocessor="bad")  # type: ignore[arg-type]
        with pytest.raises(InvalidConfigError):
            RecognitionController(repository="bad")  # type: ignore[arg-type]

        for bad_thresh in (True, False, float("nan"), 1.5, -0.1):
            with pytest.raises(InvalidConfigError):
                RecognitionController(confidence_threshold=bad_thresh)  # type: ignore[arg-type]

        ctrl = RecognitionController()
        with pytest.raises(InvalidConfigError):
            ctrl.load_model(
                config={
                    "data": {"raw_dir": "data/raw", "val_ratio": 0.1, "seed": 1},
                    "model": {
                        "layers": [
                            {"type": "dense", "in_features": 2, "out_features": 2}
                        ]
                    },
                    "training": {
                        "epochs": 1,
                        "batch_size": 2,
                        "loss": "mse",
                        "optimizer": {"name": "sgd", "lr": 0.1},
                    },
                    "app": {"model_path": "   ", "confidence_threshold": 0.6},
                }
            )

    def test_recognize_file_rejects_missing_corrupt_or_invalid_paths(
        self, tmp_path: Path
    ) -> None:
        """Từ chối đường dẫn rỗng/sai kiểu, không tồn tại, thư mục và PNG hỏng."""
        ctrl = RecognitionController(predictor=Predictor(_SpyLayer([0.2, 0.8])))

        for bad_path in ("", "   ", 123):
            with pytest.raises(InvalidConfigError):
                ctrl.recognize_file(bad_path)  # type: ignore[arg-type]

        with pytest.raises(DataFormatError):
            ctrl.recognize_file(tmp_path / "does_not_exist.png")

        with pytest.raises(DataFormatError):
            ctrl.recognize_file(tmp_path)

        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"not-a-valid-png-header")
        with pytest.raises(DataFormatError):
            ctrl.recognize_file(corrupt)
