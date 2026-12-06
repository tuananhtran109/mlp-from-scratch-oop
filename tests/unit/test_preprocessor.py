"""Kiểm thử đơn vị cho DigitPreprocessor (Chỉ tiêu T20, Rule R10 & R12)."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitapp.common.paths import resource_path
from digitapp.data import DigitPreprocessor
from digitapp.exceptions import DataFormatError, EmptyCanvasError
from nnlib.exceptions import InvalidConfigError


def _center_of_mass(img_2d: np.ndarray) -> tuple[float, float]:
    """Tính tọa độ tâm khối lượng (cy, cx) của ảnh 2D không âm."""
    total = float(np.sum(img_2d))
    assert total > 0.0
    rows, cols = np.indices(img_2d.shape, dtype=np.float64)
    cy = float(np.sum(rows * img_2d) / total)
    cx = float(np.sum(cols * img_2d) / total)
    return cy, cx


def test_preprocessor_centers_offcenter_stroke_and_normalizes_t20(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T20 (R10): Nét lệch góc được cắt, co 20x20, đưa tâm khối lượng về (14,14)±1."""
    caplog.set_level(logging.DEBUG)
    preprocessor = DigitPreprocessor()
    assert preprocessor.target_size == 28
    assert preprocessor.box_size == 20
    assert preprocessor.empty_threshold == pytest.approx(1e-6)

    # Vẽ chữ L bất đối xứng lệch hẳn về góc trên-trái của canvas 280x280
    img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 15, 40, 115], fill=255)
    draw.rectangle([20, 95, 110, 115], fill=255)

    vec = preprocessor.process(img)
    assert vec.shape == (1, 784)
    assert vec.dtype == np.float32
    assert float(vec.min()) >= 0.0
    assert float(vec.max()) <= 1.0
    assert float(vec.max()) > 0.5

    cy, cx = _center_of_mass(vec.reshape(28, 28))
    assert abs(cy - 14.0) <= 1.0
    assert abs(cx - 14.0) <= 1.0
    assert any("DigitPreprocessor(R10)" in r.message for r in caplog.records)

    # Kiểm chứng __call__ trả kết quả giống hệt process()
    np.testing.assert_allclose(preprocessor(img), vec)


def test_preprocessor_thin_stroke_aspect_ratio_and_com_toggle() -> None:
    """Co giữ tỉ lệ với nét mảnh (số 1) và hỗ trợ bật/tắt dịch tâm khối lượng (E6)."""
    preprocessor = DigitPreprocessor()
    canvas = np.zeros((280, 280), dtype=np.uint8)
    # Nét dọc mỏng ở mép phải, kèm một gạch chân ngắn lệch trái ở đáy
    canvas[30:230, 200:215] = 255
    canvas[210:230, 150:215] = 255

    with_com = preprocessor.process_to_2d(canvas, center_by_mass=True)
    without_com = preprocessor.process_to_2d(canvas, center_by_mass=False)

    cy_com, cx_com = _center_of_mass(with_com)
    assert abs(cy_com - 14.0) <= 1.0
    assert abs(cx_com - 14.0) <= 1.0
    assert not np.array_equal(with_com, without_com)


def test_preprocessor_auto_invert_rgb_rgba_and_real_fixture() -> None:
    """Hỗ trợ auto_invert nền trắng chữ đen, ảnh RGB/RGBA và fixture thật."""
    preprocessor = DigitPreprocessor()

    # Ảnh nền trắng (255), nét đen (0) dạng RGB -> auto_invert=True đảo thành nền đen
    white_bg = Image.new("RGB", (280, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(white_bg)
    draw.ellipse([80, 70, 200, 210], outline=(0, 0, 0), width=20)

    vec_inv = preprocessor.process(white_bg, auto_invert=True)
    img_2d = vec_inv.reshape(28, 28)
    assert float(img_2d[0, 0]) == 0.0
    assert float(img_2d.max()) > 0.5
    cy, cx = _center_of_mass(img_2d)
    assert abs(cy - 14.0) <= 1.0
    assert abs(cx - 14.0) <= 1.0

    # Ảnh RGBA nền trong suốt với nét trắng
    rgba_img = Image.new("RGBA", (140, 140), color=(0, 0, 0, 0))
    rgba_draw = ImageDraw.Draw(rgba_img)
    rgba_draw.line([(30, 30), (110, 110)], fill=(255, 255, 255, 255), width=14)
    vec_rgba = preprocessor.process(rgba_img)
    assert vec_rgba.shape == (1, 784)
    assert float(vec_rgba.max()) > 0.5

    # Ảnh mẫu vẽ tay thật trong fixtures
    fixture_path = resource_path("tests/fixtures/drawn_digits/0_a_01.png")
    with Image.open(fixture_path) as real_img:
        real_vec = preprocessor.process(real_img)
    assert real_vec.shape == (1, 784)
    assert real_vec.dtype == np.float32
    ry, rx = _center_of_mass(real_vec.reshape(28, 28))
    assert abs(ry - 14.0) <= 1.0
    assert abs(rx - 14.0) <= 1.0


def test_preprocessor_empty_canvas_and_invalid_inputs() -> None:
    """Canvas trống ném EmptyCanvasError; cấu hình/ảnh lỗi ném ngoại lệ rõ ràng."""
    preprocessor = DigitPreprocessor()

    with pytest.raises(EmptyCanvasError):
        preprocessor.process(Image.new("L", (280, 280), color=0))

    with pytest.raises(EmptyCanvasError):
        preprocessor.process(np.zeros((280, 280), dtype=np.float32))

    with pytest.raises(EmptyCanvasError):
        preprocessor.process(Image.new("RGBA", (100, 100), color=(0, 0, 0, 0)))

    for bad_kwargs in (
        {"target_size": 0},
        {"target_size": True},
        {"box_size": 0},
        {"box_size": 29, "target_size": 28},
        {"empty_threshold": -0.1},
        {"empty_threshold": True},
        {"empty_threshold": float("nan")},
    ):
        with pytest.raises(InvalidConfigError):
            DigitPreprocessor(**bad_kwargs)  # type: ignore[arg-type]

    for bad_img in (
        "not_an_image",
        np.zeros((28,), dtype=np.float32),
        np.zeros((28, 28, 2), dtype=np.float32),
        np.ones((28, 28), dtype=bool),
        np.full((28, 28), -1.0, dtype=np.float32),
        np.full((28, 28), 300.0, dtype=np.float32),
        np.full((28, 28), float("nan"), dtype=np.float32),
    ):
        with pytest.raises(DataFormatError):
            preprocessor.process(bad_img)  # type: ignore[arg-type]
