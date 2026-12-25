"""Kiểm thử đơn vị cho công cụ thu thập ảnh vẽ tay collect_drawn_digits."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.collect_drawn_digits import (
    CANVAS_SIZE,
    create_blank_pil_image,
    draw_stroke_segment,
    find_next_incomplete_digit,
    has_ink,
    next_sample_path,
    save_digit_image,
    scan_existing_samples,
    validate_author,
)


def test_collect_drawn_digits_drawing_naming_and_resume(tmp_path: Path) -> None:
    """Lưu đúng ảnh PNG 280x280 nền đen nét trắng, tự tăng chỉ số khi chạy tiếp."""
    img = create_blank_pil_image()
    assert img.size == (CANVAS_SIZE, CANVAS_SIZE)
    assert img.mode == "L"
    assert not has_ink(img)

    # Từ chối lưu khi canvas trống
    with pytest.raises(ValueError, match="trống"):
        save_digit_image(img, tmp_path, digit=0, author="a")

    draw = ImageDraw.Draw(img)
    draw_stroke_segment(draw, 80, 60, 200, 220, brush_width=20)
    assert has_ink(img)

    saved_1 = save_digit_image(img, tmp_path, digit=7, author="A")
    saved_2 = save_digit_image(img, tmp_path, digit=7, author="a")
    assert saved_1.name == "7_a_01.png"
    assert saved_2.name == "7_a_02.png"

    # Kiểm tra ảnh đọc lại đúng định dạng 280x280, nền đen 0, nét trắng 255
    with Image.open(saved_1) as reloaded:
        assert reloaded.size == (280, 280)
        assert reloaded.mode == "L"
        arr = np.asarray(reloaded)
        assert int(arr[0, 0]) == 0
        assert int(arr.max()) == 255

    counts, max_indices = scan_existing_samples(tmp_path, "a")
    assert counts[7] == 2
    assert max_indices[7] == 2
    assert counts[0] == 0
    assert next_sample_path(tmp_path, digit=7, author="a").name == "7_a_03.png"


def test_collect_drawn_digits_progression_and_validation(tmp_path: Path) -> None:
    """Kiểm tra tự chuyển chữ số tiếp theo và kiểm tra tham số hợp lệ."""
    counts = {d: 5 for d in range(10)}
    counts[3] = 2
    counts[8] = 4
    assert find_next_incomplete_digit(counts, target_per_digit=5, current_digit=0) == 3
    assert find_next_incomplete_digit(counts, target_per_digit=5, current_digit=3) == 3
    assert find_next_incomplete_digit(counts, target_per_digit=5, current_digit=4) == 8

    assert validate_author("A") == "a"
    with pytest.raises(ValueError):
        validate_author("")
    with pytest.raises(ValueError):
        validate_author("bad author!")

    wrong_size = Image.new("L", (100, 100), color=255)
    with pytest.raises(ValueError, match="280x280"):
        save_digit_image(wrong_size, tmp_path, digit=1, author="a")
