"""Kiểm thử đơn vị cho script thực nghiệm E6 trên bộ ảnh vẽ tay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nnlib.initializers import ZerosInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Sequential, Softmax
from scripts.run_experiment_e6 import (
    discover_drawn_samples,
    extract_top_confusions,
    main,
    parse_sample_filename,
    run_e6_experiment,
    save_e6_report,
)


def _create_asymmetric_digit_image(
    path: Path,
    *,
    heavy_side: str,
) -> None:
    """Tạo ảnh 280x280 có khối mực lệch trọng tâm trong chính bounding box."""
    img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    if heavy_side == "left":
        # Khối mực chính ở bên trái, chấm nhỏ ở bên phải kéo rộng bounding box
        draw.rectangle([20, 80, 75, 190], fill=255)
        draw.rectangle([235, 130, 243, 138], fill=255)
    else:
        # Khối mực chính ở bên phải, chấm nhỏ ở bên trái kéo rộng bounding box
        draw.rectangle([195, 80, 250, 190], fill=255)
        draw.rectangle([25, 130, 33, 138], fill=255)
    img.save(path, format="PNG")


def _build_and_save_toy_model(model_dir: Path) -> Path:
    """Tạo mô hình nhỏ 784 -> 10 cố định và lưu qua NpzModelRepository."""
    dense = Dense(
        in_features=784,
        out_features=10,
        weight_initializer=ZerosInitializer(),
    )
    weights = np.zeros((784, 10), dtype=np.float32)
    # Khi dịch tâm khối lượng, khối mực chính được kéo vào vùng trung tâm (cols 10..18)
    # nên lớp 1 thắng; khi không dịch tâm, khối mực kẹt ở hai rìa trái/phải -> lớp 0.
    center_mask = np.zeros((28, 28), dtype=np.float32)
    center_mask[8:20, 11:17] = 1.0
    edge_mask = np.zeros((28, 28), dtype=np.float32)
    edge_mask[8:20, 3:8] = 1.0
    edge_mask[8:20, 20:25] = 1.0

    weights[:, 1] = center_mask.reshape(-1) * 0.2
    weights[:, 0] = edge_mask.reshape(-1) * 0.2
    dense.weights.data = weights
    dense.bias.data = np.zeros(10, dtype=np.float32)

    model = Sequential([dense, Softmax()], name="toy_e6_mlp")
    repo = NpzModelRepository()
    target = model_dir / "toy_e6_mlp"
    repo.save(model, str(target))
    return target


def test_parse_and_discover_drawn_samples(tmp_path: Path) -> None:
    """Phân tích tên tệp hợp lệ, bỏ qua tệp lạ và sắp xếp ổn định."""
    assert parse_sample_filename(tmp_path / "missing.png") is None
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "invalid_name.png").write_bytes(b"123")
    _create_asymmetric_digit_image(tmp_path / "1_B_02.png", heavy_side="left")
    _create_asymmetric_digit_image(tmp_path / "0_a_01.png", heavy_side="left")
    _create_asymmetric_digit_image(tmp_path / "1_a_01.png", heavy_side="right")

    samples = discover_drawn_samples(tmp_path)
    assert [s.path.name for s in samples] == [
        "0_a_01.png",
        "1_a_01.png",
        "1_B_02.png",
    ]
    assert samples[2].author == "b"
    assert samples[2].label == 1
    assert samples[2].sample_index == 2

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    try:
        discover_drawn_samples(empty_dir)
    except ValueError as exc:
        assert "Không tìm thấy" in str(exc)
    else:
        raise AssertionError("Phải báo ValueError khi thư mục không có mẫu hợp lệ.")

    try:
        discover_drawn_samples(tmp_path / "does_not_exist")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Phải báo FileNotFoundError khi thiếu thư mục ảnh.")


def test_extract_top_confusions_ordering() -> None:
    """Bỏ qua đường chéo chính và sắp xếp cặp nhầm giảm dần theo số lần."""
    matrix = np.zeros((10, 10), dtype=np.int64)
    matrix[4, 4] = 8
    matrix[4, 9] = 3
    matrix[3, 5] = 5
    matrix[7, 1] = 3

    top = extract_top_confusions(matrix, top_k=2)
    assert top == [
        {"true": 3, "pred": 5, "count": 5},
        {"true": 4, "pred": 9, "count": 3},
    ]


def test_run_e6_experiment_compares_centering_and_saves_report(
    tmp_path: Path,
) -> None:
    """Chạy E6 đủ 2 chế độ dịch/không dịch tâm và xuất JSON/Markdown hợp lệ."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = _build_and_save_toy_model(model_dir)

    img_dir = tmp_path / "drawn"
    img_dir.mkdir()
    _create_asymmetric_digit_image(img_dir / "1_a_01.png", heavy_side="left")
    _create_asymmetric_digit_image(img_dir / "1_b_01.png", heavy_side="right")

    report = run_e6_experiment(model_path, img_dir, threshold=0.5)
    assert report["experiment"] == "E6"
    assert report["total_samples"] == 2
    assert report["authors_count"] == {"a": 1, "b": 1}

    with_com = report["with_center_of_mass"]
    without_com = report["without_center_of_mass"]
    assert with_com["total"] == 2
    assert without_com["total"] == 2
    # Khi dịch tâm, ảnh góc được đưa vào vùng giữa nên lớp 1 thắng cả 2 mẫu
    assert with_com["accuracy"] == 1.0
    assert without_com["accuracy"] == 0.0
    assert report["accuracy_delta"] == 1.0
    assert with_com["per_author"]["a"]["accuracy"] == 1.0
    assert with_com["per_author"]["b"]["accuracy"] == 1.0

    out_dir = tmp_path / "report"
    json_path, md_path = save_e6_report(report, out_dir)
    assert json_path.is_file()
    assert md_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["total_samples"] == 2
    md_text = md_path.read_text(encoding="utf-8")
    assert "Kết quả thực nghiệm E6" in md_text
    assert "Có dịch tâm khối lượng" in md_text
    assert "Không dịch tâm khối lượng" in md_text


def test_run_e6_cli_main_success_and_error_handling(tmp_path: Path) -> None:
    """CLI main trả về 0 khi chạy thành công và trả về 1 khi cấu hình/dữ liệu lỗi."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = _build_and_save_toy_model(model_dir)

    img_dir = tmp_path / "drawn"
    img_dir.mkdir()
    _create_asymmetric_digit_image(img_dir / "1_a_01.png", heavy_side="left")

    out_dir = tmp_path / "report"
    rc_no_save = main(
        [
            "--model",
            str(model_path),
            "--input-dir",
            str(img_dir),
            "--output-dir",
            str(out_dir),
            "--no-save",
        ]
    )
    assert rc_no_save == 0
    assert not out_dir.exists()

    rc_save = main(
        [
            "--model",
            str(model_path),
            "--input-dir",
            str(img_dir),
            "--output-dir",
            str(out_dir),
            "--threshold",
            "0.5",
        ]
    )
    assert rc_save == 0
    assert (out_dir / "e6_drawn_digits_results.json").is_file()
    assert (out_dir / "e6_drawn_digits_summary.md").is_file()

    # Trường hợp lỗi: thư mục ảnh không tồn tại và ngưỡng ngoài [0, 1]
    assert (
        main(
            [
                "--model",
                str(model_path),
                "--input-dir",
                str(tmp_path / "missing_dir"),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "--model",
                str(model_path),
                "--input-dir",
                str(img_dir),
                "--threshold",
                "1.5",
            ]
        )
        == 1
    )
