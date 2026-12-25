"""Kiểm thử đơn vị cho script thực nghiệm E1–E5 (offline trên dữ liệu tổng hợp)."""

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from scripts.run_experiments import (
    build_default_specs,
    load_mnist_splits,
    main,
    run_experiments,
    save_experiment_outputs,
)


def _write_synthetic_mnist(
    raw_dir: Path,
    n_train: int = 40,
    n_test: int = 20,
) -> None:
    """Tạo bộ 4 tệp MNIST .gz tổng hợp nhỏ để test runner ngoại tuyến."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    for prefix, count in (("train", n_train), ("t10k", n_test)):
        imgs = rng.integers(0, 256, size=(count, 28, 28), dtype=np.uint8)
        lbls = np.arange(count, dtype=np.uint8) % 10
        with gzip.open(raw_dir / f"{prefix}-images-idx3-ubyte.gz", "wb") as f:
            f.write(struct.pack(">IIII", 2051, count, 28, 28))
            f.write(imgs.tobytes())
        with gzip.open(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", "wb") as f:
            f.write(struct.pack(">II", 2049, count))
            f.write(lbls.tobytes())


def test_run_experiments_smoke_and_outputs(tmp_path: Path) -> None:
    """Chạy thử E1 và E4 rút gọn trên dữ liệu tổng hợp, xuất JSON/Markdown/model."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "report"
    baseline_path = tmp_path / "models" / "baseline"
    _write_synthetic_mnist(raw_dir)

    train_ds, val_ds, test_ds = load_mnist_splits(raw_dir, val_ratio=0.2, seed=42)
    assert len(train_ds) == 32
    assert len(val_ds) == 8
    assert len(test_ds) == 20

    specs = build_default_specs(epochs=2, batch_size=16, seed=42, selected={"e1", "e4"})
    assert len(specs) == 3  # 1 E1 + 2 E4

    results = run_experiments(
        specs, train_ds, val_ds, test_ds, save_baseline_to=baseline_path
    )
    assert len(results) == 3
    assert (tmp_path / "models" / "baseline.json").is_file()
    assert (tmp_path / "models" / "baseline.npz").is_file()

    json_path, md_path = save_experiment_outputs(results, out_dir)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload) == 3
    assert "# Kết quả thực nghiệm siêu tham số MNIST (E1–E5)" in md_path.read_text(
        encoding="utf-8"
    )


def test_run_experiments_cli_missing_data_returns_error(tmp_path: Path) -> None:
    """Trả mã lỗi khác 0 nếu thiếu dữ liệu MNIST IDX."""
    with pytest.raises(FileNotFoundError):
        load_mnist_splits(tmp_path)

    assert (
        main(
            [
                "--raw-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--experiments",
                "e1",
            ]
        )
        == 1
    )
