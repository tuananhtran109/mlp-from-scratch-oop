"""Kiểm thử đơn vị cho script tạo fixture tests/fixtures/mnist_tiny.npz."""

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from scripts.make_mnist_tiny import create_mnist_tiny, main


def _write_synthetic_idx_gz(raw_dir: Path, samples_per_digit: int = 25) -> None:
    """Sinh cặp tệp MNIST .gz tổng hợp trong raw_dir với số mẫu cân bằng."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    total = 10 * samples_per_digit
    rng = np.random.default_rng(123)
    images = rng.integers(0, 256, size=(total, 28, 28), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.uint8), samples_per_digit)

    with gzip.open(raw_dir / "t10k-images-idx3-ubyte.gz", "wb") as f:
        f.write(struct.pack(">IIII", 2051, total, 28, 28))
        f.write(images.tobytes())

    with gzip.open(raw_dir / "t10k-labels-idx1-ubyte.gz", "wb") as f:
        f.write(struct.pack(">II", 2049, total))
        f.write(labels.tobytes())


def test_create_mnist_tiny_balanced_200_samples(tmp_path: Path) -> None:
    """Sinh đúng 200 mẫu (20 mẫu mỗi chữ số 0..9), chuẩn hóa [0, 1] và tái lập."""
    raw_dir = tmp_path / "raw"
    _write_synthetic_idx_gz(raw_dir, samples_per_digit=25)

    out_1 = tmp_path / "out1" / "mnist_tiny.npz"
    out_2 = tmp_path / "out2" / "mnist_tiny.npz"
    create_mnist_tiny(raw_dir, out_1, per_class=20, seed=42)
    create_mnist_tiny(raw_dir, out_2, per_class=20, seed=42)

    assert out_1.is_file()
    with (
        np.load(out_1, allow_pickle=False) as d1,
        np.load(out_2, allow_pickle=False) as d2,
    ):
        assert d1["images"].shape == (200, 784)
        assert d1["images"].dtype == np.float32
        assert d1["labels"].shape == (200,)
        assert d1["labels"].dtype == np.int64
        assert d1["images"].min() >= 0.0
        assert d1["images"].max() <= 1.0

        counts = np.bincount(d1["labels"], minlength=10)
        assert np.array_equal(counts, np.full(10, 20))
        assert np.array_equal(d1["images"], d2["images"])
        assert np.array_equal(d1["labels"], d2["labels"])


def test_make_mnist_tiny_errors_and_cli(tmp_path: Path) -> None:
    """Báo lỗi rõ khi thiếu dữ liệu nguồn hoặc thiếu số mẫu cho một chữ số."""
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    out_file = tmp_path / "mnist_tiny.npz"

    with pytest.raises(FileNotFoundError):
        create_mnist_tiny(empty_dir, out_file)

    assert main(["--raw-dir", str(empty_dir), "--output", str(out_file)]) == 1

    small_raw = tmp_path / "small_raw"
    _write_synthetic_idx_gz(small_raw, samples_per_digit=5)
    with pytest.raises(ValueError, match="không đủ"):
        create_mnist_tiny(small_raw, out_file, per_class=20)
