"""Kiểm thử đơn vị (offline) cho script verify_mnist_subset."""

from __future__ import annotations

from pathlib import Path

import pytest

from digitapp.common.paths import resource_path
from nnlib.exceptions import InvalidConfigError
from scripts.verify_mnist_subset import _find_idx_pair, run_mnist_experiment


def test_verify_mnist_subset_runs_on_idx_fixture() -> None:
    """Chạy hàm thử nghiệm trên fixture 10 ảnh mẫu mà không phụ thuộc data/raw."""
    img_path = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    lbl_path = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")

    history, val_eval, cm = run_mnist_experiment(
        images_path=img_path,
        labels_path=lbl_path,
        limit=10,
        epochs=4,
        batch_size=4,
        optimizer_name="adam",
        lr=0.01,
        val_ratio=0.2,
        seed=42,
    )

    losses = history.get_metric("train_loss")
    assert len(losses) == 4
    assert losses[-1] < losses[0]
    assert 0.0 <= val_eval["accuracy"] <= 1.0
    assert cm.total == 2


def test_verify_mnist_subset_invalid_params(tmp_path: Path) -> None:
    """Tham số limit < 2, optimizer lạ hoặc thiếu dữ liệu ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        _find_idx_pair(tmp_path)

    with pytest.raises(InvalidConfigError):
        run_mnist_experiment(limit=1)

    with pytest.raises(InvalidConfigError):
        run_mnist_experiment(limit=True)  # type: ignore[arg-type]

    img_path = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    lbl_path = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")
    with pytest.raises(InvalidConfigError):
        run_mnist_experiment(
            images_path=img_path,
            labels_path=lbl_path,
            limit=10,
            epochs=1,
            optimizer_name="rmsprop",
        )
