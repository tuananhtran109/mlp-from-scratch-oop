"""Kiểm thử đơn vị cho TrainController (UC5) và EvaluateController (UC6)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import pytest

from digitapp.common.paths import resource_path
from digitapp.config.app_config import AppConfig
from digitapp.controllers import (
    EvaluateController,
    ModelController,
    NNError,
    TrainController,
)
from digitapp.exceptions import DataFormatError
from digitapp.metrics import ConfusionMatrix
from nnlib.exceptions import InvalidConfigError, ModelFileError, StateError
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Layer, Sequential
from nnlib.models import IModelRepository


class _SpyRepository(IModelRepository):
    """Repository giả kiểm chứng Dependency Injection cho Train/Evaluate."""

    def __init__(self) -> None:
        self.saved_paths: list[str] = []
        self.loaded_paths: list[str] = []
        self.last_model: Layer | None = None

    def save(self, model: Layer, path: str) -> None:
        self.saved_paths.append(path)
        self.last_model = model

    def load(self, path: str) -> Layer:
        self.loaded_paths.append(path)
        assert self.last_model is not None
        return self.last_model


def _make_offline_config(raw_dir: str, model_path: str) -> dict[str, Any]:
    """Tạo cấu hình mẫu gọn nhẹ cho kiểm thử offline trên fixture IDX."""
    return {
        "data": {"raw_dir": raw_dir, "val_ratio": 0.2, "seed": 42},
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
            "epochs": 3,
            "batch_size": 4,
            "loss": "cross_entropy",
            "optimizer": {"name": "adam", "lr": 0.01},
            "early_stopping": {"patience": 2},
        },
        "app": {"model_path": model_path, "confidence_threshold": 0.6},
    }


def _copy_idx_fixture_as(tmp_dir: Path, prefix: str) -> Path:
    """Sao chép fixture idx_sample vào tmp_dir theo tiền tố train hoặc t10k."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    src_img = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    src_lbl = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")
    shutil.copy2(src_img, tmp_dir / f"{prefix}-images-idx3-ubyte")
    shutil.copy2(src_lbl, tmp_dir / f"{prefix}-labels-idx1-ubyte")
    return tmp_dir


def test_uc5_uc6_train_and_evaluate_end_to_end_offline(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """UC5 & UC6: TrainController huấn luyện, lưu và EvaluateController đánh giá lại."""
    caplog.set_level(logging.INFO)
    raw_dir = _copy_idx_fixture_as(tmp_path / "raw", "train")
    _copy_idx_fixture_as(raw_dir, "t10k")

    repo = NpzModelRepository(base_path=tmp_path)
    train_ctrl = TrainController(repository=repo)
    eval_ctrl = EvaluateController(repository=repo)

    cfg = _make_offline_config(str(raw_dir), "artifacts/mnist_test_mlp")
    train_result = train_ctrl.train(cfg)

    assert isinstance(train_result["model"], Sequential)
    assert len(train_result["history"]) == 3
    assert train_result["train_samples"] == 8
    assert train_result["val_samples"] == 2
    assert (tmp_path / "artifacts" / "mnist_test_mlp.json").is_file()
    assert (tmp_path / "artifacts" / "mnist_test_mlp.npz").is_file()
    assert "train_loss" in train_result["final_metrics"]

    eval_result = eval_ctrl.evaluate(
        "artifacts/mnist_test_mlp",
        data_dir=raw_dir,
        batch_size=4,
    )
    assert eval_result["num_samples"] == 10
    assert eval_result["loss"] >= 0.0
    assert 0.0 <= eval_result["accuracy"] <= 1.0
    assert isinstance(eval_result["confusion_matrix"], ConfusionMatrix)
    assert eval_result["confusion_matrix"].total == 10
    assert "T\\P" in eval_result["table"]
    assert any("UC5 train hoàn tất" in r.message for r in caplog.records)
    assert any("UC6 evaluate hoàn tất" in r.message for r in caplog.records)


def test_uc5_train_controller_overrides_and_di_repository(tmp_path: Path) -> None:
    """TrainController hỗ trợ ghi đè sang SGD, tắt patience và tiêm repository."""
    img_path = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    lbl_path = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")

    spy_repo = _SpyRepository()
    model_ctrl = ModelController(repository=spy_repo)
    train_ctrl = TrainController(model_controller=model_ctrl)
    assert train_ctrl.repository is spy_repo
    assert train_ctrl.model_controller is model_ctrl

    cfg = _make_offline_config("unused_dir", "saved/spy_mlp")
    # Kiểm chứng đổi sang SGD + tắt EarlyStopping qua overrides
    res = train_ctrl.train(
        cfg,
        overrides={
            "optimizer_name": "sgd",
            "lr": 0.05,
            "momentum": 0.5,
            "epochs": 2,
            "patience": None,
            "model_path": "saved/overridden_mlp",
        },
        images_path=img_path,
        labels_path=lbl_path,
    )

    assert len(res["history"]) == 2
    assert res["stopped_early"] is False
    assert spy_repo.saved_paths == ["saved/overridden_mlp"]

    eval_ctrl = EvaluateController(repository=spy_repo)
    eval_res = eval_ctrl.evaluate(
        "saved/overridden_mlp",
        images_path=img_path,
        labels_path=lbl_path,
        batch_size=5,
    )
    assert spy_repo.loaded_paths == ["saved/overridden_mlp"]
    assert eval_res["num_samples"] == 10


def test_train_and_evaluate_controllers_validation_and_error_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Controller kiểm tra đầu vào, ghi log lỗi và không nuốt ngoại lệ NNError."""
    caplog.set_level(logging.ERROR)
    assert issubclass(DataFormatError, NNError)

    with pytest.raises(InvalidConfigError):
        TrainController(repository="bad_repo")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        TrainController(model_controller="bad_ctrl")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        EvaluateController(repository="bad_repo")  # type: ignore[arg-type]

    repo = NpzModelRepository(base_path=tmp_path)
    train_ctrl = TrainController(repository=repo)
    eval_ctrl = EvaluateController(repository=repo)

    img_path = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    lbl_path = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")

    with pytest.raises(StateError):
        train_ctrl.train(AppConfig())  # AppConfig chưa load -> StateError
    with pytest.raises(InvalidConfigError):
        train_ctrl.train(
            _make_offline_config(str(tmp_path), "m"),
            overrides={"unknown_key": 1},
            images_path=img_path,
            labels_path=lbl_path,
        )
    with pytest.raises(InvalidConfigError):
        train_ctrl.train(
            _make_offline_config(str(tmp_path), "m"),
            overrides={"loss": "huber"},
            images_path=img_path,
            labels_path=lbl_path,
        )
    with pytest.raises(DataFormatError):
        train_ctrl.train(_make_offline_config(str(tmp_path / "missing_raw"), "m"))

    with pytest.raises(ModelFileError):
        eval_ctrl.evaluate(
            "non_existent_model",
            images_path=img_path,
            labels_path=lbl_path,
        )
    with pytest.raises(InvalidConfigError):
        eval_ctrl.evaluate("m", batch_size=True)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        eval_ctrl.evaluate("m", images_path=img_path, labels_path=None)

    # Mọi lỗi khi gọi train/evaluate đều được ghi nhận qua logging mức ERROR
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) >= 5
    assert isinstance(Dense(1, 1), Layer)
