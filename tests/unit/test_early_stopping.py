"""Kiểm thử đơn vị cho EarlyStopping (T17, R8) và CheckpointCallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nnlib.exceptions import InvalidConfigError, StateError
from nnlib.initializers import ZerosInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Layer, ReLU, Sequential
from nnlib.losses import MSELoss
from nnlib.models.repository import IModelRepository
from nnlib.optim.sgd import SGD
from nnlib.tensor import Tensor
from nnlib.training import CheckpointCallback, EarlyStopping, ICallback, Trainer


class _SpyRepository(IModelRepository):
    """Repository giả lưu ảnh chụp trọng số mỗi lần save() để kiểm chứng thứ tự lưu."""

    def __init__(self) -> None:
        self.saved_snapshots: list[tuple[str, dict[str, np.ndarray]]] = []

    def save(self, model: Layer, path: str) -> None:
        snapshot = {k: v.copy() for k, v in model.state_dict().items()}
        self.saved_snapshots.append((path, snapshot))

    def load(self, path: str) -> Layer:
        raise NotImplementedError


class _RecordingWeightCallback(ICallback):
    """Ghi lại bản sao trọng số và lịch sử val_loss tại cuối mỗi epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[dict[str, np.ndarray]] = []
        self.val_losses: list[float] = []

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        assert self.trainer is not None
        assert logs is not None
        self.snapshots.append(
            {k: v.copy() for k, v in self.trainer.model.state_dict().items()}
        )
        self.val_losses.append(float(logs["val_loss"]))


def test_early_stopping_stops_after_patience_and_restores_best_t17() -> None:
    """Kiểm thử T17 (R8): Dừng sau patience epoch và khôi phục trọng số tốt nhất."""
    # Mạng 1 -> 1 học y = 2*x trên tập train, trong khi val có điểm nhiễu làm val_loss
    # giảm rồi tăng vọt khi mô hình tiếp tục cập nhật.
    model = Sequential([Dense(1, 1, weight_initializer=ZerosInitializer())])
    recorder = _RecordingWeightCallback()
    early_stop = EarlyStopping(patience=2, min_delta=0.0, restore_best_weights=True)

    trainer = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(lr=0.125, momentum=0.0),
        callbacks=[recorder, early_stop],
    )

    train_loader = [
        (
            np.array([[1.0]], dtype=np.float32),
            np.array([[2.0]], dtype=np.float32),
        )
    ]
    # Với Dense(1, 1) (có cả weights và bias, ban đầu = 0) và lr=0.125:
    # Epoch 1: w=b=0.5, y_pred=1.0 -> val_loss=(1.0-1.0)^2 = 0.0 (tốt nhất)
    # Epoch 2: w=b=0.75, y_pred=1.5 -> val_loss=0.25 (wait=1)
    # Epoch 3: w=b=0.875, y_pred=1.75 -> val_loss=0.5625 (wait=2 -> dừng!)
    val_loader = [
        (
            np.array([[1.0]], dtype=np.float32),
            np.array([[1.0]], dtype=np.float32),
        )
    ]

    history = trainer.fit(train_loader, epochs=10, val_loader=val_loader)

    assert len(history) == 3
    assert trainer.stop_requested is True
    assert early_stop.best_epoch == 1
    assert early_stop.best == pytest.approx(0.0, abs=1e-6)
    assert early_stop.wait == 2

    best_snapshot = recorder.snapshots[0]
    current_state = model.state_dict()
    for key, expected_arr in best_snapshot.items():
        np.testing.assert_allclose(
            current_state[key], expected_arr, rtol=1e-6, atol=1e-6
        )


def test_early_stopping_restores_best_weights_at_train_end_without_stopping() -> None:
    """Nếu chạy hết số epoch mà cuối kỳ tệ hơn giữa kỳ, vẫn khôi phục epoch tốt nhất."""
    model = Sequential([Dense(1, 1, weight_initializer=ZerosInitializer())])
    recorder = _RecordingWeightCallback()
    early_stop = EarlyStopping(patience=5, restore_best_weights=True)

    trainer = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(lr=0.125, momentum=0.0),
        callbacks=[recorder, early_stop],
    )

    train_loader = [
        (
            np.array([[1.0]], dtype=np.float32),
            np.array([[2.0]], dtype=np.float32),
        )
    ]
    val_loader = [
        (
            np.array([[1.0]], dtype=np.float32),
            np.array([[1.0]], dtype=np.float32),
        )
    ]

    history = trainer.fit(train_loader, epochs=3, val_loader=val_loader)

    assert len(history) == 3
    assert trainer.stop_requested is False
    assert early_stop.best_epoch == 1
    assert recorder.val_losses[-1] > recorder.val_losses[0]

    best_snapshot = recorder.snapshots[0]
    current_state = model.state_dict()
    for key, expected_arr in best_snapshot.items():
        np.testing.assert_allclose(
            current_state[key], expected_arr, rtol=1e-6, atol=1e-6
        )


def test_early_stopping_min_delta_and_without_restore() -> None:
    """Kiểm chứng ngưỡng min_delta và tùy chọn restore_best_weights=False."""
    model = Dense(1, 1, weight_initializer=ZerosInitializer())
    early_stop = EarlyStopping(patience=2, min_delta=0.1, restore_best_weights=False)
    trainer = Trainer(
        model=model, loss_fn=MSELoss(), optimizer=SGD(lr=0.1, momentum=0.0)
    )
    trainer.add_callback(early_stop)

    early_stop.on_train_begin()
    model.weights.data = np.array([[1.0]], dtype=np.float32)
    early_stop.on_epoch_end(1, {"val_loss": 1.0})
    assert early_stop.best == pytest.approx(1.0)
    assert early_stop.wait == 0

    # Giảm 0.05 < min_delta (0.1) nên không được tính là cải thiện
    model.weights.data = np.array([[2.0]], dtype=np.float32)
    early_stop.on_epoch_end(2, {"val_loss": 0.95})
    assert early_stop.wait == 1
    assert trainer.stop_requested is False

    model.weights.data = np.array([[3.0]], dtype=np.float32)
    early_stop.on_epoch_end(3, {"val_loss": 0.92})
    assert early_stop.wait == 2
    assert trainer.stop_requested is True

    early_stop.on_train_end()
    # restore_best_weights=False nên trọng số giữ nguyên giá trị epoch 3
    np.testing.assert_allclose(model.weights.data, np.array([[3.0]], dtype=np.float32))


@pytest.mark.parametrize("bad_patience", [0, -1, True, np.bool_(True), 1.5, "3"])
def test_early_stopping_invalid_patience_raises_error(bad_patience: Any) -> None:
    """Patience không phải số nguyên dương đều ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        EarlyStopping(patience=bad_patience)


@pytest.mark.parametrize(
    "bad_min_delta", [-0.01, True, np.bool_(False), float("nan"), float("inf"), "0"]
)
def test_early_stopping_invalid_min_delta_raises_error(bad_min_delta: Any) -> None:
    """min_delta âm, boolean hoặc không hữu hạn đều ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        EarlyStopping(min_delta=bad_min_delta)


def test_early_stopping_invalid_runtime_state_and_logs() -> None:
    """Kiểm tra lỗi khi thiếu monitor, giá trị sai hoặc chưa gắn Trainer."""
    with pytest.raises(InvalidConfigError):
        EarlyStopping(monitor="   ")
    with pytest.raises(InvalidConfigError):
        EarlyStopping(restore_best_weights="yes")  # type: ignore[arg-type]

    es = EarlyStopping(patience=2)
    with pytest.raises(StateError):
        es.on_epoch_end(1, {"val_loss": 0.5})

    trainer = Trainer(
        model=Dense(1, 1),
        loss_fn=MSELoss(),
        optimizer=SGD(lr=0.1, momentum=0.0),
        callbacks=[es],
    )
    assert es.trainer is trainer

    with pytest.raises(InvalidConfigError):
        es.on_epoch_end(1, {"train_loss": 0.5})
    with pytest.raises(InvalidConfigError):
        es.on_epoch_end(1, {"val_loss": float("nan")})
    with pytest.raises(InvalidConfigError):
        es.on_epoch_end(1, {"val_loss": True})


def test_checkpoint_callback_save_best_only_and_every_epoch(tmp_path: Path) -> None:
    """Kiểm chứng CheckpointCallback với save_best_only và NpzModelRepository."""
    spy_repo = _SpyRepository()
    model = Sequential(
        [
            Dense(2, 3, weight_initializer=ZerosInitializer()),
            ReLU(),
            Dense(3, 1, weight_initializer=ZerosInitializer()),
        ]
    )
    trainer = Trainer(
        model=model, loss_fn=MSELoss(), optimizer=SGD(lr=0.1, momentum=0.0)
    )

    cb_best = CheckpointCallback(
        repository=spy_repo,
        save_path="checkpoints/best_model",
        monitor="val_loss",
        save_best_only=True,
    )
    trainer.add_callback(cb_best)
    cb_best.on_train_begin()

    cb_best.on_epoch_end(1, {"val_loss": 0.8})
    cb_best.on_epoch_end(2, {"val_loss": 0.9})  # Tệ hơn -> không lưu
    cb_best.on_epoch_end(3, {"val_loss": 0.5})  # Tốt hơn -> lưu
    assert len(spy_repo.saved_snapshots) == 2
    assert cb_best.best == pytest.approx(0.5)

    # Tích hợp thật với NpzModelRepository và save_best_only=False
    real_repo = NpzModelRepository(base_path=tmp_path)
    cb_all = CheckpointCallback(
        repository=real_repo,
        save_path="mnist_ckpt",
        save_best_only=False,
    )
    trainer2 = Trainer(
        model=model,
        loss_fn=MSELoss(),
        optimizer=SGD(lr=0.05, momentum=0.0),
        callbacks=[cb_all],
    )
    batches = [
        (
            np.array([[1.0, 2.0]], dtype=np.float32),
            np.array([[0.5]], dtype=np.float32),
        )
    ]
    trainer2.fit(batches, epochs=2)

    loaded = real_repo.load("mnist_ckpt")
    x = Tensor(np.array([[1.0, 2.0]], dtype=np.float32))
    model.eval()
    loaded.eval()
    np.testing.assert_allclose(loaded.forward(x).data, model.forward(x).data)


def test_checkpoint_callback_validation_errors() -> None:
    """Tham số không hợp lệ hoặc gọi trước khi gắn Trainer đều ném lỗi rõ ràng."""
    with pytest.raises(InvalidConfigError):
        CheckpointCallback(repository="not_repo", save_path="ckpt")  # type: ignore[arg-type]

    spy_repo = _SpyRepository()
    with pytest.raises(InvalidConfigError):
        CheckpointCallback(repository=spy_repo, save_path="   ")
    with pytest.raises(InvalidConfigError):
        CheckpointCallback(repository=spy_repo, save_path="ckpt", monitor="")
    with pytest.raises(InvalidConfigError):
        CheckpointCallback(
            repository=spy_repo,
            save_path="ckpt",
            save_best_only="yes",  # type: ignore[arg-type]
        )

    cb = CheckpointCallback(repository=spy_repo, save_path="ckpt")
    with pytest.raises(StateError):
        cb.on_epoch_end(1, {"val_loss": 0.5})
