"""Kiểm thử tích hợp I1: huấn luyện 2 epoch trên mnist_tiny với toàn bộ chuỗi A + B."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from digitapp.common.paths import resource_path
from digitapp.controllers import ModelController
from digitapp.data.dataloader import DataLoader
from digitapp.data.dataset import MnistDataset
from digitapp.metrics import ConfusionMatrix, accuracy
from nnlib.io import NpzModelRepository
from nnlib.losses import CrossEntropyLoss
from nnlib.optim.adam import Adam
from nnlib.tensor import Tensor
from nnlib.training import LoggingCallback, Trainer


def test_i1_two_epochs_on_mnist_tiny_exceeds_70_percent(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """I1: Sequential + CrossEntropyLoss + Adam + Trainer 2 epoch đạt > 70%."""
    tiny_path = resource_path("tests/fixtures/mnist_tiny.npz")
    assert tiny_path.is_file(), "Thiếu fixture tests/fixtures/mnist_tiny.npz."

    with np.load(tiny_path, allow_pickle=False) as data:
        dataset = MnistDataset(data["images"], data["labels"])

    assert len(dataset) == 200
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True, seed=42)
    eval_loader = DataLoader(dataset, batch_size=50, shuffle=False)

    controller = ModelController(repository=NpzModelRepository(tmp_path))
    model = controller.build_model(
        [
            {
                "type": "dense",
                "in_features": 784,
                "out_features": 128,
                "init": "he",
                "seed": 42,
            },
            {"type": "relu"},
            {"type": "dropout", "rate": 0.2, "seed": 43},
            {
                "type": "dense",
                "in_features": 128,
                "out_features": 64,
                "init": "he",
                "seed": 44,
            },
            {"type": "relu"},
            {
                "type": "dense",
                "in_features": 64,
                "out_features": 10,
                "init": "xavier",
                "seed": 45,
            },
            {"type": "softmax"},
        ],
        name="mnist_tiny_i1",
    )

    train_logger = logging.getLogger("tests.integration.i1")
    trainer = Trainer(
        model=model,
        loss_fn=CrossEntropyLoss(),
        optimizer=Adam(lr=3e-3),
        callbacks=[LoggingCallback(logger=train_logger, level=logging.INFO)],
    )

    with caplog.at_level(logging.INFO, logger=train_logger.name):
        history = trainer.fit(train_loader, epochs=2, val_loader=eval_loader)

    assert len(history) == 2
    val_losses = history.get_metric("val_loss")
    assert val_losses[-1] < val_losses[0]

    eval_metrics = trainer.evaluate(eval_loader)
    assert eval_metrics["accuracy"] > 0.70

    # Đối chiếu độ chính xác giữa Trainer, ModelController.forward và digitapp.metrics
    probs = controller.forward(model, Tensor(dataset.images)).data
    cm = ConfusionMatrix.from_predictions(dataset.labels, probs, num_classes=10)
    assert cm.accuracy() == pytest.approx(eval_metrics["accuracy"])
    assert accuracy(dataset.labels, probs) == pytest.approx(eval_metrics["accuracy"])

    # Lưu và nạp lại qua ModelController cho dự đoán giống hệt
    controller.save_model(model, "i1_model")
    reloaded = controller.load_model("i1_model")
    assert np.array_equal(
        controller.forward(reloaded, dataset.images).data,
        probs,
    )
    assert len(caplog.records) == 4  # on_train_begin + 2 on_epoch_end + on_train_end
