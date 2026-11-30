"""Kiểm thử tích hợp chuỗi huấn luyện trên fixture IDX mẫu (offline)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from digitapp.common.paths import resource_path
from digitapp.data.dataloader import DataLoader
from digitapp.data.dataset import MnistDataset
from digitapp.metrics import ConfusionMatrix, accuracy
from nnlib.initializers import HeInitializer, XavierInitializer
from nnlib.layers.activations import ReLU, Softmax
from nnlib.layers.dense import Dense
from nnlib.layers.dropout import Dropout
from nnlib.optim.adam import Adam
from nnlib.tensor import Tensor
from nnlib.training import LoggingCallback, Trainer
from tests.fakes.fake_loss import FakeCrossEntropyLoss
from tests.fakes.fake_sequential import FakeSequential


def _build_loss_fn():
    """Dùng CrossEntropyLoss thật của A nếu đã merge, ngược lại dùng Fake."""
    try:
        from nnlib.losses import CrossEntropyLoss  # type: ignore[import-not-found]

        return CrossEntropyLoss()
    except ImportError:
        return FakeCrossEntropyLoss()


def test_trainer_mnist_fixture_pipeline_decreases_loss_and_matches_metrics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Chứng minh chuỗi DataLoader -> Trainer -> Layer -> Adam -> Metrics chạy khớp."""
    img_path = resource_path("tests/fixtures/idx_sample/t10k-images-idx3-ubyte")
    lbl_path = resource_path("tests/fixtures/idx_sample/t10k-labels-idx1-ubyte")
    dataset = MnistDataset.from_idx(img_path, lbl_path)

    train_loader = DataLoader(dataset, batch_size=5, shuffle=True, seed=42)
    eval_loader = DataLoader(dataset, batch_size=5, shuffle=False)

    model = FakeSequential(
        [
            Dense(784, 32, weight_initializer=HeInitializer(seed=10)),
            ReLU(),
            Dropout(rate=0.1, seed=11),
            Dense(32, 10, weight_initializer=XavierInitializer(seed=12)),
            Softmax(),
        ]
    )

    logger = logging.getLogger("tests.integration.mnist_smoke")
    trainer = Trainer(
        model=model,
        loss_fn=_build_loss_fn(),
        optimizer=Adam(lr=0.01),
        callbacks=[LoggingCallback(logger=logger, level=logging.INFO)],
    )

    with caplog.at_level(logging.INFO, logger=logger.name):
        history = trainer.fit(train_loader, epochs=12, val_loader=eval_loader)

    train_losses = history.get_metric("train_loss")
    assert len(train_losses) == 12
    assert train_losses[-1] < train_losses[0] * 0.5

    eval_metrics = trainer.evaluate(eval_loader)
    assert eval_metrics["accuracy"] > 0.5  # Vượt xa mức ngẫu nhiên 0.1

    # Đối chiếu độ chính xác giữa Trainer.evaluate và digitapp.metrics
    model.eval()
    probs = model.forward(Tensor(dataset.images)).data
    cm = ConfusionMatrix.from_predictions(dataset.labels, probs, num_classes=10)
    assert cm.total == len(dataset)
    assert cm.accuracy() == pytest.approx(eval_metrics["accuracy"])
    assert accuracy(dataset.labels, probs) == pytest.approx(eval_metrics["accuracy"])
    assert np.sum(cm.matrix) == len(dataset)
    assert len(caplog.records) == 14  # 1 begin + 12 epoch + 1 end
