"""Script thử nghiệm huấn luyện nhanh trên tập con 10.000 ảnh MNIST (mốc M2)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Đảm bảo import được src/ và tests/ khi chạy trực tiếp từ thư mục gốc dự án
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from digitapp.common.paths import resource_path  # noqa: E402
from digitapp.data.dataloader import DataLoader  # noqa: E402
from digitapp.data.dataset import MnistDataset  # noqa: E402
from digitapp.metrics import ConfusionMatrix, accuracy  # noqa: E402
from nnlib.exceptions import InvalidConfigError  # noqa: E402
from nnlib.initializers import HeInitializer, XavierInitializer  # noqa: E402
from nnlib.layers.activations import ReLU, Softmax  # noqa: E402
from nnlib.layers.base import Layer  # noqa: E402
from nnlib.layers.dense import Dense  # noqa: E402
from nnlib.layers.dropout import Dropout  # noqa: E402
from nnlib.optim.adam import Adam  # noqa: E402
from nnlib.optim.sgd import SGD  # noqa: E402
from nnlib.tensor import Tensor  # noqa: E402
from nnlib.training import LoggingCallback, Trainer, TrainingHistory  # noqa: E402


def _resolve_model(seed: int) -> Layer:
    """Dựng MLP 784 -> 128 -> 64 -> 10 bằng Sequential thật hoặc FakeSequential."""
    layers: list[Layer] = [
        Dense(784, 128, weight_initializer=HeInitializer(seed=seed)),
        ReLU(),
        Dropout(rate=0.2, seed=seed + 1),
        Dense(128, 64, weight_initializer=HeInitializer(seed=seed + 2)),
        ReLU(),
        Dense(64, 10, weight_initializer=XavierInitializer(seed=seed + 3)),
        Softmax(),
    ]
    try:
        from nnlib.layers import Sequential  # type: ignore[attr-defined]

        return Sequential(layers)
    except ImportError:
        from tests.fakes.fake_sequential import FakeSequential

        return FakeSequential(layers)


def _resolve_cross_entropy_loss() -> Any:
    """Dùng CrossEntropyLoss thật của Người A nếu có, ngược lại dùng Fake."""
    try:
        from nnlib.losses import CrossEntropyLoss  # type: ignore[attr-defined]

        return CrossEntropyLoss()
    except ImportError:
        from tests.fakes.fake_loss import FakeCrossEntropyLoss

        return FakeCrossEntropyLoss()


def _find_idx_pair(raw_dir: Path) -> tuple[Path, Path]:
    """Tìm cặp tệp train MNIST (ưu tiên tệp .gz chuẩn, dự phòng tệp không nén)."""
    candidates = [
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
        ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
    ]
    for img_name, lbl_name in candidates:
        img_p = raw_dir / img_name
        lbl_p = raw_dir / lbl_name
        if img_p.is_file() and lbl_p.is_file():
            return img_p, lbl_p
    raise InvalidConfigError(
        f"Không tìm thấy dữ liệu train MNIST trong '{raw_dir}'. "
        "Hãy chạy 'python scripts/download_mnist.py' trước."
    )


def run_mnist_experiment(
    images_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    limit: int = 10000,
    epochs: int = 5,
    batch_size: int = 128,
    optimizer_name: str = "adam",
    lr: float = 1e-3,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[TrainingHistory, dict[str, float], ConfusionMatrix]:
    """Chạy huấn luyện và đánh giá trên tập con MNIST IDX, trả về history và metrics."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 2:
        raise InvalidConfigError(f"limit phải là số nguyên >= 2, nhận được: {limit!r}.")

    if images_path is not None and labels_path is not None:
        img_p = resource_path(images_path)
        lbl_p = resource_path(labels_path)
    else:
        raw_dir = resource_path("data/raw")
        img_p, lbl_p = _find_idx_pair(raw_dir)

    full_ds = MnistDataset.from_idx(img_p, lbl_p)
    n_take = min(limit, len(full_ds))
    subset_ds = MnistDataset(full_ds.images[:n_take], full_ds.labels[:n_take])
    train_ds, val_ds = subset_ds.split(val_ratio=val_ratio, seed=seed)

    effective_bs = min(batch_size, len(train_ds))
    train_loader = DataLoader(
        train_ds, batch_size=effective_bs, shuffle=True, seed=seed
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False
    )

    model = _resolve_model(seed=seed)
    loss_fn = _resolve_cross_entropy_loss()
    if optimizer_name == "adam":
        optimizer = Adam(lr=lr)
    elif optimizer_name == "sgd":
        optimizer = SGD(lr=lr, momentum=0.9)
    else:
        raise InvalidConfigError(
            f"optimizer_name chỉ hỗ trợ 'adam' hoặc 'sgd', nhận: {optimizer_name!r}."
        )

    logger = logging.getLogger("digitapp.mnist_subset")
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        callbacks=[LoggingCallback(logger=logger, level=logging.INFO)],
    )
    history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
    val_eval = trainer.evaluate(val_loader)

    model.eval()
    all_probs = model.forward(Tensor(val_ds.images)).data
    cm = ConfusionMatrix.from_predictions(val_ds.labels, all_probs, num_classes=10)
    val_eval["metrics_accuracy"] = accuracy(val_ds.labels, all_probs)
    return history, val_eval, cm


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh cho thử nghiệm nhanh 10.000 ảnh MNIST."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Huấn luyện thử nghiệm nhanh trên tập con MNIST."
    )
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    history, val_eval, cm = run_mnist_experiment(
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer_name=args.optimizer,
        lr=args.lr,
        seed=args.seed,
    )
    losses = history.get_metric("train_loss")
    print(
        f"\nKết quả val sau {len(history)} epoch: "
        f"train_loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
        f"val_loss={val_eval['loss']:.4f}, "
        f"val_acc={val_eval['accuracy']:.4f} "
        f"(metrics={val_eval['metrics_accuracy']:.4f})"
    )
    print("Ma trận nhầm lẫn trên tập val:")
    print(cm.format_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
