"""Chạy bộ thực nghiệm siêu tham số E1–E5 trên MNIST và xuất báo cáo JSON/Markdown."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Cho phép chạy trực tiếp `python scripts/run_experiments.py` không cần PYTHONPATH
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from digitapp.data.dataloader import DataLoader  # noqa: E402
from digitapp.data.dataset import MnistDataset  # noqa: E402
from digitapp.metrics import ConfusionMatrix, accuracy  # noqa: E402
from nnlib.io import NpzModelRepository  # noqa: E402
from nnlib.layers import Sequential  # noqa: E402
from nnlib.losses import CrossEntropyLoss  # noqa: E402
from nnlib.models import ModelBuilder  # noqa: E402
from nnlib.optim.adam import Adam  # noqa: E402
from nnlib.optim.base import IOptimizer  # noqa: E402
from nnlib.optim.sgd import SGD  # noqa: E402
from nnlib.tensor import Tensor  # noqa: E402
from nnlib.training import Trainer  # noqa: E402


@dataclass(frozen=True)
class ExperimentSpec:
    """Mô tả cấu hình cho một lần chạy thực nghiệm."""

    experiment_id: str
    label: str
    hidden_dims: tuple[int, ...]
    dropout_rate: float
    optimizer_name: str
    lr: float
    momentum: float = 0.0
    epochs: int = 15
    batch_size: int = 128
    seed: int = 42


@dataclass
class ExperimentResult:
    """Kết quả đầy đủ của một lần chạy thực nghiệm."""

    experiment_id: str
    label: str
    config: dict[str, Any]
    train_loss: list[float]
    train_acc: list[float]
    val_loss: list[float]
    val_acc: list[float]
    epoch_elapsed_s: list[float]
    test_loss: float
    test_acc: float
    avg_epoch_s: float
    total_s: float
    epoch_to_95_val: int | None
    final_train_val_gap: float
    top_confusions: list[dict[str, int]]


def _resolve_mnist_paths(raw_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Tìm 4 tệp train/test MNIST IDX (.gz hoặc không nén) trong raw_dir."""
    train_candidates = (
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
        ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
    )
    test_candidates = (
        ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
        ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
    )

    def _find(pairs: tuple[tuple[str, str], ...]) -> tuple[Path, Path]:
        for img_name, lbl_name in pairs:
            img_p = raw_dir / img_name
            lbl_p = raw_dir / lbl_name
            if img_p.is_file() and lbl_p.is_file():
                return img_p, lbl_p
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu MNIST IDX trong '{raw_dir}'. "
            "Hãy chạy `python scripts/download_mnist.py` trước."
        )

    tr_img, tr_lbl = _find(train_candidates)
    te_img, te_lbl = _find(test_candidates)
    return tr_img, tr_lbl, te_img, te_lbl


def load_mnist_splits(
    raw_dir: Path,
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
    limit: int | None = None,
) -> tuple[MnistDataset, MnistDataset, MnistDataset]:
    """Nạp dữ liệu MNIST và tách tập train/val với seed cố định."""
    tr_img, tr_lbl, te_img, te_lbl = _resolve_mnist_paths(raw_dir)
    full_train = MnistDataset.from_idx(tr_img, tr_lbl)
    full_test = MnistDataset.from_idx(te_img, te_lbl)

    if limit is not None:
        if isinstance(limit, bool) or limit < 10:
            raise ValueError(f"limit phải >= 10 hoặc None, nhận được {limit!r}.")
        full_train = MnistDataset(full_train.images[:limit], full_train.labels[:limit])
        test_limit = max(2, min(limit, len(full_test)))
        full_test = MnistDataset(
            full_test.images[:test_limit], full_test.labels[:test_limit]
        )

    train_ds, val_ds = full_train.split(val_ratio=val_ratio, seed=seed)
    return train_ds, val_ds, full_test


def build_mlp_from_spec(spec: ExperimentSpec) -> Sequential:
    """Dựng mô hình MLP qua ModelBuilder với seed nhất quán cho mỗi lớp."""
    layer_configs: list[dict[str, Any]] = []
    in_dim = 784
    seed_cursor = spec.seed

    for hidden_dim in spec.hidden_dims:
        layer_configs.append(
            {
                "type": "dense",
                "in_features": in_dim,
                "out_features": hidden_dim,
                "init": "he",
                "seed": seed_cursor,
            }
        )
        seed_cursor += 1
        layer_configs.append({"type": "relu"})
        if spec.dropout_rate > 0.0:
            layer_configs.append(
                {
                    "type": "dropout",
                    "rate": spec.dropout_rate,
                    "seed": seed_cursor,
                }
            )
            seed_cursor += 1
        in_dim = hidden_dim

    layer_configs.append(
        {
            "type": "dense",
            "in_features": in_dim,
            "out_features": 10,
            "init": "xavier",
            "seed": seed_cursor,
        }
    )
    layer_configs.append({"type": "softmax"})
    return ModelBuilder.from_config(layer_configs, name=spec.experiment_id)


def _build_optimizer(spec: ExperimentSpec) -> IOptimizer:
    """Khởi tạo thuật toán tối ưu theo ExperimentSpec."""
    name = spec.optimizer_name.strip().lower()
    if name == "adam":
        return Adam(lr=spec.lr)
    if name == "sgd":
        return SGD(lr=spec.lr, momentum=spec.momentum)
    raise ValueError(f"Optimizer không được hỗ trợ: {spec.optimizer_name!r}.")


def _top_confused_pairs(cm: ConfusionMatrix, top_k: int = 5) -> list[dict[str, int]]:
    """Trích top_k cặp chữ số hay nhầm lẫn nhất (true != pred)."""
    mat = cm.matrix
    np.fill_diagonal(mat, 0)
    pairs: list[tuple[int, int, int]] = []
    for true_cls in range(cm.num_classes):
        for pred_cls in range(cm.num_classes):
            count = int(mat[true_cls, pred_cls])
            if count > 0:
                pairs.append((count, true_cls, pred_cls))
    pairs.sort(reverse=True)
    return [{"true": t, "pred": p, "count": c} for c, t, p in pairs[:top_k]]


def run_single_experiment(
    spec: ExperimentSpec,
    train_ds: MnistDataset,
    val_ds: MnistDataset,
    test_ds: MnistDataset,
) -> tuple[ExperimentResult, Sequential]:
    """Chạy một lần thực nghiệm hoàn chỉnh và trả về (ExperimentResult, model)."""
    train_loader = DataLoader(
        train_ds,
        batch_size=min(spec.batch_size, len(train_ds)),
        shuffle=True,
        seed=spec.seed,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(spec.batch_size, len(val_ds)), shuffle=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=min(spec.batch_size, len(test_ds)), shuffle=False
    )

    model = build_mlp_from_spec(spec)
    optimizer = _build_optimizer(spec)
    trainer = Trainer(model=model, loss_fn=CrossEntropyLoss(), optimizer=optimizer)

    start_time = time.perf_counter()
    history = trainer.fit(train_loader, epochs=spec.epochs, val_loader=val_loader)
    total_s = time.perf_counter() - start_time

    test_metrics = trainer.evaluate(test_loader)
    model.eval()
    test_probs = model.forward(Tensor(test_ds.images)).data
    test_acc = accuracy(test_ds.labels, test_probs)
    cm = ConfusionMatrix.from_predictions(test_ds.labels, test_probs, num_classes=10)

    train_loss = history.get_metric("train_loss")
    train_acc = history.get_metric("train_acc")
    val_loss = history.get_metric("val_loss")
    val_acc = history.get_metric("val_acc")
    elapsed_s = history.get_metric("elapsed_s")

    epoch_to_95 = next(
        (idx + 1 for idx, acc in enumerate(val_acc) if acc >= 0.95),
        None,
    )

    result = ExperimentResult(
        experiment_id=spec.experiment_id,
        label=spec.label,
        config={
            "hidden_dims": list(spec.hidden_dims),
            "dropout_rate": spec.dropout_rate,
            "optimizer": spec.optimizer_name,
            "lr": spec.lr,
            "momentum": spec.momentum,
            "epochs": spec.epochs,
            "batch_size": spec.batch_size,
            "seed": spec.seed,
        },
        train_loss=train_loss,
        train_acc=train_acc,
        val_loss=val_loss,
        val_acc=val_acc,
        epoch_elapsed_s=elapsed_s,
        test_loss=float(test_metrics["loss"]),
        test_acc=float(test_acc),
        avg_epoch_s=float(sum(elapsed_s) / len(elapsed_s)),
        total_s=float(total_s),
        epoch_to_95_val=epoch_to_95,
        final_train_val_gap=float(train_acc[-1] - val_acc[-1]),
        top_confusions=_top_confused_pairs(cm, top_k=5),
    )
    return result, model


def build_default_specs(
    *,
    epochs: int = 15,
    batch_size: int = 128,
    seed: int = 42,
    selected: set[str] | None = None,
) -> list[ExperimentSpec]:
    """Tạo danh sách cấu hình thực nghiệm E1–E5 theo kế hoạch mục 9."""
    all_specs = [
        # E1: Baseline 784-128-64-10, Adam
        ExperimentSpec(
            experiment_id="E1",
            label="Baseline 784-128-64-10 (Adam lr=1e-3, Dropout=0.2)",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        # E2: SGD vs SGD + momentum vs Adam
        ExperimentSpec(
            experiment_id="E2",
            label="SGD (lr=0.1, momentum=0.0)",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="sgd",
            lr=0.1,
            momentum=0.0,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E2",
            label="SGD + momentum (lr=0.1, momentum=0.9)",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="sgd",
            lr=0.1,
            momentum=0.9,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E2",
            label="Adam (lr=1e-3)",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        # E3: Dropout 0 / 0.2 / 0.5
        ExperimentSpec(
            experiment_id="E3",
            label="Dropout = 0.0",
            hidden_dims=(128, 64),
            dropout_rate=0.0,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E3",
            label="Dropout = 0.2",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E3",
            label="Dropout = 0.5",
            hidden_dims=(128, 64),
            dropout_rate=0.5,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        # E4: Một hidden (128) vs hai hidden (128, 64)
        ExperimentSpec(
            experiment_id="E4",
            label="1 hidden (784-128-10)",
            hidden_dims=(128,),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E4",
            label="2 hidden (784-128-64-10)",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        # E5: Learning rate 1e-2 / 1e-3 / 1e-4 (Adam)
        ExperimentSpec(
            experiment_id="E5",
            label="Adam lr = 1e-2",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-2,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E5",
            label="Adam lr = 1e-3",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-3,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
        ExperimentSpec(
            experiment_id="E5",
            label="Adam lr = 1e-4",
            hidden_dims=(128, 64),
            dropout_rate=0.2,
            optimizer_name="adam",
            lr=1e-4,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        ),
    ]
    if not selected:
        return all_specs
    normalized = {item.strip().upper() for item in selected}
    return [spec for spec in all_specs if spec.experiment_id in normalized]


def run_experiments(
    specs: list[ExperimentSpec],
    train_ds: MnistDataset,
    val_ds: MnistDataset,
    test_ds: MnistDataset,
    *,
    save_baseline_to: Path | None = None,
) -> list[ExperimentResult]:
    """Thực thi danh sách ExperimentSpec (tái sử dụng kết quả cấu hình trùng)."""
    cache: dict[tuple[Any, ...], tuple[ExperimentResult, Sequential]] = {}
    results: list[ExperimentResult] = []
    baseline_saved = False

    for spec in specs:
        cache_key = (
            spec.hidden_dims,
            spec.dropout_rate,
            spec.optimizer_name,
            spec.lr,
            spec.momentum,
            spec.epochs,
            spec.batch_size,
            spec.seed,
        )
        if cache_key in cache:
            base_res, model = cache[cache_key]
            cloned = ExperimentResult(
                experiment_id=spec.experiment_id,
                label=spec.label,
                config=dict(base_res.config),
                train_loss=list(base_res.train_loss),
                train_acc=list(base_res.train_acc),
                val_loss=list(base_res.val_loss),
                val_acc=list(base_res.val_acc),
                epoch_elapsed_s=list(base_res.epoch_elapsed_s),
                test_loss=base_res.test_loss,
                test_acc=base_res.test_acc,
                avg_epoch_s=base_res.avg_epoch_s,
                total_s=base_res.total_s,
                epoch_to_95_val=base_res.epoch_to_95_val,
                final_train_val_gap=base_res.final_train_val_gap,
                top_confusions=list(base_res.top_confusions),
            )
            results.append(cloned)
        else:
            res, model = run_single_experiment(spec, train_ds, val_ds, test_ds)
            cache[cache_key] = (res, model)
            results.append(res)

        if (
            save_baseline_to is not None
            and not baseline_saved
            and spec.experiment_id == "E1"
        ):
            model.eval()
            NpzModelRepository().save(model, save_baseline_to)
            baseline_saved = True

        print(
            f"[{spec.experiment_id}] {spec.label}: "
            f"val_acc={results[-1].val_acc[-1]:.4f}, "
            f"test_acc={results[-1].test_acc:.4f}, "
            f"avg_epoch={results[-1].avg_epoch_s:.2f}s"
        )

    return results


def render_markdown_summary(results: list[ExperimentResult]) -> str:
    """Tạo bảng tổng hợp Markdown phục vụ đưa trực tiếp vào báo cáo chương 5."""
    lines = [
        "# Kết quả thực nghiệm siêu tham số MNIST (E1–E5)",
        "",
        "| Nhóm | Cấu hình | Train loss cuối | Val loss cuối | Train acc cuối | "
        "Val acc cuối | Test acc | Gap (Train-Val) | Epoch >= 95% val | TB/epoch (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in results:
        ep95 = str(res.epoch_to_95_val) if res.epoch_to_95_val is not None else "—"
        lines.append(
            f"| {res.experiment_id} | {res.label} | {res.train_loss[-1]:.4f} | "
            f"{res.val_loss[-1]:.4f} | {res.train_acc[-1] * 100:.2f}% | "
            f"{res.val_acc[-1] * 100:.2f}% | {res.test_acc * 100:.2f}% | "
            f"{res.final_train_val_gap * 100:+.2f}% | {ep95} | "
            f"{res.avg_epoch_s:.2f} |"
        )

    e1 = next((r for r in results if r.experiment_id == "E1"), None)
    if e1 is not None:
        lines.extend(
            [
                "",
                "## Chi tiết theo epoch cho E1 (Baseline)",
                "",
                "| Epoch | Train loss | Train acc | Val loss | Val acc | "
                "Thời gian (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for idx in range(len(e1.train_loss)):
            lines.append(
                f"| {idx + 1} | {e1.train_loss[idx]:.4f} | "
                f"{e1.train_acc[idx] * 100:.2f}% | {e1.val_loss[idx]:.4f} | "
                f"{e1.val_acc[idx] * 100:.2f}% | {e1.epoch_elapsed_s[idx]:.2f} |"
            )

    return "\n".join(lines) + "\n"


def save_experiment_outputs(
    results: list[ExperimentResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Ghi kết quả JSON và báo cáo Markdown vào output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiments_results.json"
    md_path = output_dir / "experiments_summary.md"

    json_payload = [asdict(item) for item in results]
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_summary(results), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh chạy bộ thực nghiệm E1–E5."""
    parser = argparse.ArgumentParser(
        description="Chạy bộ thực nghiệm siêu tham số E1–E5 trên MNIST."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "docs" / "report",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Chọn các nhóm cần chạy (vd: e1 e2 e3 e4 e5).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--save-baseline",
        type=Path,
        default=None,
        help="Đường dẫn lưu mô hình baseline E1 qua NpzModelRepository (tùy chọn).",
    )
    args = parser.parse_args(argv)

    try:
        train_ds, val_ds, test_ds = load_mnist_splits(
            args.raw_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            limit=args.limit,
        )
        selected = set(args.experiments) if args.experiments else None
        specs = build_default_specs(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            selected=selected,
        )
        if not specs:
            raise ValueError("Không có thực nghiệm hợp lệ nào được chọn.")

        results = run_experiments(
            specs,
            train_ds,
            val_ds,
            test_ds,
            save_baseline_to=args.save_baseline,
        )
        json_path, md_path = save_experiment_outputs(results, args.output_dir)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[LỖI]: {exc}", file=sys.stderr)
        return 1

    print(f"Đã lưu kết quả JSON: {json_path}")
    print(f"Đã lưu bảng Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
