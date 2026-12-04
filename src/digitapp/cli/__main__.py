"""Giao diện dòng lệnh (CLI) cho huấn luyện, đánh giá và dự đoán chữ số."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from digitapp.controllers import EvaluateController, NNError, TrainController

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh với các lệnh train/evaluate/predict."""
    parser = argparse.ArgumentParser(
        prog="python -m digitapp.cli",
        description="Ứng dụng huấn luyện MLP từ đầu và nhận diện chữ số viết tay.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Lệnh train (UC5)
    train_parser = subparsers.add_parser(
        "train",
        help="Huấn luyện mô hình MLP từ cấu hình JSON và dữ liệu MNIST.",
    )
    train_parser.add_argument(
        "--config",
        default="config/config.json",
        help="Đường dẫn tới tệp cấu hình JSON (mặc định: config/config.json).",
    )
    train_parser.add_argument("--epochs", type=int, default=None, help="Số epoch.")
    train_parser.add_argument(
        "--batch-size", type=int, default=None, help="Kích thước mini-batch."
    )
    train_parser.add_argument(
        "--optimizer",
        dest="optimizer_name",
        default=None,
        help="Tên thuật toán tối ưu (vd: adam, sgd).",
    )
    train_parser.add_argument("--lr", type=float, default=None, help="Tốc độ học.")
    train_parser.add_argument(
        "--momentum", type=float, default=None, help="Hệ số momentum cho SGD."
    )
    train_parser.add_argument(
        "--loss", default=None, help="Tên hàm mất mát (cross_entropy hoặc mse)."
    )
    train_parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Số epoch chờ của EarlyStopping.",
    )
    train_parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Tắt EarlyStopping trong phiên huấn luyện.",
    )
    train_parser.add_argument(
        "--raw-dir", default=None, help="Thư mục chứa dữ liệu MNIST IDX."
    )
    train_parser.add_argument(
        "--model-path", default=None, help="Đường dẫn lưu mô hình (.json/.npz)."
    )
    train_parser.add_argument("--seed", type=int, default=None, help="Seed ngẫu nhiên.")
    train_parser.add_argument(
        "--log-file", default=None, help="Đường dẫn tệp ghi nhật ký logging."
    )

    # 2. Lệnh evaluate (UC6)
    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Đánh giá mô hình đã lưu trên tập kiểm thử MNIST.",
    )
    eval_parser.add_argument(
        "--config",
        default="config/config.json",
        help="Đường dẫn tệp cấu hình JSON (mặc định: config/config.json).",
    )
    eval_parser.add_argument(
        "--model-path", default=None, help="Đường dẫn mô hình cần đánh giá."
    )
    eval_parser.add_argument(
        "--data-dir", default=None, help="Thư mục chứa dữ liệu MNIST IDX test."
    )
    eval_parser.add_argument(
        "--batch-size", type=int, default=None, help="Kích thước lô đánh giá."
    )
    eval_parser.add_argument(
        "--loss", default=None, help="Hàm mất mát đánh giá (cross_entropy hoặc mse)."
    )
    eval_parser.add_argument(
        "--log-file", default=None, help="Đường dẫn tệp ghi nhật ký logging."
    )

    # 3. Lệnh predict (UC8 - gắn RecognitionController ở bước tiếp theo)
    pred_parser = subparsers.add_parser(
        "predict",
        help="Nhận diện chữ số từ tệp ảnh (UC8).",
    )
    pred_parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Đường dẫn tới tệp ảnh chữ số viết tay.",
    )
    pred_parser.add_argument(
        "--image",
        dest="image_flag",
        default=None,
        help="Đường dẫn tới tệp ảnh chữ số (tùy chọn thay cho tham số vị trí).",
    )
    pred_parser.add_argument(
        "--config",
        default="config/config.json",
        help="Đường dẫn tệp cấu hình JSON (mặc định: config/config.json).",
    )
    pred_parser.add_argument(
        "--model-path", default=None, help="Đường dẫn mô hình đã huấn luyện."
    )
    pred_parser.add_argument(
        "--log-file", default=None, help="Đường dẫn tệp ghi nhật ký logging."
    )

    return parser


@contextmanager
def _managed_logging(log_file: str | None) -> Iterator[None]:
    """Cấu hình logging cho CLI và đóng FileHandler an toàn khi kết thúc."""
    root_logger = logging.getLogger()
    added_handlers: list[logging.Handler] = []
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)
        root_logger.setLevel(logging.INFO)
        added_handlers.append(stream_handler)

    if log_file is not None and str(log_file).strip():
        target = Path(str(log_file).strip())
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        added_handlers.append(file_handler)

    try:
        yield
    finally:
        for handler in added_handlers:
            root_logger.removeHandler(handler)
            handler.close()


def _collect_train_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Trích xuất các cờ ghi đè cấu hình huấn luyện từ tham số dòng lệnh."""
    overrides: dict[str, Any] = {}
    optional_fields = (
        "epochs",
        "batch_size",
        "optimizer_name",
        "lr",
        "momentum",
        "loss",
        "raw_dir",
        "model_path",
        "seed",
    )
    for field in optional_fields:
        val = getattr(args, field, None)
        if val is not None:
            overrides[field] = val

    if args.no_early_stopping:
        overrides["patience"] = None
    elif args.patience is not None:
        overrides["patience"] = args.patience
    return overrides


def _handle_train(args: argparse.Namespace) -> int:
    """Thực thi lệnh CLI train (UC5)."""
    overrides = _collect_train_overrides(args)
    controller = TrainController()
    result = controller.train(
        args.config,
        overrides=overrides if overrides else None,
    )
    metrics = result["final_metrics"]
    history = result["history"]
    print(
        f"Huấn luyện hoàn tất ({len(history)} epoch, "
        f"train={result['train_samples']}, val={result['val_samples']}):"
    )
    if metrics:
        print(
            f"  train_loss={metrics.get('train_loss', 0.0):.4f}, "
            f"train_acc={metrics.get('train_acc', 0.0) * 100:.2f}%, "
            f"val_loss={metrics.get('val_loss', 0.0):.4f}, "
            f"val_acc={metrics.get('val_acc', 0.0) * 100:.2f}%"
        )
    print(f"  Đã lưu mô hình tại: {result['model_path']}")
    return 0


def _handle_evaluate(args: argparse.Namespace) -> int:
    """Thực thi lệnh CLI evaluate (UC6)."""
    controller = EvaluateController()
    result = controller.evaluate(
        model_path=args.model_path,
        data_dir=args.data_dir,
        config=args.config,
        batch_size=args.batch_size,
        loss_name=args.loss,
    )
    print(
        f"Đánh giá hoàn tất trên {result['num_samples']} mẫu "
        f"(mô hình: {result['model_path']}):"
    )
    print(f"  loss={result['loss']:.4f}, accuracy={result['accuracy'] * 100:.2f}%")
    print("Ma trận nhầm lẫn:")
    print(result["table"])
    return 0


def _handle_predict(args: argparse.Namespace) -> int:
    """Khung lệnh CLI predict (UC8 sẽ được nối với RecognitionController)."""
    target_image = args.image_flag or args.image_path
    if not target_image:
        print("Lỗi: Vui lòng cung cấp đường dẫn ảnh cần nhận diện.", file=sys.stderr)
        return 1
    print(
        "Chức năng predict từ tệp ảnh (UC8) sẽ được nối khi hoàn thiện "
        "RecognitionController ở chặng tiếp theo.",
        file=sys.stderr,
    )
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào chính của CLI nhận diện chữ số, trả về mã thoát 0 hoặc != 0."""
    parser = build_parser()
    args = parser.parse_args(argv)

    with _managed_logging(getattr(args, "log_file", None)):
        try:
            if args.command == "train":
                return _handle_train(args)
            if args.command == "evaluate":
                return _handle_evaluate(args)
            if args.command == "predict":
                return _handle_predict(args)
        except (NNError, OSError) as exc:
            logger.error("Lệnh CLI '%s' thất bại: %s", args.command, exc)
            print(f"Lỗi: {exc}", file=sys.stderr)
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
