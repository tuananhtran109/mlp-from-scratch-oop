"""Bộ điều khiển EvaluateController điều phối ca sử dụng UC6 (đánh giá tập test)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from digitapp.controllers._common import (
    resolve_idx_paths,
    resolve_loss,
    resolve_repo_target,
    validate_positive_int,
)
from digitapp.data.dataloader import DataLoader
from digitapp.data.dataset import MnistDataset
from digitapp.exceptions import AppError
from digitapp.metrics import ConfusionMatrix
from nnlib.exceptions import (
    InvalidConfigError,
    ModelFileError,
    ShapeMismatchError,
    StateError,
)
from nnlib.io import NpzModelRepository
from nnlib.models import IModelRepository
from nnlib.tensor import Tensor

logger = logging.getLogger(__name__)


class EvaluateController:
    """Điều phối UC6 nạp mô hình đã lưu và đánh giá trên tập dữ liệu kiểm thử.

    Thuộc tính:
        _repository (IModelRepository): Kho lưu trữ dùng để nạp mô hình cần đánh giá.
    """

    def __init__(self, repository: IModelRepository | None = None) -> None:
        """Khởi tạo EvaluateController với repository tùy chọn."""
        if repository is not None and not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                "repository phải thực thi IModelRepository, "
                f"nhận được {repository!r}."
            )
        self._repository: IModelRepository = (
            repository if repository is not None else NpzModelRepository()
        )

    @property
    def repository(self) -> IModelRepository:
        """Trả về repository đang được sử dụng để nạp mô hình."""
        return self._repository

    def evaluate(
        self,
        model_path: str | Path,
        data_dir: str | Path = "data/raw",
        *,
        batch_size: int = 128,
        loss_name: str = "cross_entropy",
        images_path: str | Path | None = None,
        labels_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """UC6: Đánh giá mô hình đã lưu và trả về loss, accuracy, ma trận nhầm lẫn."""
        try:
            validated_bs = validate_positive_int(batch_size, "batch_size")
            target_path = resolve_repo_target(self._repository, model_path)
            loss_fn = resolve_loss(loss_name)
            img_p, lbl_p = resolve_idx_paths(
                data_dir,
                split="test",
                images_path=images_path,
                labels_path=labels_path,
            )

            model = self._repository.load(target_path)
            test_ds = MnistDataset.from_idx(img_p, lbl_p)
            if len(test_ds) == 0:
                raise InvalidConfigError("Tập dữ liệu đánh giá không có mẫu nào.")

            test_loader = DataLoader(
                test_ds,
                batch_size=validated_bs,
                shuffle=False,
                one_hot=True,
            )

            model.eval()
            total_loss = 0.0
            total_samples = 0
            confusion_matrix: ConfusionMatrix | None = None

            for x_batch, y_batch in test_loader:
                y_pred = model.forward(Tensor(x_batch))
                batch_loss = float(loss_fn.forward(y_pred, Tensor(y_batch)))

                n_batch = x_batch.shape[0]
                total_loss += batch_loss * n_batch
                total_samples += n_batch

                if confusion_matrix is None:
                    num_classes = y_pred.shape[1] if y_pred.ndim == 2 else 10
                    confusion_matrix = ConfusionMatrix(num_classes=num_classes)
                confusion_matrix.update(y_batch, y_pred.data)

            assert confusion_matrix is not None
            avg_loss = total_loss / total_samples
            acc = confusion_matrix.accuracy()
            table = confusion_matrix.format_table()
        except (
            InvalidConfigError,
            ShapeMismatchError,
            StateError,
            ModelFileError,
            AppError,
        ) as exc:
            logger.error("UC6 evaluate thất bại: %s", exc)
            raise

        logger.info(
            "UC6 evaluate hoàn tất trên %d mẫu: loss=%.4f, accuracy=%.4f.",
            total_samples,
            avg_loss,
            acc,
        )
        return {
            "model_path": target_path,
            "loss": avg_loss,
            "accuracy": acc,
            "confusion_matrix": confusion_matrix,
            "table": table,
            "num_samples": total_samples,
        }
