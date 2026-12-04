"""Bộ điều khiển TrainController điều phối ca sử dụng UC5 (huấn luyện mô hình)."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from digitapp.config.app_config import AppConfig
from digitapp.controllers._common import (
    resolve_idx_paths,
    resolve_loss,
    resolve_repo_target,
)
from digitapp.controllers.model_controller import ModelController
from digitapp.data.dataloader import DataLoader
from digitapp.data.dataset import MnistDataset
from digitapp.exceptions import AppError
from nnlib.exceptions import (
    InvalidConfigError,
    ModelFileError,
    ShapeMismatchError,
    StateError,
)
from nnlib.io import NpzModelRepository
from nnlib.models import IModelRepository
from nnlib.optim import OptimizerFactory
from nnlib.training import EarlyStopping, ICallback, LoggingCallback, Trainer

logger = logging.getLogger(__name__)

_SUPPORTED_OVERRIDE_KEYS = frozenset(
    {
        "raw_dir",
        "val_ratio",
        "seed",
        "epochs",
        "batch_size",
        "loss",
        "optimizer",
        "optimizer_name",
        "lr",
        "momentum",
        "beta1",
        "beta2",
        "eps",
        "patience",
        "min_delta",
        "model_path",
        "confidence_threshold",
    }
)


class TrainController:
    """Điều phối UC5 huấn luyện mô hình từ cấu hình, dữ liệu IDX và lưu kết quả.

    Thuộc tính:
        _repository (IModelRepository): Kho lưu trữ mô hình sau khi huấn luyện.
        _model_controller (ModelController): Bộ điều phối dựng và lưu mô hình.
    """

    def __init__(
        self,
        repository: IModelRepository | None = None,
        model_controller: ModelController | None = None,
    ) -> None:
        """Khởi tạo TrainController với repository và ModelController tùy chọn."""
        if repository is not None and not isinstance(repository, IModelRepository):
            raise InvalidConfigError(
                "repository phải thực thi IModelRepository, "
                f"nhận được {repository!r}."
            )
        if model_controller is not None and not isinstance(
            model_controller, ModelController
        ):
            raise InvalidConfigError(
                "model_controller phải là thực thể ModelController, "
                f"nhận được {model_controller!r}."
            )

        if repository is not None:
            resolved_repo = repository
        elif model_controller is not None:
            resolved_repo = model_controller.repository
        else:
            resolved_repo = NpzModelRepository()

        self._repository: IModelRepository = resolved_repo
        self._model_controller: ModelController = (
            model_controller
            if model_controller is not None
            else ModelController(repository=resolved_repo)
        )

    @property
    def repository(self) -> IModelRepository:
        """Trả về repository lưu trữ mô hình đang dùng."""
        return self._repository

    @property
    def model_controller(self) -> ModelController:
        """Trả về ModelController dùng để dựng và lưu mô hình."""
        return self._model_controller

    @staticmethod
    def _load_app_config(
        config: AppConfig | Mapping[str, Any] | str | Path | None,
    ) -> AppConfig:
        """Nạp và xác thực AppConfig từ đối tượng có sẵn, từ điển hoặc đường dẫn."""
        if config is None or isinstance(config, (str, Path)):
            app_cfg = AppConfig(config)
            app_cfg.load()
            return app_cfg
        if isinstance(config, AppConfig):
            _ = config.values
            return config
        if isinstance(config, Mapping):
            return AppConfig.from_dict(config)
        raise InvalidConfigError(
            "config phải là AppConfig, dict, đường dẫn hoặc None, "
            f"nhận được: {config!r}."
        )

    @staticmethod
    def _apply_overrides(
        base_values: Mapping[str, Any],
        overrides: Mapping[str, Any] | None,
    ) -> AppConfig:
        """Gộp tham số ghi đè từ CLI/tùy chọn vào cấu hình và kiểm tra tính hợp lệ."""
        if overrides is None:
            return AppConfig.from_dict(base_values)
        if not isinstance(overrides, Mapping):
            raise InvalidConfigError(
                f"overrides phải là ánh xạ (dict), nhận được: {overrides!r}."
            )

        unknown_keys = set(overrides.keys()) - _SUPPORTED_OVERRIDE_KEYS
        if unknown_keys:
            joined = ", ".join(sorted(unknown_keys))
            raise InvalidConfigError(f"Tham số ghi đè không hợp lệ: [{joined}].")

        merged = copy.deepcopy(dict(base_values))
        data_sec = merged["data"]
        train_sec = merged["training"]
        app_sec = merged["app"]

        for key in ("raw_dir", "val_ratio", "seed"):
            if key in overrides and overrides[key] is not None:
                data_sec[key] = overrides[key]

        for key in ("epochs", "batch_size", "loss"):
            if key in overrides and overrides[key] is not None:
                train_sec[key] = overrides[key]

        if "optimizer" in overrides and overrides["optimizer"] is not None:
            opt_override = overrides["optimizer"]
            if not isinstance(opt_override, Mapping):
                raise InvalidConfigError(
                    "Ghi đè 'optimizer' phải là một dictionary hợp lệ."
                )
            train_sec["optimizer"] = copy.deepcopy(dict(opt_override))
        else:
            opt_sec = train_sec["optimizer"]
            if (
                "optimizer_name" in overrides
                and overrides["optimizer_name"] is not None
            ):
                new_name = overrides["optimizer_name"]
                if (
                    str(new_name).strip().lower()
                    != str(opt_sec.get("name", "")).lower()
                ):
                    # Khi đổi sang optimizer khác tên cũ, giữ lr và bỏ tham số riêng cũ
                    opt_sec = {"name": new_name, "lr": opt_sec.get("lr")}
                    train_sec["optimizer"] = opt_sec
                else:
                    opt_sec["name"] = new_name
            for opt_key in ("lr", "momentum", "beta1", "beta2", "eps"):
                if opt_key in overrides and overrides[opt_key] is not None:
                    opt_sec[opt_key] = overrides[opt_key]

        if "patience" in overrides:
            patience_val = overrides["patience"]
            if patience_val is None:
                train_sec.pop("early_stopping", None)
            else:
                es_sec = train_sec.setdefault("early_stopping", {})
                if not isinstance(es_sec, dict):
                    es_sec = {}
                    train_sec["early_stopping"] = es_sec
                es_sec["patience"] = patience_val

        if "min_delta" in overrides and overrides["min_delta"] is not None:
            es_sec = train_sec.setdefault("early_stopping", {})
            if not isinstance(es_sec, dict):
                es_sec = {}
                train_sec["early_stopping"] = es_sec
            es_sec["min_delta"] = overrides["min_delta"]

        for key in ("model_path", "confidence_threshold"):
            if key in overrides and overrides[key] is not None:
                app_sec[key] = overrides[key]

        return AppConfig.from_dict(merged)

    def train(
        self,
        config: AppConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        extra_callbacks: Sequence[ICallback] | None = None,
        images_path: str | Path | None = None,
        labels_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """UC5: Huấn luyện mô hình MLP theo cấu hình, đánh giá val và lưu kết quả."""
        try:
            base_cfg = self._load_app_config(config)
            cfg = self._apply_overrides(base_cfg.values, overrides)

            img_p, lbl_p = resolve_idx_paths(
                cfg.raw_dir,
                split="train",
                images_path=images_path,
                labels_path=labels_path,
            )
            dataset = MnistDataset.from_idx(img_p, lbl_p)
            train_ds, val_ds = dataset.split(val_ratio=cfg.val_ratio, seed=cfg.seed)

            train_loader = DataLoader(
                train_ds,
                batch_size=cfg.batch_size,
                shuffle=True,
                seed=cfg.seed,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
            )

            model = self._model_controller.build_model(cfg)
            loss_fn = resolve_loss(cfg.loss_name)
            optimizer = OptimizerFactory.from_config(cfg.optimizer_config)

            callbacks: list[ICallback] = [
                LoggingCallback(
                    logger=logging.getLogger("digitapp.training"),
                    level=logging.INFO,
                )
            ]
            if cfg.early_stopping_patience is not None:
                callbacks.append(
                    EarlyStopping(
                        patience=cfg.early_stopping_patience,
                        min_delta=cfg.early_stopping_min_delta,
                    )
                )
            if extra_callbacks is not None:
                for cb in extra_callbacks:
                    callbacks.append(cb)

            trainer = Trainer(
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                callbacks=callbacks,
            )
            history = trainer.fit(
                train_loader,
                epochs=cfg.epochs,
                val_loader=val_loader,
            )

            target_path = resolve_repo_target(self._repository, cfg.model_path)
            self._model_controller.save_model(model, target_path)
        except (
            InvalidConfigError,
            ShapeMismatchError,
            StateError,
            ModelFileError,
            AppError,
        ) as exc:
            logger.error("UC5 train thất bại: %s", exc)
            raise

        latest = history.latest() or {}
        logger.info(
            "UC5 train hoàn tất (%d epochs, val_acc=%.4f), đã lưu tới '%s'.",
            len(history),
            latest.get("val_acc", 0.0),
            target_path,
        )
        return {
            "model": model,
            "history": history,
            "model_path": target_path,
            "final_metrics": latest,
            "stopped_early": trainer.stop_requested,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
