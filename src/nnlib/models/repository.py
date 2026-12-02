"""Interface IModelRepository cho lưu trữ và nạp mô hình mạng nơ-ron."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nnlib.layers.base import Layer


class IModelRepository(ABC):
    """Interface (Vai trò: Repository) tách tầng lõi khỏi cơ chế lưu trữ."""

    @abstractmethod
    def save(self, model: Layer, path: str) -> None:
        """Lưu kiến trúc và trọng số của mô hình ra đường dẫn đích."""

    @abstractmethod
    def load(self, path: str) -> Layer:
        """Nạp lại mô hình (kiến trúc và trọng số) từ đường dẫn đã lưu."""
