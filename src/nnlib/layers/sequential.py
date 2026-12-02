"""Lớp gộp chuỗi Sequential (mẫu thiết kế Composite) cho các lớp mạng."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import numpy as np

from nnlib.exceptions import InvalidConfigError, StateError
from nnlib.layers.base import Layer
from nnlib.tensor import Parameter, Tensor


class Sequential(Layer):
    """Chuỗi các lớp mạng nối tiếp nhau (Vai trò: Composite trong mẫu Composite)."""

    def __init__(
        self,
        layers: Iterable[Layer] | None = None,
        name: str | None = None,
    ) -> None:
        """Khởi tạo Sequential từ tập lớp con ban đầu (có thể để trống rồi add)."""
        super().__init__(name=name)
        self._layers: list[Layer] = []
        self._has_forwarded: bool = False

        if layers is not None:
            if isinstance(layers, (str, bytes)) or not isinstance(layers, Iterable):
                raise InvalidConfigError(
                    "Tham số layers của Sequential phải là một iterable các Layer."
                )
            for layer in layers:
                self.add(layer)

    @property
    def layers(self) -> list[Layer]:
        """Trả về bản sao danh sách các lớp con theo đúng thứ tự thực thi."""
        return list(self._layers)

    def __len__(self) -> int:
        """Trả về số lượng lớp con trực tiếp trong Sequential."""
        return len(self._layers)

    def __iter__(self) -> Iterator[Layer]:
        """Duyệt lần lượt các lớp con trực tiếp trong Sequential."""
        return iter(self._layers)

    def __getitem__(self, index: int) -> Layer:
        """Truy cập lớp con tại vị trí index."""
        return self._layers[index]

    @staticmethod
    def _contains_layer(container: Layer, target: Layer) -> bool:
        """Kiểm tra đệ quy xem target đã nằm trong cây lớp container chưa."""
        if container is target:
            return True
        if isinstance(container, Sequential):
            return any(
                Sequential._contains_layer(child, target) for child in container._layers
            )
        return False

    def add(self, layer: Layer) -> Sequential:
        """Thêm một lớp con vào cuối chuỗi (hỗ trợ cả Sequential lồng nhau)."""
        if not isinstance(layer, Layer):
            raise InvalidConfigError(
                f"Mỗi phần tử trong Sequential phải kế thừa Layer, nhận {layer!r}."
            )
        if self._contains_layer(layer, self):
            raise InvalidConfigError(
                "Không thể tạo chu trình khi thêm Sequential vào bên trong nó."
            )
        if not self._training:
            layer.eval()
        self._layers.append(layer)
        self._has_forwarded = False
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Lan truyền thuận tuần tự từ lớp đầu đến lớp cuối."""
        if not self._layers:
            raise StateError(
                f"{self._name}: Sequential chưa có lớp nào để thực hiện forward()."
            )
        self._has_forwarded = False
        out = x
        for layer in self._layers:
            out = layer.forward(out)
        self._has_forwarded = True
        return out

    def backward(self, grad_out: Tensor) -> Tensor:
        """Lan truyền ngược theo thứ tự đảo ngược từ lớp cuối về lớp đầu."""
        # Rule R2
        if not self._layers or not self._has_forwarded:
            raise StateError(f"{self._name}: backward() phải được gọi sau forward().")
        grad = grad_out
        for layer in reversed(self._layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[Parameter]:
        """Gom đệ quy toàn bộ Parameter của các lớp con theo đúng thứ tự."""
        params: list[Parameter] = []
        for layer in self._layers:
            params.extend(layer.parameters())
        return params

    def train(self) -> None:
        """Bật chế độ huấn luyện cho Sequential và toàn bộ các lớp con."""
        super().train()
        for layer in self._layers:
            layer.train()

    def eval(self) -> None:
        """Bật chế độ suy luận cho Sequential và toàn bộ các lớp con."""
        super().eval()
        for layer in self._layers:
            layer.eval()

    def state_dict(self) -> dict[str, np.ndarray]:
        """Trích xuất trọng số các lớp con với tiền tố vị trí (vd ``0.weights``)."""
        state: dict[str, np.ndarray] = {}
        for idx, layer in enumerate(self._layers):
            for sub_key, arr in layer.state_dict().items():
                state[f"{idx}.{sub_key}"] = arr
        return state

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        """Nạp trọng số vào các lớp con theo nguyên tắc toàn bộ hoặc không."""
        # Rule R6
        if not isinstance(state, Mapping):
            raise InvalidConfigError(
                "state_dict phải là ánh xạ tên -> mảng, "
                f"nhận được {type(state).__name__}."
            )

        snapshots = [
            (layer, layer.state_dict()) for layer in self._layers if layer.state_dict()
        ]
        try:
            for idx, layer in enumerate(self._layers):
                prefix = f"{idx}."
                sub_state = {
                    key[len(prefix) :]: val
                    for key, val in state.items()
                    if key.startswith(prefix)
                }
                layer.load_state_dict(sub_state)
        except Exception:
            for layer, old_state in snapshots:
                layer.load_state_dict(old_state)
            raise
