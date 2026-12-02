"""Kiểm thử đơn vị cho LayerFactory và ModelBuilder (bao gồm T11 và R5)."""

import numpy as np
import pytest

from digitapp.config.app_config import AppConfig
from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.initializers import HeInitializer, XavierInitializer
from nnlib.layers import (
    Activation,
    Dense,
    Dropout,
    LayerFactory,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from nnlib.models import ModelBuilder
from nnlib.tensor import Tensor


def test_t11_layer_factory_creates_all_registered_layers_and_rejects_unknown() -> None:
    """T11: LayerFactory tạo đúng các lớp chuẩn và ném InvalidConfigError khi tên lạ."""
    assert set(LayerFactory.available_types()) >= {
        "dense",
        "relu",
        "sigmoid",
        "tanh",
        "softmax",
        "dropout",
        "sequential",
    }

    dense = LayerFactory.create(
        "Dense", in_features=4, out_features=3, init="he", seed=42
    )
    assert isinstance(dense, Dense)
    assert dense.in_features == 4
    assert dense.out_features == 3

    dense_from_cfg = LayerFactory.from_config(
        {"type": "dense", "in_features": 3, "out_features": 2, "init": "xavier"}
    )
    assert isinstance(dense_from_cfg, Dense)
    assert dense_from_cfg.in_features == 3
    assert dense_from_cfg.out_features == 2

    assert isinstance(LayerFactory.create("relu"), ReLU)
    assert isinstance(LayerFactory.create("sigmoid"), Sigmoid)
    assert isinstance(LayerFactory.create("tanh"), Tanh)
    softmax = LayerFactory.create("softmax", axis=-1)
    assert isinstance(softmax, Softmax)
    assert softmax.axis == -1

    dropout = LayerFactory.create("dropout", rate=0.25, seed=9)
    assert isinstance(dropout, Dropout)
    assert dropout.rate == 0.25
    assert dropout.seed == 9

    # Tên lớp lạ hoặc tham số sai -> InvalidConfigError
    with pytest.raises(InvalidConfigError):
        LayerFactory.create("conv2d")
    with pytest.raises(InvalidConfigError):
        LayerFactory.create("")
    with pytest.raises(InvalidConfigError):
        LayerFactory.create("dense", in_features=4, out_features=3, init="unknown")
    with pytest.raises(InvalidConfigError):
        LayerFactory.create("relu", unknown_arg=1)
    with pytest.raises(InvalidConfigError):
        LayerFactory.from_config({"in_features": 4})


def test_layer_factory_register_decorator_supports_extension() -> None:
    """Decorator @LayerFactory.register mở rộng lớp mới không cần sửa factory."""
    try:

        @LayerFactory.register("scale_test")
        class _ScaleLayer(Activation):
            def __init__(self, scale: float = 2.0) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, x: Tensor) -> Tensor:
                self._cache = x.data.copy()
                return Tensor(x.data * self.scale)

            def backward(self, grad_out: Tensor) -> Tensor:
                _ = self._require_cache(self._cache)
                return Tensor(grad_out.data * self.scale)

        created = LayerFactory.from_config({"type": "scale_test", "scale": 3.0})
        assert isinstance(created, _ScaleLayer)
        assert np.allclose(created.forward(Tensor([[2.0]])).data, [[6.0]])

        # Trùng tên đăng ký cho lớp khác -> InvalidConfigError
        with pytest.raises(InvalidConfigError):

            @LayerFactory.register("scale_test")
            class _DuplicateLayer(ReLU):
                pass

        # Không cho đăng ký lớp trừu tượng hoặc kiểu không kế thừa Layer
        with pytest.raises(InvalidConfigError):
            LayerFactory.register("abs_act")(Activation)  # type: ignore[type-abstract]
        with pytest.raises(InvalidConfigError):
            LayerFactory.register("not_layer")(dict)  # type: ignore[arg-type]
    finally:
        LayerFactory._registry.pop("scale_test", None)


def test_t11_model_builder_r5_dimension_checks_and_fluent_api() -> None:
    """T11 (R5): ModelBuilder kiểm tra out_features == in_features và lỗi lệch."""
    builder = ModelBuilder(input_dim=10, name="mlp_fluent")
    assert builder.input_dim == 10
    assert builder.current_dim == 10

    model = (
        builder.add("dense", out_features=6, init="he")
        .add("relu")
        .add("dropout", rate=0.2, seed=1)
        .add("dense", in_features=6, out_features=4, init="xavier")
        .add("softmax")
        .build()
    )

    assert isinstance(model, Sequential)
    assert model.name == "mlp_fluent"
    assert builder.current_dim == 4
    assert len(builder.layers) == 5

    out = model.forward(Tensor(np.ones((3, 10), dtype=np.float32)))
    assert out.shape == (3, 4)
    assert np.allclose(np.sum(out.data, axis=1), 1.0)

    # Lệch kích thước giữa input_dim hoặc Dense trước với Dense sau
    with pytest.raises(ShapeMismatchError):
        ModelBuilder(input_dim=10).add("dense", in_features=8, out_features=4)

    bad_builder = ModelBuilder().add("dense", in_features=8, out_features=5).add("relu")
    with pytest.raises(ShapeMismatchError):
        bad_builder.add("dense", in_features=6, out_features=2)

    # Kiểm tra R5 cả khi thêm một khối Sequential lồng nhau bị lệch chiều
    bad_block = Sequential([Dense(7, 3)])
    with pytest.raises(ShapeMismatchError):
        bad_builder.add(bad_block)

    good_block = Sequential([Dense(5, 3), Tanh()])
    ok_model = bad_builder.add(good_block).add("dense", out_features=2).build()
    assert ok_model.forward(Tensor(np.ones((2, 8), dtype=np.float32))).shape == (2, 2)


def test_model_builder_from_project_config_json() -> None:
    """Dựng được đầy đủ kiến trúc MLP 784->128->64->10 từ config/config.json."""
    cfg = AppConfig()
    cfg.load()

    model_from_root = ModelBuilder.from_config(cfg.values, input_dim=784)
    model_from_list = ModelBuilder.from_config(cfg.model_layers)

    assert len(model_from_root) == 7
    assert len(model_from_list) == 7
    assert isinstance(model_from_root[0], Dense)
    assert model_from_root[0].in_features == 784
    assert model_from_root[0].out_features == 128
    assert isinstance(model_from_root[5], Dense)
    assert model_from_root[5].in_features == 64
    assert model_from_root[5].out_features == 10
    assert isinstance(model_from_root[6], Softmax)

    model_from_root.eval()
    x = Tensor(np.random.default_rng(0).normal(size=(4, 784)).astype(np.float32))
    probs = model_from_root.forward(x)
    assert probs.shape == (4, 10)
    assert probs.dtype == np.float32
    assert np.allclose(np.sum(probs.data, axis=1), 1.0, atol=1e-6)


def test_model_builder_and_factory_invalid_configs() -> None:
    """Kiểm tra các trường hợp cấu hình không hợp lệ ở ModelBuilder & LayerFactory."""
    with pytest.raises(InvalidConfigError):
        ModelBuilder(input_dim=0)
    with pytest.raises(InvalidConfigError):
        ModelBuilder(input_dim=True)
    with pytest.raises(InvalidConfigError):
        ModelBuilder().build()
    with pytest.raises(InvalidConfigError):
        ModelBuilder().add(123)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError):
        ModelBuilder().add(Dense(2, 2), out_features=3)
    with pytest.raises(InvalidConfigError):
        ModelBuilder().add(Sequential())
    with pytest.raises(InvalidConfigError):
        ModelBuilder.from_config([])
    with pytest.raises(InvalidConfigError):
        ModelBuilder.from_config({"model": {"layers": []}})
    with pytest.raises(InvalidConfigError):
        ModelBuilder.from_config({"layers": "not_a_list"})  # type: ignore[dict-item]
    with pytest.raises(InvalidConfigError):
        LayerFactory.create(
            "dense",
            in_features=2,
            out_features=2,
            init="he",
            weight_initializer=XavierInitializer(),
        )
    with pytest.raises(InvalidConfigError):
        LayerFactory.create(
            "dense",
            in_features=2,
            out_features=2,
            weight_initializer=HeInitializer(),
            init_seed=42,
        )
    with pytest.raises(InvalidConfigError):
        ModelBuilder().add("dense", out_features=4)
