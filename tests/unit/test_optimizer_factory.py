"""Kiểm thử đơn vị cho OptimizerFactory (Factory Pattern với registry)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from nnlib.exceptions import InvalidConfigError
from nnlib.optim import SGD, Adam, IOptimizer, OptimizerFactory
from nnlib.tensor import Parameter


def test_optimizer_factory_registry_and_lookup() -> None:
    """Factory đăng ký sẵn sgd, adam và tra cứu không phân biệt hoa thường."""
    types = OptimizerFactory.available_types()
    assert "sgd" in types
    assert "adam" in types

    assert OptimizerFactory.get_optimizer_class("  SGD ") is SGD
    assert OptimizerFactory.get_optimizer_class("Adam") is Adam
    assert OptimizerFactory.get_type_name(SGD) == "sgd"
    assert OptimizerFactory.get_type_name(Adam) == "adam"


def test_optimizer_factory_create_and_from_config() -> None:
    """create() và from_config() khởi tạo đúng SGD và Adam kèm tham số cấu hình."""
    sgd = OptimizerFactory.create("sgd", lr=0.05, momentum=0.8)
    assert isinstance(sgd, SGD)
    assert sgd.lr == pytest.approx(0.05)
    assert sgd.momentum == pytest.approx(0.8)

    adam_cfg = {
        "name": "  ADAM ",
        "lr": 0.002,
        "beta1": 0.85,
        "beta2": 0.99,
        "eps": 1e-7,
    }
    adam_cfg_copy = dict(adam_cfg)
    adam = OptimizerFactory.from_config(adam_cfg)
    assert isinstance(adam, Adam)
    assert adam.lr == pytest.approx(0.002)
    assert adam.beta1 == pytest.approx(0.85)
    assert adam.beta2 == pytest.approx(0.99)
    assert adam.eps == pytest.approx(1e-7)
    assert adam_cfg == adam_cfg_copy


def test_optimizer_factory_supports_registering_custom_optimizer() -> None:
    """Đăng ký optimizer mới bằng decorator dùng được ngay mà không sửa code lõi."""
    snapshot = dict(OptimizerFactory._registry)
    try:

        @OptimizerFactory.register("dummy_opt")
        class _DummyOptimizer(IOptimizer):
            def step(self, params: Sequence[Parameter]) -> None:
                return None

        opt = OptimizerFactory.from_config({"name": "dummy_opt", "lr": 0.2})
        assert isinstance(opt, _DummyOptimizer)
        assert opt.lr == pytest.approx(0.2)
        assert OptimizerFactory.get_type_name(_DummyOptimizer) == "dummy_opt"
    finally:
        OptimizerFactory._registry.clear()
        OptimizerFactory._registry.update(snapshot)


def test_optimizer_factory_invalid_configs_and_registration() -> None:
    """Tên lạ, thiếu khóa, tham số sai hoặc đăng ký sai đều ném InvalidConfigError."""
    with pytest.raises(InvalidConfigError):
        OptimizerFactory.create("unknown_opt", lr=0.01)

    for bad_name in ("", "   ", None, 123):
        with pytest.raises(InvalidConfigError):
            OptimizerFactory.get_optimizer_class(bad_name)  # type: ignore[arg-type]

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.from_config("not_a_dict")  # type: ignore[arg-type]

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.from_config({"lr": 0.01})

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.from_config({"name": "adam", 1: 0.01})  # type: ignore[dict-item]

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.create("adam", lr=0.001, unknown_arg=42)

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.from_config({"name": "sgd", "lr": -0.1})

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.from_config({"name": "adam", "lr": 0.001, "beta1": 1.0})

    class _NotAnOptimizer:
        pass

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.register("")(SGD)

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.register("abstract_opt")(IOptimizer)

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.register("bad_cls")(_NotAnOptimizer)  # type: ignore[type-var]

    with pytest.raises(InvalidConfigError):
        OptimizerFactory.register("adam")(SGD)
