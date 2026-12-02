"""Kiểm thử đơn vị cho IModelRepository và NpzModelRepository (bao gồm T12, R6)."""

import json
from pathlib import Path

import numpy as np
import pytest

from digitapp.config.app_config import AppConfig
from nnlib.exceptions import InvalidConfigError, ModelFileError, ShapeMismatchError
from nnlib.initializers import HeInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import (
    Activation,
    Dense,
    Layer,
    LayerFactory,
    ReLU,
    Sequential,
    Sigmoid,
)
from nnlib.models import IModelRepository, ModelBuilder
from nnlib.tensor import Tensor


def test_t12_npz_repository_roundtrip_and_path_variants(tmp_path: Path) -> None:
    """T12: Lưu rồi nạp mô hình từ config cho đầu ra y hệt và hỗ trợ base_path."""
    cfg = AppConfig()
    cfg.load()
    model = ModelBuilder.from_config(cfg.model_layers, name="mnist_mlp")
    model.eval()

    repo = NpzModelRepository(base_path=tmp_path)
    assert isinstance(repo, IModelRepository)
    assert repo.base_path == tmp_path

    # Lưu bằng đường dẫn tương đối không đuôi (như config/config.json)
    repo.save(model, "checkpoints/mnist_mlp")
    assert (tmp_path / "checkpoints" / "mnist_mlp.json").is_file()
    assert (tmp_path / "checkpoints" / "mnist_mlp.npz").is_file()

    # Nạp lại bằng các biến thể đuôi .npz / .json và đường dẫn có dấu chấm
    for load_target in (
        "checkpoints/mnist_mlp",
        "checkpoints/mnist_mlp.npz",
        "checkpoints/mnist_mlp.json",
    ):
        loaded = repo.load(load_target)
        assert isinstance(loaded, Sequential)
        assert loaded.name == "mnist_mlp"
        assert loaded.training is False

        x = Tensor(np.random.default_rng(7).normal(size=(5, 784)).astype(np.float32))
        assert np.array_equal(loaded.forward(x).data, model.forward(x).data)

        orig_state = model.state_dict()
        loaded_state = loaded.state_dict()
        assert set(loaded_state.keys()) == set(orig_state.keys())
        for key, orig_arr in orig_state.items():
            assert np.array_equal(loaded_state[key], orig_arr)
            assert loaded_state[key].dtype == orig_arr.dtype

    # Hỗ trợ tên tệp có dấu chấm trong stem, lớp đơn float64 và Sequential lồng nhau
    repo.save(model, "releases/v1.0_mlp")
    assert (tmp_path / "releases" / "v1.0_mlp.json").is_file()
    assert (tmp_path / "releases" / "v1.0_mlp.npz").is_file()

    single_dense = Dense(
        3, 2, weight_initializer=HeInitializer(seed=1), dtype=np.float64
    )
    nested = Sequential([Sequential([single_dense, ReLU()]), Sigmoid()], name="nested")
    nested_path = tmp_path / "nested_f64"
    repo_no_base = NpzModelRepository()
    repo_no_base.save(nested, nested_path)
    loaded_nested = repo_no_base.load(nested_path)

    x64 = Tensor(np.random.default_rng(11).normal(size=(3, 3)).astype(np.float64))
    assert np.array_equal(loaded_nested.forward(x64).data, nested.forward(x64).data)

    # Hỗ trợ mô hình không có tham số học được
    no_param_model = Sequential([ReLU(), Sigmoid()])
    repo.save(no_param_model, "no_params")
    loaded_no_param = repo.load("no_params")
    assert np.array_equal(
        loaded_no_param.forward(Tensor([[-1.0, 2.0]])).data,
        no_param_model.forward(Tensor([[-1.0, 2.0]])).data,
    )


def test_npz_repository_supports_registered_extension_layer(tmp_path: Path) -> None:
    """Lớp mở rộng mới đăng ký qua @LayerFactory.register tự động lưu/nạp được."""
    try:

        @LayerFactory.register("gain_test")
        class _GainLayer(Activation):
            def __init__(self, gain: float = 1.5, name: str | None = None) -> None:
                super().__init__(name=name)
                self._gain = gain

            @property
            def gain(self) -> float:
                return self._gain

            def forward(self, x: Tensor) -> Tensor:
                self._cache = x.data.copy()
                return Tensor(x.data * self._gain)

            def backward(self, grad_out: Tensor) -> Tensor:
                _ = self._require_cache(self._cache)
                return Tensor(grad_out.data * self._gain)

        model = Sequential([Dense(2, 2), _GainLayer(gain=2.5)])
        repo = NpzModelRepository(tmp_path)
        repo.save(model, "ext_model")
        loaded = repo.load("ext_model")

        x = Tensor([[1.0, -2.0]], dtype=np.float32)
        assert np.array_equal(loaded.forward(x).data, model.forward(x).data)
    finally:
        LayerFactory._registry.pop("gain_test", None)


def test_t12_npz_repository_r6_validation_and_corruption_errors(tmp_path: Path) -> None:
    """T12 (R6): Kiểm tra phiên bản định dạng, file hỏng và sai shape -> lỗi rõ."""
    repo = NpzModelRepository(tmp_path)
    model = Sequential([Dense(4, 3, weight_initializer=HeInitializer(seed=3)), ReLU()])
    repo.save(model, "base_model")

    json_file = tmp_path / "base_model.json"
    npz_file = tmp_path / "base_model.npz"
    orig_json_text = json_file.read_text(encoding="utf-8")
    with np.load(npz_file, allow_pickle=False) as data:
        orig_weights = {k: data[k].copy() for k in data.files}

    # 1. Phiên bản định dạng sai hoặc bị thiếu (R6)
    for bad_version in (2, 0, "1", True, None):
        corrupted = json.loads(orig_json_text)
        if bad_version is None:
            corrupted.pop("format_version")
        else:
            corrupted["format_version"] = bad_version
        json_file.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(ModelFileError):
            repo.load("base_model")

    # 2. JSON khai báo sai shape tham số hoặc thiếu khóa tham số
    corrupted = json.loads(orig_json_text)
    corrupted["parameters"]["0.weights"]["shape"] = [9, 9]
    json_file.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ShapeMismatchError):
        repo.load("base_model")

    corrupted = json.loads(orig_json_text)
    corrupted["architecture"]["layers"][0]["type"] = "unknown_layer"
    json_file.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    # Khôi phục JSON chuẩn để kiểm tra các lỗi về tệp .npz
    json_file.write_text(orig_json_text, encoding="utf-8")

    # 3. Trọng số trong .npz sai shape -> ShapeMismatchError
    bad_shape_weights = dict(orig_weights)
    bad_shape_weights["0.weights"] = np.zeros((2, 2), dtype=np.float32)
    np.savez(npz_file, **bad_shape_weights)
    with pytest.raises(ShapeMismatchError):
        repo.load("base_model")

    # 4. Trọng số trong .npz sai dtype -> ModelFileError
    bad_dtype_weights = dict(orig_weights)
    bad_dtype_weights["0.weights"] = orig_weights["0.weights"].astype(np.float64)
    np.savez(npz_file, **bad_dtype_weights)
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    # 5. Thiếu khóa hoặc dư khóa trong .npz -> ModelFileError
    missing_key_weights = {"0.weights": orig_weights["0.weights"]}
    np.savez(npz_file, **missing_key_weights)
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    extra_key_weights = dict(orig_weights)
    extra_key_weights["extra"] = np.zeros((1,), dtype=np.float32)
    np.savez(npz_file, **extra_key_weights)
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    # 6. Tệp .npz hỏng hoặc tệp .json hỏng cú pháp / thiếu tệp
    npz_file.write_bytes(b"corrupted_zip_bytes")
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    json_file.write_text("{ invalid json", encoding="utf-8")
    with pytest.raises(ModelFileError):
        repo.load("base_model")

    with pytest.raises(ModelFileError):
        repo.load("does_not_exist")


def test_repository_invalid_arguments_and_unregistered_layer(tmp_path: Path) -> None:
    """Kiểm tra ABC và các tham số không hợp lệ khi khởi tạo/lưu/nạp."""
    with pytest.raises(TypeError):
        IModelRepository()  # type: ignore[abstract]

    with pytest.raises(InvalidConfigError):
        NpzModelRepository(base_path="")
    with pytest.raises(InvalidConfigError):
        NpzModelRepository(base_path=123)  # type: ignore[arg-type]

    repo = NpzModelRepository(tmp_path)
    model = Sequential([Dense(2, 2)])

    with pytest.raises(ModelFileError):
        repo.save(model, "")
    with pytest.raises(ModelFileError):
        repo.save(model, tmp_path)
    with pytest.raises(ModelFileError):
        repo.load("")
    with pytest.raises(ModelFileError):
        repo.save("not_a_layer", "bad")  # type: ignore[arg-type]
    with pytest.raises(ModelFileError):
        repo.save(Sequential(), "empty")

    class _UnregisteredLayer(Layer):
        def forward(self, x: Tensor) -> Tensor:
            return x

        def backward(self, grad_out: Tensor) -> Tensor:
            return grad_out

    with pytest.raises(ModelFileError):
        repo.save(_UnregisteredLayer(), "unregistered")
