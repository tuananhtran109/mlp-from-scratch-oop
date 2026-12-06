"""Kiểm thử đơn vị cho Prediction và Predictor (bao gồm Rule R11 / T22)."""

from __future__ import annotations

import logging
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from digitapp.predictor import Prediction, Predictor
from nnlib.exceptions import InvalidConfigError, ShapeMismatchError
from nnlib.initializers import ZerosInitializer
from nnlib.io import NpzModelRepository
from nnlib.layers import Dense, Dropout, Layer, Sequential, Softmax
from nnlib.models.repository import IModelRepository
from nnlib.tensor import Tensor


class _StubLayer(Layer):
    """Lớp giả lập trả về đầu ra cố định để kiểm thử Predictor."""

    def __init__(self, output: Any) -> None:
        super().__init__(name="stub_layer")
        self._output = output
        self.received_tensors: list[Tensor] = []
        self.training_states_on_forward: list[bool] = []

    def forward(self, x: Tensor) -> Tensor:
        self.received_tensors.append(x)
        self.training_states_on_forward.append(self.training)
        return self._output

    def backward(self, grad_out: Tensor) -> Tensor:
        return grad_out


class _SpyRepository(IModelRepository):
    """Kho lưu trữ giả lập ghi lại số lần gọi load mà không dùng tệp."""

    def __init__(self, model: Layer) -> None:
        self._model = model
        self.load_calls: list[str] = []

    def save(self, model: Layer, path: str) -> None:
        raise NotImplementedError("Không sử dụng trong kiểm thử tải.")

    def load(self, path: str) -> Layer:
        self.load_calls.append(path)
        return self._model


class TestPredictorR11:
    """Bộ kiểm thử T22 và hành vi cốt lõi của Predictor."""

    def test_t22_low_confidence_returns_uncertain_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """T22 (R11): max(probs) < threshold thì is_confident=False."""
        probs = Tensor(np.array([[0.10, 0.45, 0.25, 0.20]], dtype=np.float32))
        model = _StubLayer(probs)
        model.train()
        predictor = Predictor(model=model, threshold=0.6)

        with caplog.at_level(logging.DEBUG, logger="digitapp.predictor"):
            result = predictor.predict(np.ones(8, dtype=np.float32))

        assert isinstance(result, Prediction)
        assert result.digit == 1
        assert result.confidence == pytest.approx(0.45)
        assert result.is_confident is False
        assert result.message == "Không chắc chắn"
        assert result.probabilities == pytest.approx((0.10, 0.45, 0.25, 0.20))
        assert model.training_states_on_forward == [False]
        assert model.training is False
        assert any(
            "Predictor(R11)" in rec.message and "is_confident=False" in rec.message
            for rec in caplog.records
        )

    def test_t22_boundary_and_high_confidence(self) -> None:
        """Ngưỡng biên confidence == threshold được xem là đủ tin cậy."""
        exact_boundary = _StubLayer(
            Tensor(np.array([[0.1, 0.3, 0.6]], dtype=np.float64))
        )
        predictor_exact = Predictor(model=exact_boundary, threshold=0.6)
        res_exact = predictor_exact.predict(np.zeros(4, dtype=np.float64))

        assert res_exact.digit == 2
        assert res_exact.confidence == pytest.approx(0.6)
        assert res_exact.is_confident is True
        assert res_exact.message == "Dự đoán: 2 (60.0%)"

        just_below = _StubLayer(
            Tensor(np.array([[0.1001, 0.3, 0.5999]], dtype=np.float64))
        )
        res_below = Predictor(model=just_below, threshold=0.6).predict(
            np.zeros(4, dtype=np.float64)
        )
        assert res_below.is_confident is False
        assert res_below.message == "Không chắc chắn"

    def test_prediction_is_immutable(self) -> None:
        """Prediction phải là dataclass đóng băng (frozen)."""
        model = _StubLayer(Tensor(np.array([[0.2, 0.8]], dtype=np.float32)))
        prediction = Predictor(model=model, threshold=0.6).predict(
            np.array([1.0, 0.0], dtype=np.float32)
        )

        with pytest.raises(FrozenInstanceError):
            prediction.digit = 0  # type: ignore[misc]

    def test_predict_enforces_eval_mode_on_dropout_sequential(self) -> None:
        """predict() chuyển Sequential có Dropout từ train() sang eval()."""
        model = Sequential(
            [
                Dense(16, 12),
                Dropout(rate=0.5, seed=7),
                Dense(12, 10),
                Softmax(),
            ]
        )
        model.train()
        assert model.training is True

        predictor = Predictor(model=model, threshold=0.1)
        x = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        first = predictor.predict(x)
        second = predictor.predict(x)

        assert model.training is False
        assert first == second
        assert len(first.probabilities) == 10
        assert sum(first.probabilities) == pytest.approx(1.0, abs=1e-5)


class TestPredictorInputsAndRepository:
    """Kiểm thử chuẩn hóa đầu vào và nạp mô hình qua IModelRepository."""

    def test_accepts_1d_2d_numpy_and_tensor_equivalently(self) -> None:
        """Đầu vào 1D/2D dạng ndarray và Tensor cho kết quả giống nhau."""
        dense = Dense(
            4,
            3,
            weight_initializer=ZerosInitializer(),
            bias_initializer=ZerosInitializer(),
        )
        dense.load_state_dict(
            {
                "weights": np.zeros((4, 3), dtype=np.float32),
                "bias": np.log(np.array([0.1, 0.7, 0.2], dtype=np.float32)),
            }
        )
        predictor = Predictor(model=Sequential([dense, Softmax()]), threshold=0.6)

        arr_1d = np.array([1.0, 0.5, 0.2, 0.0], dtype=np.float32)
        arr_2d = arr_1d.reshape(1, 4)
        pred_1d = predictor.predict(arr_1d)
        pred_2d = predictor.predict(arr_2d)
        pred_t1d = predictor.predict(Tensor(arr_1d))
        pred_t2d = predictor.predict(Tensor(arr_2d))

        assert pred_1d == pred_2d == pred_t1d == pred_t2d
        assert pred_1d.digit == 1
        assert pred_1d.is_confident is True

    def test_integer_input_casts_to_float32_and_float64_preserved(self) -> None:
        """Mảng nguyên được ép về float32; float64 được giữ nguyên dtype."""
        stub = _StubLayer(Tensor(np.array([[0.25, 0.75]], dtype=np.float32)))
        predictor = Predictor(model=stub, threshold=0.5)

        predictor.predict(np.array([0, 255, 128], dtype=np.uint8))
        predictor.predict(np.array([0.0, 1.0, 0.5], dtype=np.float64))

        assert stub.received_tensors[0].shape == (1, 3)
        assert stub.received_tensors[0].dtype == np.float32
        assert stub.received_tensors[1].shape == (1, 3)
        assert stub.received_tensors[1].dtype == np.float64

    def test_from_repository_with_spy_and_real_npz(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """from_repository() nạp qua IModelRepository và tương thích Npz."""
        stub = _StubLayer(Tensor(np.array([[0.15, 0.85]], dtype=np.float32)))
        spy_repo = _SpyRepository(stub)

        with caplog.at_level(logging.DEBUG, logger="digitapp.predictor"):
            from_spy = Predictor.from_repository(
                spy_repo, Path("models/mnist_mlp"), threshold=0.7
            )

        assert from_spy.model is stub
        assert from_spy.threshold == pytest.approx(0.7)
        expected_path = str(Path("models/mnist_mlp"))
        assert spy_repo.load_calls == [expected_path]
        assert any("models" in rec.message for rec in caplog.records)

        real_model = Sequential([Dense(6, 4), Softmax()])
        npz_repo = NpzModelRepository(base_path=tmp_path)
        npz_repo.save(real_model, "saved_mlp")

        from_npz = Predictor.from_repository(npz_repo, "saved_mlp", threshold=0.25)
        result = from_npz.predict(np.ones(6, dtype=np.float32))
        assert len(result.probabilities) == 4
        assert from_npz.model.training is False


class TestPredictorValidationErrors:
    """Kiểm thử kiểm tra hợp lệ tham số, đầu vào và đầu ra mô hình."""

    def test_invalid_init_and_boundary_thresholds(self) -> None:
        """Kiểm tra ngưỡng [0.0, 1.0] và từ chối model/threshold sai."""
        stub = _StubLayer(Tensor(np.array([[0.5, 0.5]], dtype=np.float32)))
        assert Predictor(stub, threshold=0.0).threshold == 0.0
        assert Predictor(stub, threshold=1.0).threshold == 1.0

        with pytest.raises(InvalidConfigError):
            Predictor(model="not_a_layer")  # type: ignore[arg-type]

        invalid_thresholds: list[Any] = [
            -0.01,
            1.01,
            float("nan"),
            float("inf"),
            True,
            False,
            "0.6",
            None,
        ]
        for bad_threshold in invalid_thresholds:
            with pytest.raises(InvalidConfigError):
                Predictor(model=stub, threshold=bad_threshold)

    def test_from_repository_validates_before_loading(self) -> None:
        """from_repository() phải từ chối cấu hình sai trước khi gọi load()."""
        stub = _StubLayer(Tensor(np.array([[0.3, 0.7]], dtype=np.float32)))
        spy_repo = _SpyRepository(stub)

        with pytest.raises(InvalidConfigError):
            Predictor.from_repository("bad_repo", "m")  # type: ignore[arg-type]

        for bad_path in ("", "   ", 123):
            with pytest.raises(InvalidConfigError):
                Predictor.from_repository(
                    spy_repo,
                    bad_path,  # type: ignore[arg-type]
                )

        with pytest.raises(InvalidConfigError):
            Predictor.from_repository(spy_repo, "valid_path", threshold=1.5)

        assert spy_repo.load_calls == []

    def test_predict_rejects_bad_inputs(self) -> None:
        """Từ chối kiểu không hợp lệ, giá trị không hữu hạn và sai shape."""
        stub = _StubLayer(Tensor(np.array([[0.2, 0.8]], dtype=np.float32)))
        predictor = Predictor(model=stub, threshold=0.6)

        for bad_type in ([1.0, 2.0], "bad", np.array([True, False])):
            with pytest.raises(InvalidConfigError):
                predictor.predict(bad_type)  # type: ignore[arg-type]

        with pytest.raises(InvalidConfigError):
            predictor.predict(np.array(["1.0", "2.0"]))

        for non_finite in (
            np.array([0.0, np.nan], dtype=np.float32),
            Tensor(np.array([[0.0, np.inf]], dtype=np.float32)),
        ):
            with pytest.raises(InvalidConfigError):
                predictor.predict(non_finite)

        for bad_shape in (
            np.array([], dtype=np.float32),
            np.empty((1, 0), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            np.zeros((1, 2, 2), dtype=np.float32),
            np.array(1.0, dtype=np.float32),
        ):
            with pytest.raises(ShapeMismatchError):
                predictor.predict(bad_shape)

    def test_predict_rejects_invalid_model_outputs(self) -> None:
        """Từ chối đầu ra mô hình sai shape, không phải Tensor hoặc NaN."""
        vec = np.ones(4, dtype=np.float32)

        with pytest.raises(InvalidConfigError):
            Predictor(_StubLayer([0.2, 0.8])).predict(vec)

        for bad_out in (
            Tensor(np.array([0.2, 0.8], dtype=np.float32)),
            Tensor(np.ones((2, 3), dtype=np.float32)),
            Tensor(np.array([[1.0]], dtype=np.float32)),
        ):
            with pytest.raises(ShapeMismatchError):
                Predictor(_StubLayer(bad_out)).predict(vec)

        with pytest.raises(InvalidConfigError):
            Predictor(
                _StubLayer(Tensor(np.array([[np.nan, 1.0]], dtype=np.float32)))
            ).predict(vec)
