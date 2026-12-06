"""Kiểm thử tích hợp chuỗi lõi phân hệ A + SGD trên bài toán XOR và lưu/nạp."""

from pathlib import Path

import numpy as np

from digitapp.controllers import ModelController
from nnlib.io import NpzModelRepository
from nnlib.losses import CrossEntropyLoss
from nnlib.optim.sgd import SGD
from nnlib.tensor import Tensor


def test_core_pipeline_learns_xor_and_roundtrips_via_controller(
    tmp_path: Path,
) -> None:
    """Chứng minh Builder -> Sequential -> CrossEntropy -> SGD hội tụ XOR và lưu/nạp."""
    controller = ModelController(repository=NpzModelRepository(tmp_path))
    model = controller.build_model(
        [
            {
                "type": "dense",
                "in_features": 2,
                "out_features": 8,
                "init": "xavier",
                "seed": 42,
            },
            {"type": "tanh"},
            {
                "type": "dense",
                "in_features": 8,
                "out_features": 2,
                "init": "xavier",
                "seed": 7,
            },
            {"type": "softmax"},
        ],
        name="xor_mlp",
    )

    x_xor = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    y_xor = Tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    true_classes = np.array([0, 1, 1, 0])

    loss_fn = CrossEntropyLoss()
    optimizer = SGD(lr=0.25, momentum=0.9)
    params = model.parameters()

    losses: list[float] = []
    for _ in range(150):
        optimizer.zero_grad(params)
        probs = model.forward(x_xor)
        losses.append(loss_fn.forward(probs, y_xor))
        model.backward(loss_fn.backward())
        optimizer.step(params)

    assert losses[-1] < losses[0] * 0.1
    preds = np.argmax(controller.forward(model, x_xor).data, axis=1)
    assert np.array_equal(preds, true_classes)

    # Kiểm tra UC4: lưu rồi nạp lại mô hình đã học và đối chiếu đầu ra y hệt
    controller.save_model(model, "xor_trained")
    reloaded = controller.load_model("xor_trained")
    reloaded_out = controller.forward(reloaded, x_xor)
    assert np.array_equal(reloaded_out.data, controller.forward(model, x_xor).data)
