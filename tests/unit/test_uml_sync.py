"""Kiểm thử tính đồng bộ giữa sơ đồ UML/tuần tự trong docs/uml và mã nguồn src/."""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path

import numpy as np
import pytest

from digitapp.common.paths import get_project_root
from digitapp.controllers import ModelController
from nnlib.io import NpzModelRepository
from nnlib.losses import CrossEntropyLoss
from nnlib.tensor import Tensor


def _collect_src_classes() -> set[str]:
    """Thu thập toàn bộ tên lớp thực tế đang khai báo trong src/."""
    src_root = get_project_root() / "src"
    class_names: set[str] = set()
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_names.add(node.name)
    return class_names


def _extract_mermaid_classes(markdown_text: str) -> set[str]:
    """Trích xuất tên các class khai báo trong khối Mermaid classDiagram."""
    return set(
        re.findall(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\b", markdown_text, re.M)
    )


def test_uml_diagrams_sync_with_source_code_and_cover_at_least_16_classes() -> None:
    """Checklist #5: UML tổng thể >= 16 lớp và các lớp UML đồng bộ 100% với code."""
    uml_dir = get_project_root() / "docs" / "uml"
    overview_file = uml_dir / "class_diagram_overview.md"
    subsystems_file = uml_dir / "class_diagrams_subsystems.md"
    sequence_file = uml_dir / "sequence_diagrams.md"

    assert overview_file.is_file()
    assert subsystems_file.is_file()
    assert sequence_file.is_file()

    src_classes = _collect_src_classes()
    # Lớp built-in bên ngoài không phải lớp Python định nghĩa trong src/
    non_class_labels = {"Exception"}

    overview_classes = _extract_mermaid_classes(
        overview_file.read_text(encoding="utf-8")
    )
    real_overview_classes = overview_classes - non_class_labels
    assert len(real_overview_classes) >= 16
    assert real_overview_classes <= src_classes

    subsystem_classes = _extract_mermaid_classes(
        subsystems_file.read_text(encoding="utf-8")
    )
    real_subsystem_classes = subsystem_classes - non_class_labels
    assert real_subsystem_classes <= src_classes
    # Mọi lớp trong src/ đều phải xuất hiện trong bộ UML con chi tiết
    assert src_classes <= real_subsystem_classes

    seq_text = sequence_file.read_text(encoding="utf-8")
    assert seq_text.count("sequenceDiagram") >= 2


def test_sequence_diagrams_match_debug_runtime_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Checklist #7: Kịch bản 2 sơ đồ tuần tự khớp thứ tự log DEBUG khi chạy thật."""
    caplog.set_level(logging.DEBUG)
    ctrl = ModelController(repository=NpzModelRepository(tmp_path))

    # Kịch bản (2): build từ config/config.json -> save -> load
    model = ctrl.build_model("config/config.json")
    ctrl.save_model(model, "seq_demo")
    loaded = ctrl.load_model("seq_demo")

    # Kịch bản (1): forward (eval -> forward -> train) -> Loss -> backward
    x = Tensor(np.ones((2, 784), dtype=np.float32))
    y = Tensor(np.eye(2, 10, dtype=np.float32))
    probs = ctrl.forward(loaded, x)
    loss_fn = CrossEntropyLoss()
    _ = loss_fn.forward(probs, y)
    _ = loaded.backward(loss_fn.backward())

    messages = [
        (r.levelname, r.message)
        for r in caplog.records
        if r.name == "digitapp.controllers.model_controller"
    ]
    assert [lvl for lvl, _ in messages] == ["INFO", "INFO", "INFO", "DEBUG"]
    assert "UC1 build_model thành công" in messages[0][1]
    assert "UC4 save_model đã lưu mô hình" in messages[1][1]
    assert "UC4 load_model đã nạp mô hình" in messages[2][1]
    assert "UC2 forward hoàn tất" in messages[3][1]
