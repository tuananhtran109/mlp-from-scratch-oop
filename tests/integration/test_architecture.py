"""Kiểm thử kiến trúc I2: quét AST kiểm tra chiều phụ thuộc 4 tầng trong src/."""

from __future__ import annotations

import ast
from pathlib import Path

from digitapp.common.paths import get_project_root

INTERNAL_ROOTS: tuple[str, ...] = ("nnlib", "digitapp")
CORE_PACKAGES: tuple[str, ...] = (
    "nnlib.exceptions",
    "nnlib.tensor",
    "nnlib.gradcheck",
    "nnlib.initializers",
    "nnlib.layers",
    "nnlib.losses",
    "nnlib.models",
)
INFRA_PACKAGES: tuple[str, ...] = (
    "nnlib.io",
    "digitapp.config",
    "digitapp.common",
)


def _module_from_path(src_root: Path, file_path: Path) -> tuple[str, str]:
    """Suy ra (module_name, package_name) từ đường dẫn tệp trong src/."""
    rel = file_path.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        pkg_parts = parts[:-1]
        mod_name = ".".join(pkg_parts)
        return mod_name, mod_name
    mod_name = ".".join(parts)
    pkg_name = ".".join(parts[:-1])
    return mod_name, pkg_name


def _matches_prefix(target: str, prefix: str) -> bool:
    """Kiểm tra module target trùng khớp hoặc nằm bên trong package prefix."""
    return target == prefix or target.startswith(f"{prefix}.")


def _is_internal_target(target: str) -> bool:
    """Trả về True nếu module target thuộc package nội bộ nnlib hoặc digitapp."""
    return any(_matches_prefix(target, root) for root in INTERNAL_ROOTS)


def extract_internal_imports(source: str, package_name: str) -> list[str]:
    """Trích xuất danh sách import nội bộ đã chuẩn hóa từ mã nguồn Python."""
    tree = ast.parse(source)
    pkg_parts = package_name.split(".") if package_name else []
    targets: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_internal_target(alias.name):
                    targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base_module: str | None = node.module
            if node.level > 0:
                up = node.level - 1
                if up > len(pkg_parts):
                    continue
                base_parts = pkg_parts[: len(pkg_parts) - up]
                if node.module:
                    base_parts = [*base_parts, *node.module.split(".")]
                base_module = ".".join(base_parts)

            if not base_module or not _is_internal_target(base_module):
                continue

            # Nếu import trực tiếp từ gói cha (vd `from digitapp import config`),
            # kiểm tra theo từng alias để phân biệt chính xác module con.
            if base_module in INTERNAL_ROOTS:
                for alias in node.names:
                    if alias.name == "*":
                        targets.append(base_module)
                    else:
                        targets.append(f"{base_module}.{alias.name}")
            else:
                targets.append(base_module)

    return targets


def check_source_violations(
    module_name: str,
    package_name: str,
    source: str,
) -> list[str]:
    """Kiểm tra các quy tắc chiều phụ thuộc cho một module nguồn."""
    violations: list[str] = []
    imports = extract_internal_imports(source, package_name)

    for target in imports:
        # 1. Giao diện (cli / gui) chỉ được import digitapp.controllers (hoặc nội bộ)
        if _matches_prefix(module_name, "digitapp.cli"):
            allowed = _matches_prefix(
                target, "digitapp.controllers"
            ) or _matches_prefix(target, "digitapp.cli")
            if not allowed:
                violations.append(
                    f"{module_name} (tầng giao diện CLI) không được import '{target}'"
                )

        if _matches_prefix(module_name, "digitapp.gui"):
            allowed = _matches_prefix(
                target, "digitapp.controllers"
            ) or _matches_prefix(target, "digitapp.gui")
            if not allowed:
                violations.append(
                    f"{module_name} (tầng giao diện GUI) không được import '{target}'"
                )

        # 2. Tầng điều khiển (controllers) không được gọi ngược lên cli / gui
        if _matches_prefix(module_name, "digitapp.controllers") and (
            _matches_prefix(target, "digitapp.cli")
            or _matches_prefix(target, "digitapp.gui")
        ):
            violations.append(
                f"{module_name} (tầng ứng dụng) không được import '{target}'"
            )

        # 3. Thư viện lõi nnlib không được phụ thuộc tầng ứng dụng digitapp
        if _matches_prefix(module_name, "nnlib") and _matches_prefix(
            target, "digitapp"
        ):
            violations.append(f"{module_name} (nnlib) không được import '{target}'")

        # 4. nnlib.layers không được phụ thuộc nnlib.optim hoặc nnlib.training
        if _matches_prefix(module_name, "nnlib.layers") and (
            _matches_prefix(target, "nnlib.optim")
            or _matches_prefix(target, "nnlib.training")
        ):
            violations.append(f"{module_name} không được import '{target}'")

        # 5. Các module lõi không được import trực tiếp tầng hạ tầng (nnlib.io, config)
        if any(_matches_prefix(module_name, core) for core in CORE_PACKAGES) and any(
            _matches_prefix(target, infra) for infra in INFRA_PACKAGES
        ):
            violations.append(
                f"{module_name} (tầng lõi) không được phụ thuộc hạ tầng '{target}'"
            )

    return violations


def test_i2_four_layer_architecture_dependencies() -> None:
    """I2: Toàn bộ mã nguồn trong src/ tuân thủ nghiêm ngặt chiều phụ thuộc 4 tầng."""
    src_root = get_project_root() / "src"
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files, "Không tìm thấy tệp Python nào trong src/."

    all_violations: list[str] = []
    for py_file in py_files:
        mod_name, pkg_name = _module_from_path(src_root, py_file)
        source = py_file.read_text(encoding="utf-8")
        all_violations.extend(check_source_violations(mod_name, pkg_name, source))

    assert not all_violations, "Phát hiện vi phạm kiến trúc:\n" + "\n".join(
        all_violations
    )


def test_i2_architecture_checker_catches_forbidden_imports() -> None:
    """Đảm bảo bộ quét I2 phát hiện đúng các kiểu vi phạm (kể cả import tương đối)."""
    # Hợp lệ: GUI import controller
    assert (
        check_source_violations(
            "digitapp.gui.app",
            "digitapp.gui",
            "from digitapp import controllers\nfrom digitapp.gui import helper\n",
        )
        == []
    )

    # Vi phạm 1: GUI/CLI import thẳng nnlib hoặc config
    assert check_source_violations(
        "digitapp.gui.app",
        "digitapp.gui",
        "from digitapp.config import AppConfig\n",
    )
    assert check_source_violations(
        "digitapp.cli.main",
        "digitapp.cli",
        "from nnlib.layers import Dense\n",
    )

    # Vi phạm 2: nnlib import digitapp
    assert check_source_violations(
        "nnlib.models.builder",
        "nnlib.models",
        "from digitapp.exceptions import AppError\n",
    )

    # Vi phạm 3: nnlib.layers import nnlib.optim / nnlib.training
    assert check_source_violations(
        "nnlib.layers.dense",
        "nnlib.layers",
        "from nnlib.optim import SGD\n",
    )
    assert check_source_violations(
        "nnlib.layers.sequential",
        "nnlib.layers",
        "from ..training import Trainer\n",
    )

    # Vi phạm 4: Tầng lõi nnlib.models import hạ tầng nnlib.io (kể cả relative)
    assert check_source_violations(
        "nnlib.models.builder",
        "nnlib.models",
        "from ..io import NpzModelRepository\n",
    )

    # Vi phạm 5: Controller gọi ngược lên GUI
    assert check_source_violations(
        "digitapp.controllers.model_controller",
        "digitapp.controllers",
        "from digitapp.gui import app\n",
    )
