"""Tạo fixture tests/fixtures/mnist_tiny.npz (200 ảnh, 20 ảnh/lớp) từ MNIST IDX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Cho phép chạy trực tiếp `python scripts/make_mnist_tiny.py` không cần PYTHONPATH
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from digitapp.data.dataset import MnistDataset  # noqa: E402


def _resolve_idx_pair(raw_dir: Path) -> tuple[Path, Path]:
    """Tìm cặp tệp ảnh/nhãn MNIST (ưu tiên tập test t10k, hỗ trợ cả .gz)."""
    candidates = (
        ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
        ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
        ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    )
    for img_name, lbl_name in candidates:
        img_path = raw_dir / img_name
        lbl_path = raw_dir / lbl_name
        if img_path.is_file() and lbl_path.is_file():
            return img_path, lbl_path

    raise FileNotFoundError(
        f"Không tìm thấy dữ liệu MNIST IDX trong '{raw_dir}'. "
        "Hãy chạy `python scripts/download_mnist.py` trước."
    )


def create_mnist_tiny(
    raw_dir: Path,
    output_path: Path,
    *,
    per_class: int = 20,
    seed: int = 42,
) -> Path:
    """Trích đều per_class mẫu cho mỗi chữ số 0..9 và lưu nén dạng .npz."""
    if isinstance(per_class, bool) or per_class <= 0:
        raise ValueError(f"per_class phải là số nguyên dương, nhận {per_class!r}.")

    img_path, lbl_path = _resolve_idx_pair(raw_dir)
    dataset = MnistDataset.from_idx(img_path, lbl_path)

    rng = np.random.default_rng(seed)
    selected_indices: list[np.ndarray] = []
    for digit in range(10):
        digit_indices = np.flatnonzero(dataset.labels == digit)
        if len(digit_indices) < per_class:
            raise ValueError(
                f"Chữ số {digit} chỉ có {len(digit_indices)} mẫu, "
                f"không đủ {per_class} mẫu."
            )
        chosen = rng.choice(digit_indices, size=per_class, replace=False)
        selected_indices.append(chosen)

    all_indices = np.concatenate(selected_indices)
    rng.shuffle(all_indices)

    images = dataset.images[all_indices].astype(np.float32, copy=True)
    labels = dataset.labels[all_indices].astype(np.int64, copy=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, images=images, labels=labels)
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return output_path


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh tạo tests/fixtures/mnist_tiny.npz."""
    parser = argparse.ArgumentParser(
        description="Tạo bộ dữ liệu mẫu cân bằng 200 ảnh tests/fixtures/mnist_tiny.npz."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "raw",
        help="Thư mục chứa tệp MNIST IDX gốc (mặc định: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_PROJECT_ROOT / "tests" / "fixtures" / "mnist_tiny.npz",
        help="Đường dẫn tệp .npz đầu ra (mặc định: tests/fixtures/mnist_tiny.npz).",
    )
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        saved = create_mnist_tiny(
            args.raw_dir,
            args.output,
            per_class=args.per_class,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[LỖI]: {exc}", file=sys.stderr)
        return 1

    print(
        f"Đã tạo thành công {saved} ({args.per_class * 10} ảnh, "
        f"{args.per_class} ảnh/lớp)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
