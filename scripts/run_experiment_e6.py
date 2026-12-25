"""Thực nghiệm E6: đánh giá mô hình trên ảnh vẽ tay có/không dịch tâm khối lượng."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Cho phép chạy trực tiếp `python scripts/run_experiment_e6.py` không cần PYTHONPATH
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from digitapp.data.preprocessor import DigitPreprocessor  # noqa: E402
from digitapp.metrics import ConfusionMatrix, accuracy  # noqa: E402
from digitapp.predictor import Predictor  # noqa: E402
from nnlib.exceptions import InvalidConfigError, NNError  # noqa: E402
from nnlib.io import NpzModelRepository  # noqa: E402
from nnlib.models.repository import IModelRepository  # noqa: E402

_SAMPLE_FILENAME_RE = re.compile(r"^([0-9])_([A-Za-z0-9_-]+)_(\d+)\.png$")


@dataclass(frozen=True)
class DrawnSample:
    """Thông tin một mẫu ảnh chữ số vẽ tay hợp lệ."""

    path: Path
    label: int
    author: str
    sample_index: int


@dataclass
class ModeEvaluation:
    """Kết quả đánh giá trên một chế độ tiền xử lý của thực nghiệm E6."""

    mode_name: str
    center_by_mass: bool
    total: int
    correct: int
    accuracy: float
    confident_count: int
    confident_rate: float
    confident_accuracy: float
    per_author: dict[str, dict[str, float | int]]
    per_digit_recall: dict[str, float]
    confusion_matrix: list[list[int]]
    top_confusions: list[dict[str, int]]
    misclassified: list[dict[str, Any]]
    confusion_table: str


def parse_sample_filename(file_path: Path) -> DrawnSample | None:
    """Phân tích tên tệp ảnh vẽ tay dạng ``<digit>_<author>_<idx>.png``."""
    if not file_path.is_file():
        return None
    match = _SAMPLE_FILENAME_RE.match(file_path.name)
    if match is None:
        return None
    return DrawnSample(
        path=file_path,
        label=int(match.group(1)),
        author=match.group(2).lower(),
        sample_index=int(match.group(3)),
    )


def discover_drawn_samples(input_dir: Path) -> list[DrawnSample]:
    """Quét và sắp xếp ổn định các tệp ảnh vẽ tay hợp lệ trong ``input_dir``."""
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục chứa ảnh vẽ tay: '{input_dir}'."
        )

    samples: list[DrawnSample] = []
    for entry in input_dir.iterdir():
        parsed = parse_sample_filename(entry)
        if parsed is not None:
            samples.append(parsed)

    if not samples:
        raise ValueError(
            "Không tìm thấy tệp ảnh dạng '<digit>_<author>_<idx>.png' "
            f"trong '{input_dir}'."
        )

    samples.sort(key=lambda s: (s.label, s.author, s.sample_index, s.path.name))
    return samples


def extract_top_confusions(
    matrix: np.ndarray,
    top_k: int = 10,
) -> list[dict[str, int]]:
    """Trích xuất top cặp nhãn thật/dự đoán bị nhầm nhiều nhất ngoài đường chéo."""
    if top_k <= 0:
        raise ValueError(f"top_k phải là số nguyên dương, nhận được: {top_k!r}.")

    pairs: list[dict[str, int]] = []
    rows, cols = matrix.shape
    for true_cls in range(rows):
        for pred_cls in range(cols):
            if true_cls == pred_cls:
                continue
            count = int(matrix[true_cls, pred_cls])
            if count > 0:
                pairs.append(
                    {
                        "true": true_cls,
                        "pred": pred_cls,
                        "count": count,
                    }
                )
    pairs.sort(key=lambda item: (-item["count"], item["true"], item["pred"]))
    return pairs[:top_k]


def _normalize_model_label(model_path: str | Path) -> str:
    """Chuẩn hóa nhãn đường dẫn mô hình thành dạng tương đối gọn nếu nằm trong dự án."""
    path_obj = Path(model_path)
    if not path_obj.is_absolute():
        return path_obj.as_posix()
    try:
        return path_obj.resolve().relative_to(_PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path_obj.name


def evaluate_mode(
    samples: Sequence[DrawnSample],
    predictor: Predictor,
    preprocessor: DigitPreprocessor,
    *,
    center_by_mass: bool,
    auto_invert: bool = False,
) -> ModeEvaluation:
    """Đánh giá tập ảnh vẽ tay trên một chế độ dịch tâm khối lượng cụ thể."""
    if not samples:
        raise ValueError("Danh sách mẫu đánh giá không được rỗng.")

    y_true: list[int] = []
    y_pred: list[int] = []
    author_totals: Counter[str] = Counter()
    author_correct: Counter[str] = Counter()
    confident_count = 0
    confident_correct = 0
    misclassified: list[dict[str, Any]] = []

    for sample in samples:
        with Image.open(sample.path) as img:
            vector = preprocessor.process(
                img,
                center_by_mass=center_by_mass,
                auto_invert=auto_invert,
            )
        prediction = predictor.predict(vector)

        is_correct = prediction.digit == sample.label
        y_true.append(sample.label)
        y_pred.append(prediction.digit)
        author_totals[sample.author] += 1
        if is_correct:
            author_correct[sample.author] += 1

        if prediction.is_confident:
            confident_count += 1
            if is_correct:
                confident_correct += 1

        if not is_correct:
            misclassified.append(
                {
                    "file": sample.path.name,
                    "author": sample.author,
                    "true": sample.label,
                    "pred": prediction.digit,
                    "confidence": round(float(prediction.confidence), 6),
                    "is_confident": bool(prediction.is_confident),
                }
            )

    total = len(samples)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    overall_acc = accuracy(y_true, y_pred)
    cm = ConfusionMatrix.from_predictions(y_true, y_pred, num_classes=10)
    recalls = cm.per_class_recall()

    per_author: dict[str, dict[str, float | int]] = {}
    for author in sorted(author_totals):
        a_total = author_totals[author]
        a_correct = author_correct[author]
        per_author[author] = {
            "total": a_total,
            "correct": a_correct,
            "accuracy": round(a_correct / a_total, 6),
        }

    per_digit_recall = {str(d): round(float(recalls[d]), 6) for d in range(10)}
    confident_rate = confident_count / total
    confident_acc = (
        (confident_correct / confident_count) if confident_count > 0 else 0.0
    )
    mode_name = "with_center_of_mass" if center_by_mass else "without_center_of_mass"

    return ModeEvaluation(
        mode_name=mode_name,
        center_by_mass=center_by_mass,
        total=total,
        correct=correct,
        accuracy=round(float(overall_acc), 6),
        confident_count=confident_count,
        confident_rate=round(float(confident_rate), 6),
        confident_accuracy=round(float(confident_acc), 6),
        per_author=per_author,
        per_digit_recall=per_digit_recall,
        confusion_matrix=cm.matrix.tolist(),
        top_confusions=extract_top_confusions(cm.matrix),
        misclassified=misclassified,
        confusion_table=cm.format_table(),
    )


def run_e6_experiment(
    model_path: str | Path,
    input_dir: Path,
    *,
    threshold: float = 0.6,
    auto_invert: bool = False,
    repository: IModelRepository | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ thực nghiệm E6 so sánh có và không dịch tâm khối lượng."""
    samples = discover_drawn_samples(input_dir)
    repo = repository if repository is not None else NpzModelRepository()
    predictor = Predictor.from_repository(repo, model_path, threshold=threshold)
    preprocessor = DigitPreprocessor()

    with_com = evaluate_mode(
        samples,
        predictor,
        preprocessor,
        center_by_mass=True,
        auto_invert=auto_invert,
    )
    without_com = evaluate_mode(
        samples,
        predictor,
        preprocessor,
        center_by_mass=False,
        auto_invert=auto_invert,
    )

    authors_count = dict(sorted(Counter(sample.author for sample in samples).items()))
    return {
        "experiment": "E6",
        "model_path": _normalize_model_label(model_path),
        "threshold": float(predictor.threshold),
        "auto_invert": bool(auto_invert),
        "total_samples": len(samples),
        "authors_count": authors_count,
        "with_center_of_mass": asdict(with_com),
        "without_center_of_mass": asdict(without_com),
        "accuracy_delta": round(with_com.accuracy - without_com.accuracy, 6),
    }


def _format_confusion_list(pairs: list[dict[str, int]]) -> list[str]:
    """Định dạng danh sách cặp nhầm lẫn thành các dòng Markdown."""
    if not pairs:
        return ["- Không có cặp chữ số bị nhầm nào."]
    lines = ["| Nhãn thật | Dự đoán nhầm | Số lần |", "| ---: | ---: | ---: |"]
    for item in pairs:
        lines.append(f"| {item['true']} | {item['pred']} | {item['count']} |")
    return lines


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Tạo nội dung báo cáo Markdown tiếng Việt cho thực nghiệm E6."""
    with_com = report["with_center_of_mass"]
    without_com = report["without_center_of_mass"]
    delta_pct = float(report["accuracy_delta"]) * 100.0
    authors_summary = ", ".join(
        f"{author}: {count}" for author, count in report["authors_count"].items()
    )

    lines = [
        "# Kết quả thực nghiệm E6: Nhận diện bộ ảnh chữ số vẽ tay",
        "",
        f"- **Mô hình đánh giá:** `{report['model_path']}`",
        f"- **Tổng số ảnh:** {report['total_samples']} ({authors_summary})",
        f"- **Ngưỡng tin cậy (Rule R11):** {report['threshold']:.2f}",
        "",
        "## 1. So sánh có và không dịch về tâm khối lượng (Rule R10)",
        "",
        (
            "| Chế độ tiền xử lý | Tổng mẫu | Số đúng | Accuracy "
            "| Tỷ lệ tự tin (>= ngưỡng) | Accuracy khi tự tin |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Có dịch tâm khối lượng (`center_by_mass=True`) | "
            f"{with_com['total']} | {with_com['correct']} | "
            f"{with_com['accuracy'] * 100:.2f}% | "
            f"{with_com['confident_rate'] * 100:.2f}% "
            f"({with_com['confident_count']}/{with_com['total']}) | "
            f"{with_com['confident_accuracy'] * 100:.2f}% |"
        ),
        (
            f"| Không dịch tâm khối lượng (`center_by_mass=False`) | "
            f"{without_com['total']} | {without_com['correct']} | "
            f"{without_com['accuracy'] * 100:.2f}% | "
            f"{without_com['confident_rate'] * 100:.2f}% "
            f"({without_com['confident_count']}/{without_com['total']}) | "
            f"{without_com['confident_accuracy'] * 100:.2f}% |"
        ),
        "",
        f"- **Chênh lệch độ chính xác (Có − Không dịch tâm):** `{delta_pct:+.2f}%`",
        "",
        "## 2. Kết quả theo từng tác giả",
        "",
        (
            "| Tác giả | Số ảnh | Đúng (Có dịch tâm) | Accuracy (Có) "
            "| Đúng (Không dịch tâm) | Accuracy (Không) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for author in sorted(report["authors_count"]):
        a_with = with_com["per_author"][author]
        a_without = without_com["per_author"][author]
        lines.append(
            f"| `{author}` | {a_with['total']} | "
            f"{a_with['correct']} | {a_with['accuracy'] * 100:.2f}% | "
            f"{a_without['correct']} | {a_without['accuracy'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Recall theo từng chữ số (0–9)",
            "",
            "| Chữ số | Recall (Có dịch tâm) | Recall (Không dịch tâm) |",
            "| ---: | ---: | ---: |",
        ]
    )
    for digit in range(10):
        key = str(digit)
        lines.append(
            f"| {digit} | {with_com['per_digit_recall'][key] * 100:.2f}% | "
            f"{without_com['per_digit_recall'][key] * 100:.2f}% |"
        )

    lines.extend(["", "## 4. Các cặp chữ số hay nhầm", ""])
    lines.append("### 4.1. Khi có dịch tâm khối lượng")
    lines.append("")
    lines.extend(_format_confusion_list(with_com["top_confusions"]))
    lines.append("")
    lines.append("### 4.2. Khi không dịch tâm khối lượng")
    lines.append("")
    lines.extend(_format_confusion_list(without_com["top_confusions"]))

    lines.extend(
        [
            "",
            "## 5. Ma trận nhầm lẫn (Có dịch tâm khối lượng)",
            "",
            "```text",
            with_com["confusion_table"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def save_e6_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Lưu kết quả thực nghiệm E6 ra tệp JSON và bản tóm tắt Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "e6_drawn_digits_results.json"
    md_path = output_dir / "e6_drawn_digits_summary.md"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_summary(report), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh chạy thực nghiệm E6 trên bộ ảnh vẽ tay."""
    parser = argparse.ArgumentParser(
        description="Chạy thực nghiệm E6 đánh giá mô hình trên bộ ảnh chữ số vẽ tay."
    )
    parser.add_argument(
        "--model",
        default="models/mnist_mlp",
        help="Đường dẫn tới cặp mô hình .json/.npz (mặc định: models/mnist_mlp).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=_PROJECT_ROOT / "tests" / "fixtures" / "drawn_digits",
        help="Thư mục chứa ảnh vẽ tay (mặc định: tests/fixtures/drawn_digits).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "docs" / "report",
        help="Thư mục lưu báo cáo JSON/Markdown (mặc định: docs/report).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Ngưỡng tin cậy R11 trong [0.0, 1.0] (mặc định: 0.6).",
    )
    parser.add_argument(
        "--auto-invert",
        action="store_true",
        help="Tự động đảo cực màu nếu ảnh có nền sáng.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Chỉ in tóm tắt ra màn hình, không ghi tệp báo cáo.",
    )
    args = parser.parse_args(argv)

    model_arg = Path(args.model)
    resolved_model = (
        model_arg if model_arg.is_absolute() else (_PROJECT_ROOT / model_arg)
    )
    input_dir = (
        args.input_dir
        if args.input_dir.is_absolute()
        else (_PROJECT_ROOT / args.input_dir)
    )
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else (_PROJECT_ROOT / args.output_dir)
    )

    try:
        report = run_e6_experiment(
            resolved_model,
            input_dir,
            threshold=args.threshold,
            auto_invert=args.auto_invert,
        )
        if not args.no_save:
            json_path, md_path = save_e6_report(report, output_dir)
            print(f"Đã lưu kết quả E6: {json_path}")
            print(f"Đã lưu tóm tắt E6: {md_path}")
        print(render_markdown_summary(report))
        return 0
    except (NNError, FileNotFoundError, ValueError, OSError, InvalidConfigError) as exc:
        print(f"[LỖI]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
