"""Tiền xử lý ảnh chữ số vẽ tay về định dạng vector 784 chuẩn MNIST (Rule R10)."""

from __future__ import annotations

import logging
import math
import numbers

import numpy as np
from PIL import Image

from digitapp.data.transforms import ITransform
from digitapp.exceptions import DataFormatError, EmptyCanvasError
from nnlib.exceptions import InvalidConfigError

logger = logging.getLogger(__name__)


def _validate_positive_int(value: object, name: str) -> int:
    """Kiểm tra tham số nguyên dương (loại trừ bool) và trả về int."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
        raise InvalidConfigError(
            f"Tham số {name} phải là số nguyên dương, nhận được: {value!r}."
        )
    return int(value)


class DigitPreprocessor(ITransform):
    """Chuẩn hóa ảnh vẽ tay về vector (1, 784) float32 chuẩn MNIST (Rule R10).

    Vai trò: Concrete Transform tiền xử lý dữ liệu đầu vào cho bộ dự đoán.

    Thuộc tính:
        _target_size (int): Cạnh ảnh đầu ra chuẩn hóa (mặc định 28 → 28×28 = 784).
        _box_size (int): Cạnh dài tối đa sau khi co vùng chữ số (mặc định 20).
        _empty_threshold (float): Ngưỡng tổng cường độ tối thiểu để nhận biết mực vẽ.
    """

    def __init__(
        self,
        target_size: numbers.Integral = 28,
        box_size: numbers.Integral = 20,
        empty_threshold: numbers.Real = 1e-6,
    ) -> None:
        """Khởi tạo DigitPreprocessor với kích thước đích và ngưỡng canvas trống."""
        # Rule R10
        validated_target = _validate_positive_int(target_size, "target_size")
        validated_box = _validate_positive_int(box_size, "box_size")
        if validated_box > validated_target:
            raise InvalidConfigError(
                f"box_size ({validated_box}) không được lớn hơn "
                f"target_size ({validated_target})."
            )
        if isinstance(empty_threshold, (bool, np.bool_)) or not isinstance(
            empty_threshold, numbers.Real
        ):
            raise InvalidConfigError(
                f"empty_threshold phải là số thực, nhận được: {empty_threshold!r}."
            )
        threshold_val = float(empty_threshold)
        if not math.isfinite(threshold_val) or threshold_val < 0.0:
            raise InvalidConfigError(
                "empty_threshold phải là số thực không âm hữu hạn, "
                f"nhận được: {empty_threshold!r}."
            )

        self._target_size: int = validated_target
        self._box_size: int = validated_box
        self._empty_threshold: float = threshold_val

    @property
    def target_size(self) -> int:
        """Trả về kích thước cạnh ảnh vuông sau chuẩn hóa."""
        return self._target_size

    @property
    def box_size(self) -> int:
        """Trả về kích thước cạnh dài sau khi co khung bao nét vẽ."""
        return self._box_size

    @property
    def empty_threshold(self) -> float:
        """Trả về ngưỡng tổng cường độ để phân biệt canvas trống."""
        return self._empty_threshold

    @staticmethod
    def _rgba_array_to_gray(rgba: np.ndarray) -> np.ndarray:
        """Chuyển mảng RGBA [0..255] sang thang xám bằng cách ghép nền tương phản."""
        rgb = rgba[..., :3]
        alpha = rgba[..., 3] / 255.0
        opaque_mask = alpha > 0.0
        if not np.any(opaque_mask):
            return np.zeros(rgba.shape[:2], dtype=np.float32)

        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        mean_ink_lum = float(np.mean(lum[opaque_mask]))
        bg_val = 255.0 if mean_ink_lum < 127.0 else 0.0
        composited = lum * alpha + bg_val * (1.0 - alpha)
        return composited.astype(np.float32)

    @classmethod
    def _to_grayscale_array(cls, image: Image.Image | np.ndarray) -> np.ndarray:
        """Chuyển đổi PIL Image hoặc NumPy ndarray thành mảng 2D float32 [0, 255]."""
        if isinstance(image, Image.Image):
            if image.width <= 0 or image.height <= 0:
                raise DataFormatError(f"Kích thước ảnh PIL không hợp lệ: {image.size}.")
            if image.mode in {"RGBA", "LA", "PA"}:
                rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
                return cls._rgba_array_to_gray(rgba)
            gray = image.convert("L")
            return np.asarray(gray, dtype=np.float32)

        if not isinstance(image, np.ndarray):
            raise DataFormatError(
                "Ảnh đầu vào phải là PIL.Image.Image hoặc numpy.ndarray, "
                f"nhận được: {type(image).__name__}."
            )

        if np.issubdtype(image.dtype, np.bool_) or not np.issubdtype(
            image.dtype, np.number
        ):
            raise DataFormatError(
                f"Mảng ảnh phải có kiểu dữ liệu số, nhận được: {image.dtype}."
            )

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            height, width = arr.shape
            gray_arr = arr
        elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
            height, width, channels = arr.shape
            if channels == 1:
                gray_arr = arr[..., 0]
            elif channels == 3:
                gray_arr = (
                    0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                ).astype(np.float32)
            else:
                if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                    raise DataFormatError(
                        "Mảng ảnh chứa giá trị âm hoặc không hữu hạn."
                    )
                if np.any(arr > 255.0):
                    raise DataFormatError("Giá trị điểm ảnh phải nằm trong [0, 255].")
                return cls._rgba_array_to_gray(arr)
        else:
            raise DataFormatError(
                "Mảng ảnh phải có dạng 2D (H, W) hoặc 3D (H, W, 1|3|4), "
                f"nhận được shape: {image.shape}."
            )

        if height <= 0 or width <= 0:
            raise DataFormatError(f"Kích thước ảnh phải > 0, nhận được: {arr.shape}.")
        if not np.all(np.isfinite(gray_arr)) or np.any(gray_arr < 0.0):
            raise DataFormatError("Mảng ảnh chứa giá trị âm hoặc không hữu hạn.")
        if np.any(gray_arr > 255.0):
            raise DataFormatError("Giá trị điểm ảnh phải nằm trong [0, 255].")
        return gray_arr

    @staticmethod
    def _maybe_invert(arr: np.ndarray) -> np.ndarray:
        """Đảo cực màu nếu viền ảnh có nền sáng (chữ tối trên nền trắng)."""
        if arr.shape[0] < 2 or arr.shape[1] < 2:
            border_mean = float(np.mean(arr))
        else:
            border_pixels = np.concatenate(
                [arr[0, :], arr[-1, :], arr[1:-1, 0], arr[1:-1, -1]]
            )
            border_mean = float(np.mean(border_pixels))
        if border_mean > 127.0:
            return np.clip(255.0 - arr, 0.0, 255.0).astype(np.float32)
        return arr

    @staticmethod
    def _shift_by_center_of_mass(
        canvas: np.ndarray,
        target_size: int,
    ) -> tuple[np.ndarray, int, int]:
        """Dịch ảnh theo tâm khối lượng về tâm target_size/2 mà không cắt mất nét."""
        total_mass = float(np.sum(canvas))
        if total_mass <= 0.0:
            return canvas, 0, 0

        rows, cols = np.indices((target_size, target_size), dtype=np.float64)
        cy = float(np.sum(rows * canvas) / total_mass)
        cx = float(np.sum(cols * canvas) / total_mass)

        desired_center = target_size / 2.0
        dy = int(round(desired_center - cy))
        dx = int(round(desired_center - cx))

        nz_rows, nz_cols = np.nonzero(canvas > 0.0)
        dy = max(-int(nz_rows.min()), min(target_size - 1 - int(nz_rows.max()), dy))
        dx = max(-int(nz_cols.min()), min(target_size - 1 - int(nz_cols.max()), dx))

        if dy == 0 and dx == 0:
            return canvas, 0, 0

        shifted = np.zeros_like(canvas)
        src_y0 = max(0, -dy)
        src_y1 = min(target_size, target_size - dy)
        dst_y0 = max(0, dy)
        dst_y1 = min(target_size, target_size + dy)

        src_x0 = max(0, -dx)
        src_x1 = min(target_size, target_size - dx)
        dst_x0 = max(0, dx)
        dst_x1 = min(target_size, target_size + dx)

        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas[src_y0:src_y1, src_x0:src_x1]
        return shifted, dy, dx

    def process_to_2d(
        self,
        image: Image.Image | np.ndarray,
        *,
        center_by_mass: bool = True,
        auto_invert: bool = False,
    ) -> np.ndarray:
        """Tiền xử lý ảnh vẽ tay thành ma trận 2D (target_size, target_size) [0, 1]."""
        # Rule R10
        arr = self._to_grayscale_array(image)
        if auto_invert:
            arr = self._maybe_invert(arr)

        # Rule R12
        total_intensity = float(np.sum(arr))
        if total_intensity <= self._empty_threshold or not np.any(arr > 0.0):
            raise EmptyCanvasError("Canvas trống, không có nét vẽ để tiền xử lý.")

        active_rows, active_cols = np.nonzero(arr > 0.0)
        y_min, y_max = int(active_rows.min()), int(active_rows.max()) + 1
        x_min, x_max = int(active_cols.min()), int(active_cols.max()) + 1
        cropped = arr[y_min:y_max, x_min:x_max]

        crop_h, crop_w = cropped.shape
        if crop_h >= crop_w:
            new_h = self._box_size
            new_w = max(1, int(round(crop_w * self._box_size / crop_h)))
        else:
            new_w = self._box_size
            new_h = max(1, int(round(crop_h * self._box_size / crop_w)))

        pil_crop = Image.fromarray(
            np.clip(np.rint(cropped), 0.0, 255.0).astype(np.uint8),
            mode="L",
        )
        resized = pil_crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
        resized_arr = np.asarray(resized, dtype=np.float32)

        canvas = np.zeros((self._target_size, self._target_size), dtype=np.float32)
        top = (self._target_size - new_h) // 2
        left = (self._target_size - new_w) // 2
        canvas[top : top + new_h, left : left + new_w] = resized_arr

        dy, dx = 0, 0
        if center_by_mass:
            canvas, dy, dx = self._shift_by_center_of_mass(canvas, self._target_size)

        normalized = np.clip(canvas / 255.0, 0.0, 1.0).astype(np.float32)
        logger.debug(
            "DigitPreprocessor(R10): bbox=(%d,%d), resized=(%d,%d), "
            "center_by_mass=%s, shift=(%d,%d).",
            crop_h,
            crop_w,
            new_h,
            new_w,
            center_by_mass,
            dy,
            dx,
        )
        return normalized

    def process(
        self,
        image: Image.Image | np.ndarray,
        *,
        center_by_mass: bool = True,
        auto_invert: bool = False,
    ) -> np.ndarray:
        """Tiền xử lý ảnh vẽ tay thành vector (1, target_size^2) kiểu float32."""
        # Rule R10
        img_2d = self.process_to_2d(
            image,
            center_by_mass=center_by_mass,
            auto_invert=auto_invert,
        )
        return img_2d.reshape(1, self._target_size * self._target_size)

    def __call__(self, x: Image.Image | np.ndarray) -> np.ndarray:
        """Thực hiện chuẩn hóa ITransform trên ảnh đầu vào."""
        return self.process(x)
