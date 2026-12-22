"""
Local image quality validation module.
Runs before Gemini Vision API calls to catch invalid, corrupted,
low-resolution, too dark/bright, or blurry images.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Supported image formats verified by Pillow
SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "BMP", "TIFF"}

# Configurable quality thresholds
MIN_WIDTH = 224
MIN_HEIGHT = 224
MIN_BRIGHTNESS = 35.0    # Below this = too dark (0 is pure black)
MAX_BRIGHTNESS = 240.0   # Above this = overexposed / washed out (255 is pure white)
MIN_BLUR_SCORE = 50.0    # Below this = too blurry (Laplacian variance)
ANALYSIS_WIDTH = 640     # Standard width used so blur scores stay consistent across cameras


@dataclass
class ImageQualityResult:
    """Structured result returned by the local image quality checker."""

    is_valid: bool
    quality_status: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


def check_image_quality(image_path: str | Path) -> ImageQualityResult:
    """
    Validates an image file for integrity, format, resolution, brightness, and blur.

    Args:
        image_path: Path to the image file on disk.

    Returns:
        ImageQualityResult with is_valid=True if the image is ready for Gemini,
        or is_valid=False with a specific quality_status and reason.
    """
    path = Path(image_path)

    # 1. Check file existence and non-empty size
    if not path.exists() or not path.is_file():
        return ImageQualityResult(
            is_valid=False,
            quality_status="INVALID_FILE",
            reason=f"Image file not found: {path}",
        )

    file_size = path.stat().st_size
    if file_size == 0:
        return ImageQualityResult(
            is_valid=False,
            quality_status="INVALID_FILE",
            reason="Image file is empty (0 bytes).",
            metrics={"file_size_bytes": 0},
        )

    # 2. Check for corrupted or unsupported image formats using Pillow
    try:
        with Image.open(path) as img:
            img_format = (img.format or "").upper()
            img.verify()  # Checks for file corruption without decoding all pixels
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        return ImageQualityResult(
            is_valid=False,
            quality_status="CORRUPTED",
            reason=f"Image file is corrupted or unsupported: {exc}",
            metrics={"file_size_bytes": file_size},
        )

    if img_format not in SUPPORTED_FORMATS:
        return ImageQualityResult(
            is_valid=False,
            quality_status="UNSUPPORTED_FORMAT",
            reason=f"Unsupported image format '{img_format}'. Supported: {sorted(SUPPORTED_FORMATS)}",
            metrics={"file_size_bytes": file_size, "format": img_format},
        )

    # Re-open image after verify() to read pixel data safely
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)  # Respect phone camera rotation
            rgb_image = img.convert("RGB")
            width, height = rgb_image.size
            np_image = np.array(rgb_image)
    except Exception as exc:
        return ImageQualityResult(
            is_valid=False,
            quality_status="CORRUPTED",
            reason=f"Failed to decode image pixels: {exc}",
            metrics={"file_size_bytes": file_size, "format": img_format},
        )

    metrics: dict[str, Any] = {
        "file_size_bytes": file_size,
        "format": img_format,
        "width": width,
        "height": height,
    }

    # 3. Check image resolution
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        return ImageQualityResult(
            is_valid=False,
            quality_status="LOW_RESOLUTION",
            reason=(
                f"Image resolution ({width}x{height}) is too low. "
                f"Minimum required is {MIN_WIDTH}x{MIN_HEIGHT}."
            ),
            metrics=metrics,
        )

    # Convert to grayscale for brightness and blur analysis
    gray = cv2.cvtColor(np_image, cv2.COLOR_RGB2GRAY)

    # 4. Check brightness and darkness
    mean_brightness = float(np.mean(gray))
    metrics["brightness"] = round(mean_brightness, 2)

    if mean_brightness < MIN_BRIGHTNESS:
        return ImageQualityResult(
            is_valid=False,
            quality_status="TOO_DARK",
            reason="Image is too dark to clearly inspect for waste.",
            metrics=metrics,
        )

    if mean_brightness > MAX_BRIGHTNESS:
        return ImageQualityResult(
            is_valid=False,
            quality_status="TOO_BRIGHT",
            reason="Image is overexposed or too bright to clearly inspect for waste.",
            metrics=metrics,
        )

    # 5. Check blur using Laplacian variance on a normalized width
    if width > ANALYSIS_WIDTH:
        scale = ANALYSIS_WIDTH / width
        resized_gray = cv2.resize(
            gray,
            (ANALYSIS_WIDTH, max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized_gray = gray

    blur_score = float(cv2.Laplacian(resized_gray, cv2.CV_64F).var())
    metrics["blur_score"] = round(blur_score, 2)

    if blur_score < MIN_BLUR_SCORE:
        return ImageQualityResult(
            is_valid=False,
            quality_status="BLURRY",
            reason="Image is too blurry. Please capture a sharper photo.",
            metrics=metrics,
        )

    # All local quality checks passed
    return ImageQualityResult(
        is_valid=True,
        quality_status="CLEAR",
        reason="Image passed all local quality checks.",
        metrics=metrics,
    )