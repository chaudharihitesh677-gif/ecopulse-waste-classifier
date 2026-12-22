"""
EcoPulse AI - Genuine Waste Image Classifier Module.
"""

from classifier.gemini_client import GeminiAPIError, GeminiClient, GeminiConfigurationError
from classifier.image_classifier import WasteImageClassifier, classify_waste_image
from classifier.image_quality import ImageQualityResult, check_image_quality
from classifier.schemas import (
    ClassificationOutcome,
    Decision,
    QualityStatus,
    ResponseValidationError,
    WasteClassificationResult,
    WasteType,
)

__version__ = "0.1.0"

__all__ = [
    "classify_waste_image",
    "WasteImageClassifier",
    "GeminiClient",
    "GeminiAPIError",
    "GeminiConfigurationError",
    "ResponseValidationError",
    "check_image_quality",
    "ImageQualityResult",
    "WasteClassificationResult",
    "ClassificationOutcome",
    "WasteType",
    "QualityStatus",
    "Decision",
]