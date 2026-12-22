"""
Main orchestration pipeline for the EcoPulse AI Genuine Waste Image Classifier.
"""

from pathlib import Path
from typing import Any

from classifier.gemini_client import GeminiAPIError, GeminiClient
from classifier.image_quality import ImageQualityResult, check_image_quality
from classifier.prompts import get_waste_classification_prompt
from classifier.schemas import (
    ClassificationOutcome,
    Decision,
    QualityStatus,
    ResponseValidationError,
    WasteClassificationResult,
    parse_and_validate_response,
)

# Reusable default client instance (initialized lazily on first call)
_default_classifier: "WasteImageClassifier | None" = None


class WasteImageClassifier:
    """
    Reusable waste image classifier combining local image quality checks,
    Gemini Vision inference, and strict Pydantic schema validation.
    """

    def __init__(self, gemini_client: GeminiClient | None = None):
        self.gemini_client = gemini_client or GeminiClient()
        self.prompt = get_waste_classification_prompt()

    def _build_quality_failure_response(
        self, quality_result: ImageQualityResult
    ) -> dict[str, Any]:
        """Converts a failed local quality check into the standard UNCERTAIN JSON response."""
        try:
            status_enum = QualityStatus(quality_result.quality_status)
        except ValueError:
            status_enum = QualityStatus.AMBIGUOUS

        result = WasteClassificationResult(
            classification=ClassificationOutcome.UNCERTAIN,
            confidence=0.0,
            waste_type=None,
            visual_evidence="Waste could not be verified due to image quality or file issues.",
            quality_status=status_enum,
            reason=quality_result.reason,
            decision=Decision.RESUBMISSION_REQUIRED,
        )
        return result.to_dict()

    def classify(self, image_path: str | Path) -> dict[str, Any]:
        """
        Classifies a single image file and returns a validated dictionary.

        Args:
            image_path: Path to the image file on disk.

        Returns:
            Dictionary matching the standard 7-key EcoPulse AI classification schema.
        """
        # 1. Run fast local image quality checks before calling Gemini
        quality_result = check_image_quality(image_path)
        if not quality_result.is_valid:
            return self._build_quality_failure_response(quality_result)

        # 2. Send clear image to Gemini Vision
        raw_response = self.gemini_client.classify_image(
            image_path=image_path,
            prompt=self.prompt,
        )

        # 3. Parse and validate Gemini's JSON output with Pydantic
        validated_result = parse_and_validate_response(raw_response)
        return validated_result.to_dict()


def classify_waste_image(image_path: str | Path) -> dict[str, Any]:
    """
    Public module entry point for EcoPulse AI backend integration.

    Args:
        image_path: Path to an image file on disk.

    Returns:
        Validated JSON-serializable dict with keys:
        classification, confidence, waste_type, visual_evidence,
        quality_status, reason, decision.

    Raises:
        GeminiConfigurationError: If GEMINI_API_KEY is missing/invalid.
        GeminiAPIError: If the Gemini API call fails.
        ResponseValidationError: If Gemini returns malformed JSON.
    """
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = WasteImageClassifier()
    return _default_classifier.classify(image_path)