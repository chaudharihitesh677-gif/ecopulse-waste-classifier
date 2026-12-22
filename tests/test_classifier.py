"""
Automated unit tests for the EcoPulse AI Genuine Waste Image Classifier.
Runs offline using synthetic images and a mock Gemini client.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from classifier.image_classifier import WasteImageClassifier
from classifier.image_quality import check_image_quality
from classifier.schemas import (
    ClassificationOutcome,
    Decision,
    ResponseValidationError,
    parse_and_validate_response,
)


class MockGeminiClient:
    """Fake Gemini client for deterministic, offline unit testing."""

    def __init__(self, raw_response: str):
        self.raw_response = raw_response
        self.call_count = 0

    def classify_image(self, image_path, prompt) -> str:
        self.call_count += 1
        return self.raw_response


def _create_sharp_image(path: Path) -> Path:
    img = np.zeros((400, 400, 3), dtype=np.uint8) + 120
    cv2.rectangle(img, (50, 50), (350, 350), (255, 255, 255), 4)
    cv2.putText(img, "WASTE", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 5)
    cv2.imwrite(str(path), img)
    return path


def test_quality_check_rejects_missing_file():
    result = check_image_quality("non_existent_image_12345.jpg")
    assert result.is_valid is False
    assert result.quality_status == "INVALID_FILE"


def test_quality_check_rejects_dark_and_blurry_and_tiny(tmp_path: Path):
    sharp_path = _create_sharp_image(tmp_path / "sharp.jpg")
    assert check_image_quality(sharp_path).is_valid is True

    # Blurry
    sharp_img = cv2.imread(str(sharp_path))
    blur_path = tmp_path / "blur.jpg"
    cv2.imwrite(str(blur_path), cv2.GaussianBlur(sharp_img, (35, 35), 0))
    assert check_image_quality(blur_path).quality_status == "BLURRY"

    # Too dark
    dark_path = tmp_path / "dark.jpg"
    cv2.imwrite(str(dark_path), np.zeros((400, 400, 3), dtype=np.uint8) + 10)
    assert check_image_quality(dark_path).quality_status == "TOO_DARK"

    # Low resolution
    tiny_path = tmp_path / "tiny.jpg"
    cv2.imwrite(str(tiny_path), np.zeros((100, 100, 3), dtype=np.uint8) + 120)
    assert check_image_quality(tiny_path).quality_status == "LOW_RESOLUTION"


def test_schema_guardrail_downgrades_blurry_genuine_waste():
    raw = json.dumps(
        {
            "classification": "GENUINE_WASTE",
            "confidence": 0.90,
            "waste_type": "PLASTIC_WASTE",
            "visual_evidence": "Blurry plastic-like shapes",
            "quality_status": "BLURRY",
            "reason": "Looks like plastic",
            "decision": "APPROVED_FOR_BACKEND_VERIFICATION",
        }
    )
    result = parse_and_validate_response(raw)
    assert result.classification == ClassificationOutcome.UNCERTAIN
    assert result.waste_type is None
    assert result.decision == Decision.RESUBMISSION_REQUIRED


def test_schema_raises_on_invalid_json():
    with pytest.raises(ResponseValidationError):
        parse_and_validate_response("not json at all")


def test_classifier_skips_api_on_poor_quality_image(tmp_path: Path):
    dark_path = tmp_path / "dark.jpg"
    cv2.imwrite(str(dark_path), np.zeros((400, 400, 3), dtype=np.uint8) + 5)

    mock_client = MockGeminiClient(raw_response="{}")
    classifier = WasteImageClassifier(gemini_client=mock_client)
    output = classifier.classify(dark_path)

    assert mock_client.call_count == 0
    assert output["classification"] == "UNCERTAIN"
    assert output["decision"] == "RESUBMISSION_REQUIRED"
    assert output["quality_status"] == "TOO_DARK"


def test_classifier_returns_genuine_waste_from_mock(tmp_path: Path):
    sharp_path = _create_sharp_image(tmp_path / "waste.jpg")
    mock_json = json.dumps(
        {
            "classification": "GENUINE_WASTE",
            "confidence": 0.93,
            "waste_type": "PLASTIC_WASTE",
            "visual_evidence": "Visible discarded plastic bottles and wrappers",
            "quality_status": "CLEAR",
            "reason": "Clearly visible discarded plastic waste",
            "decision": "APPROVED_FOR_BACKEND_VERIFICATION",
        }
    )
    mock_client = MockGeminiClient(raw_response=mock_json)
    classifier = WasteImageClassifier(gemini_client=mock_client)
    output = classifier.classify(sharp_path)

    assert mock_client.call_count == 1
    assert output["classification"] == "GENUINE_WASTE"
    assert output["waste_type"] == "PLASTIC_WASTE"
    assert output["decision"] == "APPROVED_FOR_BACKEND_VERIFICATION"