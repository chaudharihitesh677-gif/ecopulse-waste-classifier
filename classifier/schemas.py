"""
Pydantic schemas and strict validation rules for EcoPulse AI waste classification responses.
"""

import json
import re
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

# Minimum confidence required to accept a GENUINE_WASTE prediction
MIN_GENUINE_CONFIDENCE = 0.60


class ResponseValidationError(Exception):
    """Raised when a model response cannot be parsed or fails schema validation."""


class ClassificationOutcome(str, Enum):
    GENUINE_WASTE = "GENUINE_WASTE"
    NOT_WASTE = "NOT_WASTE"
    UNCERTAIN = "UNCERTAIN"


class WasteType(str, Enum):
    PLASTIC_WASTE = "PLASTIC_WASTE"
    WET_WASTE = "WET_WASTE"
    DRY_WASTE = "DRY_WASTE"
    MIXED_WASTE = "MIXED_WASTE"
    CONSTRUCTION_WASTE = "CONSTRUCTION_WASTE"
    GARBAGE_PILE = "GARBAGE_PILE"
    OVERFLOWING_DUSTBIN = "OVERFLOWING_DUSTBIN"
    OTHER_WASTE = "OTHER_WASTE"


class QualityStatus(str, Enum):
    CLEAR = "CLEAR"
    BLURRY = "BLURRY"
    TOO_DARK = "TOO_DARK"
    TOO_BRIGHT = "TOO_BRIGHT"
    LOW_RESOLUTION = "LOW_RESOLUTION"
    AMBIGUOUS = "AMBIGUOUS"
    CORRUPTED = "CORRUPTED"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    INVALID_FILE = "INVALID_FILE"


class Decision(str, Enum):
    APPROVED_FOR_BACKEND_VERIFICATION = "APPROVED_FOR_BACKEND_VERIFICATION"
    REJECTED = "REJECTED"
    RESUBMISSION_REQUIRED = "RESUBMISSION_REQUIRED"


class WasteClassificationResult(BaseModel):
    """Standard validated JSON response returned by the waste classifier."""

    classification: ClassificationOutcome
    confidence: float = Field(..., ge=0.0, le=1.0)
    waste_type: Optional[WasteType] = None
    visual_evidence: str = Field(..., min_length=1)
    quality_status: QualityStatus
    reason: str = Field(..., min_length=1)
    decision: Decision

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, value: float) -> float:
        return round(float(value), 2)

    @field_validator("visual_evidence", "reason")
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @model_validator(mode="after")
    def enforce_business_rules(self) -> "WasteClassificationResult":
        # Safety guardrail: never approve unclear or low-confidence images as genuine waste
        if self.classification == ClassificationOutcome.GENUINE_WASTE:
            if self.quality_status != QualityStatus.CLEAR or self.confidence < MIN_GENUINE_CONFIDENCE:
                self.classification = ClassificationOutcome.UNCERTAIN
                self.waste_type = None
                self.decision = Decision.RESUBMISSION_REQUIRED
                if self.quality_status != QualityStatus.CLEAR:
                    self.reason = "Image quality is insufficient to confirm genuine waste; resubmission required."
                else:
                    self.reason = "Confidence is too low to confirm genuine waste; resubmission required."
                return self

            # Ensure GENUINE_WASTE always has a waste_type and approved decision
            if self.waste_type is None:
                self.waste_type = WasteType.OTHER_WASTE
            self.decision = Decision.APPROVED_FOR_BACKEND_VERIFICATION

        elif self.classification == ClassificationOutcome.NOT_WASTE:
            self.waste_type = None
            self.decision = Decision.REJECTED

        elif self.classification == ClassificationOutcome.UNCERTAIN:
            self.waste_type = None
            self.decision = Decision.RESUBMISSION_REQUIRED

        return self

    def to_dict(self) -> dict[str, Any]:
        """Returns a clean, JSON-serializable Python dictionary."""
        return self.model_dump(mode="json")


def _extract_json_string(raw_text: str) -> str:
    """Strips markdown code fences and isolates the JSON object from raw model text."""
    text = raw_text.strip()

    # Remove ```json ... ``` or ``` ... ``` wrappers if present
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        return fenced_match.group(1).strip()

    # Fallback: extract content between the first '{' and last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()

    return text


def parse_and_validate_response(raw_text: str) -> WasteClassificationResult:
    """
    Parses raw text returned by Gemini and validates it against WasteClassificationResult.

    Raises:
        ResponseValidationError: If JSON parsing or Pydantic validation fails.
    """
    if not raw_text or not raw_text.strip():
        raise ResponseValidationError("Model returned an empty response.")

    json_str = _extract_json_string(raw_text)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ResponseValidationError(f"Invalid JSON from model: {exc}") from exc

    if not isinstance(data, dict):
        raise ResponseValidationError("Expected a JSON object from model.")

    # Normalize enum string fields safely (trim whitespace & uppercase)
    for key in ("classification", "waste_type", "quality_status", "decision"):
        val = data.get(key)
        if isinstance(val, str):
            normalized = val.strip().upper()
            data[key] = None if normalized in ("", "NULL", "NONE") else normalized

    try:
        return WasteClassificationResult(**data)
    except ValidationError as exc:
        raise ResponseValidationError(f"Schema validation failed: {exc}") from exc