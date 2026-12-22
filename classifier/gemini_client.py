"""
Gemini API client wrapper using the official Google Gen AI SDK.
Includes image resizing optimization, request timeouts, automatic retries
for transient errors/rate limits, and structured logging.
"""

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, ImageOps

# Load environment variables from .env file in the project root
load_dotenv()

logger = logging.getLogger(__name__)

# Optimization & resilience defaults
MAX_UPLOAD_DIMENSION = 1024        # Resize largest side to <= 1024px before upload
DEFAULT_TIMEOUT_MS = 30_000        # 30-second HTTP timeout (in milliseconds)
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 2.0     # Exponential backoff: 2s, 4s, 8s
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
TRANSIENT_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "temporarily unavailable",
)


class GeminiConfigurationError(Exception):
    """Raised when required Gemini API configuration is missing or invalid."""


class GeminiAPIError(Exception):
    """Raised when a Gemini API request fails after retries."""


class GeminiClient:
    """Production-ready wrapper around the official Google Gen AI SDK client."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.timeout_ms = timeout_ms
        self.max_retries = max_retries

        if not self.api_key or self.api_key.strip() in (
            "",
            "your_gemini_api_key_here",
            "your_actual_api_key_here",
        ):
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Please set your real API key in the .env file."
            )

        # Initialize the official Google Gen AI client with an explicit HTTP timeout
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )

    @staticmethod
    def _prepare_image(image_path: str | Path) -> Image.Image:
        """Opens, auto-orients, converts to RGB, and downscales large images for fast upload."""
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((MAX_UPLOAD_DIMENSION, MAX_UPLOAD_DIMENSION), Image.Resampling.LANCZOS)
            return img.copy()

    def _call_with_retry(self, request_fn):
        """Executes a Gemini SDK call with exponential backoff on transient/rate-limit errors."""
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return request_fn()
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                if status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = DEFAULT_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Gemini API transient error (%s). Retrying in %.1fs (attempt %d/%d)...",
                        status_code,
                        delay,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue
                raise GeminiAPIError(f"Gemini API error ({status_code}): {exc.message}") from exc
            except TimeoutError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = DEFAULT_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Gemini request timed out. Retrying in %.1fs (attempt %d/%d)...",
                        delay,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue
                raise GeminiAPIError("Gemini API request timed out after retries.") from exc
            except Exception as exc:
                last_exc = exc
                err_text = str(exc).lower()
                is_transient = any(marker in err_text for marker in TRANSIENT_ERROR_MARKERS)
                if attempt < self.max_retries and is_transient:
                    delay = DEFAULT_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient network error (%s). Retrying in %.1fs (attempt %d/%d)...",
                        exc,
                        delay,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue
                raise GeminiAPIError(f"Unexpected error calling Gemini: {exc}") from exc

        raise GeminiAPIError(f"Gemini request failed after {self.max_retries} attempts: {last_exc}")

    def test_connection(self) -> str:
        """
        Sends a minimal text request to verify API key, model name, and connectivity.
        """
        response = self._call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model_name,
                contents="Reply with the exact word: CONNECTED",
            )
        )
        if not response.text:
            raise GeminiAPIError("Gemini returned an empty response.")
        return response.text.strip()

    def classify_image(self, image_path: str | Path, prompt: str) -> str:
        """
        Prepares/resizes the image, sends it to Gemini Vision with retries and timeout,
        and returns the raw JSON string.
        """
        try:
            prepared_image = self._prepare_image(image_path)
        except Exception as exc:
            raise GeminiAPIError(f"Failed to load image for Gemini inference: {exc}") from exc

        response = self._call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, prepared_image],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
        )
        if not response.text:
            raise GeminiAPIError("Gemini returned an empty classification response.")
        return response.text.strip()