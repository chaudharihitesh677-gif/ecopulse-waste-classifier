"""
Command-line runner for testing the EcoPulse AI Waste Image Classifier.

Usage:
    python main.py path/to/image.jpg
"""

import json
import sys

from classifier import (
    GeminiAPIError,
    GeminiConfigurationError,
    ResponseValidationError,
    classify_waste_image,
)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = classify_waste_image(image_path)
        print(json.dumps(result, indent=2))
    except (GeminiConfigurationError, GeminiAPIError, ResponseValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()