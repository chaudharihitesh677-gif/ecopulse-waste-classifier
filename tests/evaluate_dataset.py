"""
Batch evaluation script for the EcoPulse AI Genuine Waste Image Classifier.

Place test images in:
    tests/sample_images/genuine/      (recommended: >= 20 genuine waste images)
    tests/sample_images/not_waste/    (recommended: >= 20 non-waste images)
    tests/sample_images/unclear/      (recommended: >= 10 blurry/dark/unclear images)

Run:
    python tests/evaluate_dataset.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running directly via `python tests/evaluate_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classifier import (
    GeminiAPIError,
    GeminiConfigurationError,
    ResponseValidationError,
    classify_waste_image,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

FOLDER_EXPECTED_MAP = {
    "genuine": "GENUINE_WASTE",
    "not_waste": "NOT_WASTE",
    "unclear": "UNCERTAIN",
}


def collect_dataset(base_dir: Path) -> list[tuple[Path, str]]:
    """Collects all supported images from genuine, not_waste, and unclear folders."""
    items: list[tuple[Path, str]] = []
    for folder_name, expected_label in FOLDER_EXPECTED_MAP.items():
        folder_path = base_dir / folder_name
        if not folder_path.exists():
            continue
        for file_path in sorted(folder_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((file_path, expected_label))
    return items


def run_evaluation(delay_seconds: float = 1.0) -> None:
    dataset_dir = PROJECT_ROOT / "tests" / "sample_images"
    items = collect_dataset(dataset_dir)

    if not items:
        print(
            "No images found! Please add images to:\n"
            "  - tests/sample_images/genuine/\n"
            "  - tests/sample_images/not_waste/\n"
            "  - tests/sample_images/unclear/"
        )
        sys.exit(1)

    print(f"Found {len(items)} images. Starting evaluation...\n")

    records = []
    correct = 0
    tp = 0  # Expected GENUINE_WASTE, Predicted GENUINE_WASTE
    fp = 0  # Expected NOT_WASTE or UNCERTAIN, Predicted GENUINE_WASTE
    fn = 0  # Expected GENUINE_WASTE, Predicted NOT_WASTE or UNCERTAIN
    api_errors = 0
    processing_times: list[float] = []

    for idx, (img_path, expected) in enumerate(items, start=1):
        start = time.perf_counter()
        error_msg = None
        result = None

        try:
            result = classify_waste_image(img_path)
        except (GeminiAPIError, GeminiConfigurationError, ResponseValidationError, Exception) as exc:
            api_errors += 1
            error_msg = str(exc)

        elapsed = round(time.perf_counter() - start, 3)
        processing_times.append(elapsed)

        predicted = result["classification"] if result else "ERROR"
        is_correct = predicted == expected

        if result:
            if is_correct:
                correct += 1
            if expected == "GENUINE_WASTE" and predicted == "GENUINE_WASTE":
                tp += 1
            elif expected != "GENUINE_WASTE" and predicted == "GENUINE_WASTE":
                fp += 1
            elif expected == "GENUINE_WASTE" and predicted != "GENUINE_WASTE":
                fn += 1

        status_icon = "PASS" if is_correct else ("ERR " if error_msg else "FAIL")
        print(
            f"[{idx:02d}/{len(items)}] {status_icon} | "
            f"Expected: {expected:<13} | Predicted: {predicted:<13} | "
            f"{elapsed:.2f}s | {img_path.name}"
        )

        records.append(
            {
                "file": str(img_path.relative_to(PROJECT_ROOT)),
                "expected": expected,
                "predicted": predicted,
                "is_correct": is_correct,
                "processing_time_sec": elapsed,
                "result": result,
                "error": error_msg,
            }
        )

        # Gentle pacing to avoid hitting free-tier rate limits
        if idx < len(items) and delay_seconds > 0:
            time.sleep(delay_seconds)

    completed = len(items) - api_errors
    accuracy = (correct / completed) if completed else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) else 0.0
    avg_time = (sum(processing_times) / len(processing_times)) if processing_times else 0.0

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_images": len(items),
        "completed": completed,
        "correct_classifications": correct,
        "overall_accuracy": round(accuracy, 4),
        "true_positives_genuine_waste": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "api_errors_and_timeouts": api_errors,
        "avg_processing_time_sec": round(avg_time, 3),
        "total_processing_time_sec": round(sum(processing_times), 3),
    }

    # Save raw JSON results
    json_path = PROJECT_ROOT / "tests" / "evaluation_results.json"
    json_path.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )

    # Save human-readable Markdown report
    fp_cases = [r for r in records if r["expected"] != "GENUINE_WASTE" and r["predicted"] == "GENUINE_WASTE"]
    fn_cases = [r for r in records if r["expected"] == "GENUINE_WASTE" and r["predicted"] not in ("GENUINE_WASTE", "ERROR")]
    err_cases = [r for r in records if r["error"]]

    report_lines = [
        "# EcoPulse AI Waste Classifier — Evaluation Report",
        "",
        f"**Run Timestamp:** {summary['timestamp']}",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Images Tested | {summary['total_images']} |",
        f"| Correct Classifications | {summary['correct_classifications']} / {summary['completed']} ({summary['overall_accuracy']*100:.1f}%) |",
        f"| True Positives (GENUINE_WASTE) | {summary['true_positives_genuine_waste']} |",
        f"| False Positives | {summary['false_positives']} |",
        f"| False Negatives | {summary['false_negatives']} |",
        f"| Precision (GENUINE_WASTE) | {summary['precision']*100:.1f}% |",
        f"| Recall (GENUINE_WASTE) | {summary['recall']*100:.1f}% |",
        f"| API Errors / Timeouts | {summary['api_errors_and_timeouts']} |",
        f"| Avg Processing Time | {summary['avg_processing_time_sec']:.2f}s |",
        f"| Total Processing Time | {summary['total_processing_time_sec']:.2f}s |",
        "",
        "## False Positives (Non-waste/Unclear flagged as GENUINE_WASTE)",
        "",
    ]
    if fp_cases:
        for r in fp_cases:
            report_lines.append(
                f"- `{r['file']}` (expected `{r['expected']}`) -> `{r['result']['waste_type']}` | Reason: {r['result']['reason']}"
            )
    else:
        report_lines.append("- None")

    report_lines += ["", "## False Negatives (GENUINE_WASTE missed)", ""]
    if fn_cases:
        for r in fn_cases:
            report_lines.append(
                f"- `{r['file']}` -> predicted `{r['predicted']}` | Reason: {r['result']['reason']}"
            )
    else:
        report_lines.append("- None")

    report_lines += ["", "## API Errors & Timeouts", ""]
    if err_cases:
        for r in err_cases:
            report_lines.append(f"- `{r['file']}` -> {r['error']}")
    else:
        report_lines.append("- None")

    report_path = PROJECT_ROOT / "tests" / "evaluation_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n================ EVALUATION SUMMARY ================")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nSaved detailed report to: {report_path}")


if __name__ == "__main__":
    run_evaluation()