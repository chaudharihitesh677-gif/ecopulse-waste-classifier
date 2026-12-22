# EcoPulse AI Waste Classifier — Evaluation Report

**Run Timestamp:** 2026-12-22T14:08:57

## Summary Metrics

| Metric | Value |
| :--- | :--- |
| Total Images Tested | 56 |
| Correct Classifications | 55 / 56 (98.2%) |
| True Positives (GENUINE_WASTE) | 19 |
| False Positives | 1 |
| False Negatives | 0 |
| Precision (GENUINE_WASTE) | 95.0% |
| Recall (GENUINE_WASTE) | 100.0% |
| API Errors / Timeouts | 0 |
| Avg Processing Time | 5.65s |
| Total Processing Time | 316.16s |

## False Positives (Non-waste/Unclear flagged as GENUINE_WASTE)

- `tests\sample_images\unclear\Gemini_Generated_Image_f1cdcf41bdf0558d (6).png` (expected `UNCERTAIN`) -> `PLASTIC_WASTE` | Reason: Clear visual evidence of discarded plastic waste on the roadside next to the vehicle.

## False Negatives (GENUINE_WASTE missed)

- None

## API Errors & Timeouts

- None
