# EcoPulse AI — Waste Image Classifier (v1.0)

FastAPI service that validates citizen-submitted waste photos using local image quality checks, Gemini Vision inference (`gemini-3.5-flash-lite` by default), exponential-backoff retries, and strict Pydantic schema validation.

## Quick Start

1. Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and configure:
   - `GEMINI_API_KEY` (required)
   - `GEMINI_MODEL` (optional, defaults to `gemini-3.5-flash-lite`)
3. Start the API server:
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```
   Interactive Swagger docs: `http://127.0.0.1:8000/docs`

## Endpoints

- **`GET /health`** — Returns `{"status": "ok"}`.
- **`POST /api/v1/classify-waste`** — Accepts `multipart/form-data` with field `file` (`.jpg`, `.jpeg`, `.png`, `.webp`, max 10 MB).
  - Response JSON keys: `classification`, `confidence`, `waste_type`, `visual_evidence`, `quality_status`, `reason`, `decision`.
  - Error codes: `400` (unsupported format/empty file), `413` (>10 MB), `500` (missing API key/unexpected error), `502` (upstream Gemini error or invalid JSON), `504` (timeout).

## Testing & Evaluation (v1.0)

Run unit tests (6/6 passing):
```powershell
python -m pytest -v
```

Benchmark across 56 test images (`genuine`, `not_waste`, `unclear`):

| Metric | Result |
| :--- | :--- |
| Completed Requests | 56 / 56 (`0` API errors/timeouts) |
| Overall Accuracy | 98.21% (55 / 56) |
| Genuine Waste Recall | 100% (19 / 19, `0` false negatives) |
| Genuine Waste Precision | 95% (19 / 20, `1` false positive) |
| Average Latency | 5.65s / image (316.16s total) |