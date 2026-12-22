"""
FastAPI endpoint for the EcoPulse AI Waste Image Classifier.
Run locally: uvicorn api:app --reload
"""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from classifier.gemini_client import GeminiAPIError, GeminiConfigurationError
from classifier.image_classifier import classify_waste_image
from classifier.schemas import ResponseValidationError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(
    title="EcoPulse AI Waste Classifier API",
    version="1.0.0",
    description="Validates citizen-submitted waste photos using local quality gates and Gemini Vision.",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/classify-waste")
async def classify_waste(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if file.content_type not in ALLOWED_CONTENT_TYPES or suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload a JPG, PNG, or WebP image.",
        )

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)

        result = await run_in_threadpool(classify_waste_image, tmp_path)
        return JSONResponse(content=result)

    except GeminiConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ResponseValidationError as exc:
        raise HTTPException(status_code=502, detail=f"Invalid model response: {exc}") from exc
    except GeminiAPIError as exc:
        err_msg = str(exc).lower()
        status_code = 504 if ("timed out" in err_msg or "timeout" in err_msg) else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Classification failed: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)