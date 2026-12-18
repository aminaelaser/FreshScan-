"""
FreshScan backend - FastAPI application.

Run:  uvicorn main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

import prediction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("freshscan.api")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}  # real format detected by Pillow
MAX_UPLOAD_BYTES = int(os.environ.get("FRESHSCAN_MAX_UPLOAD_MB", "10")) * 1024 * 1024


class PredictionResponse(BaseModel):
    fruit: str
    fruit_confidence: float
    freshness: str
    freshness_confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_file_found: bool
    model_path: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Try to load the model at startup; the API still starts if it is not available yet.
    try:
        prediction.load_model()
    except prediction.BackendError as exc:
        logger.warning("Model not loaded at startup: %s", exc)
    yield


app = FastAPI(
    title="FreshScan API",
    description="Fruit/vegetable type and freshness prediction from an image.",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in os.environ.get(
    "FRESHSCAN_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.get("/health", response_model=HealthResponse)
def health():
    path = prediction.get_model_path()
    return HealthResponse(
        status="ok",
        model_loaded=prediction.is_model_loaded(),
        model_file_found=path.is_file(),
        model_path=str(path),
    )


def _validate_upload(file: UploadFile, data: bytes) -> None:
    """Raise HTTPException unless the upload is a readable JPEG/PNG/BMP/WEBP image."""
    name = (file.filename or "").lower()
    ext = os.path.splitext(name)[1]
    ctype = (file.content_type or "").lower()
    if ext not in ALLOWED_EXTENSIONS or (ctype and not ctype.startswith("image/")):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The file is not a valid image or is corrupted.")
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415, detail=f"Unsupported image format '{fmt}'. Allowed: JPEG, PNG, BMP, WEBP.")


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(..., description="Fruit/vegetable image (JPG, PNG, BMP, WEBP)")):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    _validate_upload(file, data)
    try:
        return await run_in_threadpool(prediction.predict_image, data)
    except prediction.InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except prediction.ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except prediction.PredictionError as exc:
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error during prediction")
        raise HTTPException(status_code=500, detail="Unexpected server error during prediction.")
