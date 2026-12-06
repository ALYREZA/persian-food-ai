"""FastAPI modular monolith for Persian Food AI."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from services import (
    DEFAULT_MAX_UPLOAD_BYTES,
    adjust_portions,
    analyze_meal,
    estimate_nutrition,
    lookup_food,
    recognize_meal,
    strip_exif_to_temp,
    validate_image_upload,
)


app = FastAPI(
    title="Persian Food AI",
    version="0.1.0",
    description=(
        "Local-first meal recognition and hybrid nutritional estimation API"
    ),
)


class PortionAdjustRequest(BaseModel):
    recognition: dict[str, Any]
    caloriek_prediction: dict[str, Any]
    weight_g: float | None = None
    item_weights: dict[str, float] | None = None


class AnalyzeOptions(BaseModel):
    nutrition_method: str = Field(default="hybrid")
    weight_g: float | None = None
    device: str | None = None


async def _save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "upload.jpg").suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image type")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    if len(data) > DEFAULT_MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Upload too large")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(data)
        tmp.close()
        validate_image_upload(tmp_path)
        cleaned = tmp_path.with_name(tmp_path.stem + "_clean.jpg")
        strip_exif_to_temp(tmp_path, cleaned)
        tmp_path.unlink(missing_ok=True)
        return cleaned
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "persian-food-ai",
        "version": app.version,
    }


@app.get("/v1/health")
def health_v1() -> dict[str, Any]:
    return health()


@app.post("/v1/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    nutrition_method: str = "hybrid",
    weight_g: float | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    path = await _save_upload(file)
    try:
        return analyze_meal(
            path,
            device=device,
            weight_g=weight_g,
            nutrition_method=nutrition_method,
            stream_to_stderr=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.post("/v1/recognize")
async def recognize_endpoint(
    file: UploadFile = File(...),
) -> dict[str, Any]:
    path = await _save_upload(file)
    try:
        return recognize_meal(path, stream_to_stderr=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.post("/v1/nutrition")
async def nutrition_endpoint(
    file: UploadFile = File(...),
    device: str | None = None,
    method: str = "caloriek",
) -> dict[str, Any]:
    path = await _save_upload(file)
    try:
        return estimate_nutrition(
            path,
            recognition=None,
            device=device,
            method=method,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.get("/v1/foods/{canonical_id}")
def food_lookup(canonical_id: str) -> dict[str, Any]:
    payload = lookup_food(canonical_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Food not found")
    return payload


@app.post("/v1/portion-adjust")
def portion_adjust(request: PortionAdjustRequest) -> dict[str, Any]:
    try:
        return adjust_portions(
            request.recognition,
            request.caloriek_prediction,
            weight_g=request.weight_g,
            item_weights=request.item_weights,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
