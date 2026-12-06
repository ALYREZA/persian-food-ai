"""Shared service-layer functions used by CLI and API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from caloriek import get_caloriek
from nutrition import estimate_hybrid, validate_nutrition
from qwen_vision import MODEL_NAME, recognize_food_with_metrics
from PIL import Image, ImageOps


ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_MAX_UPLOAD_BYTES = 12 * 1024 * 1024


def validate_image_upload(
    image_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> Path:
    """Validate that a path points to a readable supported image."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported image type: {path.suffix}. "
            f"Allowed: {sorted(ALLOWED_IMAGE_SUFFIXES)}"
        )
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("Image file is empty")
    if size > max_bytes:
        raise ValueError(
            f"Image exceeds size limit ({size} > {max_bytes} bytes)"
        )
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Corrupted or unreadable image: {path}") from exc
    return path


def strip_exif_to_temp(
    image_path: str | Path,
    destination: str | Path,
) -> Path:
    """Write an EXIF-stripped RGB JPEG copy for safer processing/storage."""
    source = Path(image_path)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        cleaned = ImageOps.exif_transpose(image).convert("RGB")
        cleaned.save(dest, format="JPEG", quality=95, exif=b"")
    return dest


def recognize_meal(
    image_path: str | Path,
    *,
    stream_to_stderr: bool = False,
) -> dict[str, Any]:
    """Run frozen recognition + normalization pipeline."""
    path = validate_image_upload(image_path)
    recognition, metrics = recognize_food_with_metrics(
        path,
        stream_to_stderr=stream_to_stderr,
    )
    return {
        "recognition": recognition,
        "metrics": {
            "total_seconds": metrics.total_seconds,
            "vision_seconds": metrics.vision_seconds,
            "normalization_seconds": metrics.normalization_seconds,
            "cold_start": metrics.cold_start,
            "json_valid": metrics.json_valid,
            "semantic_warnings": metrics.semantic_warnings,
            "used_correction": metrics.used_correction,
        },
    }


def estimate_nutrition(
    image_path: str | Path,
    recognition: dict[str, Any] | None = None,
    *,
    device: str | None = None,
    weight_g: float | None = None,
    item_weights: dict[str, float] | None = None,
    method: str = "hybrid",
) -> dict[str, Any]:
    """Estimate nutrition using CalorieK and optional hybrid blending."""
    path = validate_image_upload(image_path)
    started = time.perf_counter()
    model = get_caloriek(device=device)
    caloriek_prediction = model.predict(path)
    caloriek_seconds = time.perf_counter() - started

    if method == "caloriek" or recognition is None:
        nutrition = dict(caloriek_prediction)
        nutrition["method"] = "caloriek_only"
    else:
        nutrition = estimate_hybrid(
            caloriek_prediction,
            recognition,
            weight_g=weight_g,
            item_weights=item_weights,
        )

    validation = validate_nutrition(nutrition)
    return {
        "nutrition": nutrition,
        "validation": validation,
        "caloriek_seconds": round(caloriek_seconds, 2),
    }


def analyze_meal(
    image_path: str | Path,
    *,
    device: str | None = None,
    weight_g: float | None = None,
    item_weights: dict[str, float] | None = None,
    nutrition_method: str = "hybrid",
    stream_to_stderr: bool = True,
) -> dict[str, Any]:
    """Full meal analysis: recognition then sequential nutrition."""
    path = validate_image_upload(image_path)
    started = time.perf_counter()

    recognition_result = recognize_meal(
        path,
        stream_to_stderr=stream_to_stderr,
    )
    recognition = recognition_result["recognition"]
    qwen_seconds = float(
        recognition_result["metrics"].get("total_seconds") or 0.0
    )

    if not recognition.get("is_food"):
        return {
            "image": str(path),
            "is_food": False,
            "recognition": recognition,
            "nutrition": None,
            "validation": None,
            "metadata": {
                "recognition_model": MODEL_NAME,
                "nutrition_model": None,
                "nutrition_scope": None,
                "estimated": False,
                "qwen_seconds": round(qwen_seconds, 2),
                "caloriek_seconds": 0.0,
                "total_seconds": round(time.perf_counter() - started, 2),
            },
            "limitations": [
                "Image classified as non-food; nutrition skipped.",
            ],
        }

    nutrition_result = estimate_nutrition(
        path,
        recognition,
        device=device,
        weight_g=weight_g,
        item_weights=item_weights,
        method=nutrition_method,
    )

    return {
        "image": str(path),
        "is_food": True,
        "recognition": recognition,
        "nutrition": nutrition_result["nutrition"],
        "validation": nutrition_result["validation"],
        "metadata": {
            "recognition_model": MODEL_NAME,
            "nutrition_model": "Dralkh/CalorieK",
            "nutrition_method": nutrition_result["nutrition"].get("method"),
            "nutrition_scope": nutrition_result["nutrition"].get(
                "estimation_scope",
                "whole_image",
            ),
            "estimated": True,
            "qwen_seconds": round(qwen_seconds, 2),
            "caloriek_seconds": nutrition_result["caloriek_seconds"],
            "total_seconds": round(time.perf_counter() - started, 2),
        },
        "limitations": [
            "Portion sizes are visually estimated unless user weight is provided.",
            "Hidden cooking oils may not be detected.",
            "Persian cuisine nutrition uses recipe ranges, not universal constants.",
            "Mathematical macro consistency does not prove accuracy.",
        ],
    }


def lookup_food(canonical_id: str) -> dict[str, Any] | None:
    """Return knowledge + nutrition reference for one canonical food ID."""
    from food_normalizer import load_canonical_foods
    from nutrition import nutrition_index

    foods = {
        str(entry.get("id")): entry
        for entry in load_canonical_foods()
        if entry.get("id")
    }
    food = foods.get(canonical_id)
    if food is None:
        return None
    return {
        "food": food,
        "nutrition": nutrition_index().get(canonical_id),
    }


def adjust_portions(
    recognition: dict[str, Any],
    caloriek_prediction: dict[str, Any],
    *,
    weight_g: float | None = None,
    item_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Recompute hybrid nutrition after user portion edits."""
    nutrition = estimate_hybrid(
        caloriek_prediction,
        recognition,
        weight_g=weight_g,
        item_weights=item_weights,
    )
    return {
        "nutrition": nutrition,
        "validation": validate_nutrition(nutrition),
    }
