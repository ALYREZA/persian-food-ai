"""Hybrid nutrition estimation and validation for Persian Food AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from food_normalizer import lookup_canonical, lookup_canonical_fa


MODULE_DIR = Path(__file__).resolve().parent
NUTRITION_PATH = MODULE_DIR / "knowledge" / "persian_nutrition.json"

_NUTRITION_INDEX: dict[str, dict[str, Any]] | None = None


def load_nutrition_records(
    path: Path | None = None,
) -> list[dict[str, Any]]:
    nutrition_path = path or NUTRITION_PATH
    payload = json.loads(nutrition_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("persian_nutrition.json must contain a records array")
    return records


def nutrition_index(
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    global _NUTRITION_INDEX
    if _NUTRITION_INDEX is None or path is not None:
        records = load_nutrition_records(path)
        _NUTRITION_INDEX = {
            str(record["canonical_id"]): record
            for record in records
            if record.get("canonical_id")
        }
    return _NUTRITION_INDEX


def reset_nutrition_cache() -> None:
    global _NUTRITION_INDEX
    _NUTRITION_INDEX = None


def resolve_food_id(name_en: str, name_fa: str = "") -> str | None:
    match = lookup_canonical(name_en) or lookup_canonical_fa(name_fa)
    if match:
        return match.get("id") or None
    return None


def scale_macros(
    per_100g: dict[str, Any],
    weight_g: float,
    *,
    which: str = "typical",
) -> dict[str, float]:
    factor = max(weight_g, 0.0) / 100.0

    def pick(key: str) -> float:
        value = per_100g.get(key)
        if isinstance(value, dict):
            return float(value.get(which, value.get("typical", 0.0)))
        return float(value or 0.0)

    return {
        "calories_kcal": round(pick("calories_kcal") * factor, 1),
        "protein_g": round(pick("protein_g") * factor, 1),
        "carbohydrates_g": round(pick("carbohydrates_g") * factor, 1),
        "fat_g": round(pick("fat_g") * factor, 1),
        "fiber_g": round(pick("fiber_g") * factor, 1)
        if "fiber_g" in per_100g
        else 0.0,
    }


def recipe_range_for_weight(
    record: dict[str, Any],
    weight_g: float,
) -> dict[str, Any]:
    per_100g = record.get("per_100g") or {}
    low = scale_macros(per_100g, weight_g, which="low")
    typical = scale_macros(per_100g, weight_g, which="typical")
    high = scale_macros(per_100g, weight_g, which="high")
    return {
        "canonical_id": record.get("canonical_id"),
        "weight_g": round(weight_g, 1),
        "typical": typical,
        "range": {
            "calories_kcal": {
                "low": low["calories_kcal"],
                "high": high["calories_kcal"],
            },
            "protein_g": {
                "low": low["protein_g"],
                "high": high["protein_g"],
            },
            "carbohydrates_g": {
                "low": low["carbohydrates_g"],
                "high": high["carbohydrates_g"],
            },
            "fat_g": {
                "low": low["fat_g"],
                "high": high["fat_g"],
            },
        },
        "source": record.get("source"),
        "source_quality": record.get("source_quality"),
    }


def estimate_recipe_only(
    recognition: dict[str, Any],
    *,
    weight_g: float | None = None,
    item_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Approach B: recipe densities × portion weights."""
    index = nutrition_index()
    items = list(recognition.get("items") or [])
    if not items and recognition.get("dish_name_en"):
        items = [{
            "name_en": recognition.get("dish_name_en"),
            "name_fa": recognition.get("dish_name_fa"),
        }]

    default_weight = weight_g
    if default_weight is None:
        default_weight = 250.0 if items else 0.0

    contributions: list[dict[str, Any]] = []
    totals = {
        "calories_kcal": 0.0,
        "protein_g": 0.0,
        "carbohydrates_g": 0.0,
        "fat_g": 0.0,
        "weight_g": 0.0,
    }
    low_cal = 0.0
    high_cal = 0.0
    matched = 0

    for item in items:
        name_en = str(item.get("name_en") or "")
        name_fa = str(item.get("name_fa") or "")
        food_id = resolve_food_id(name_en, name_fa)
        item_weight = None
        if item_weights and food_id and food_id in item_weights:
            item_weight = float(item_weights[food_id])
        elif item_weights and name_en in item_weights:
            item_weight = float(item_weights[name_en])
        else:
            item_weight = float(default_weight) / max(len(items), 1)

        record = index.get(food_id or "")
        if record is None:
            contributions.append({
                "name_en": name_en,
                "canonical_id": food_id,
                "matched": False,
                "weight_g": round(item_weight, 1),
            })
            totals["weight_g"] += item_weight
            continue

        scaled = recipe_range_for_weight(record, item_weight)
        matched += 1
        contributions.append({
            "name_en": name_en,
            "canonical_id": food_id,
            "matched": True,
            **scaled,
        })
        for key in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g"):
            totals[key] += scaled["typical"][key]
        totals["weight_g"] += item_weight
        low_cal += scaled["range"]["calories_kcal"]["low"]
        high_cal += scaled["range"]["calories_kcal"]["high"]

    return {
        "method": "recipe_database",
        "matched_items": matched,
        "item_count": len(items),
        "calories_kcal": round(totals["calories_kcal"], 1),
        "weight_g": round(totals["weight_g"], 1),
        "protein_g": round(totals["protein_g"], 1),
        "carbohydrates_g": round(totals["carbohydrates_g"], 1),
        "fat_g": round(totals["fat_g"], 1),
        "calories_interval_kcal": {
            "low": round(low_cal, 1),
            "high": round(high_cal, 1),
            "level": None,
            "method": "recipe_range_sum",
        },
        "contributions": contributions,
        "limitations": [
            "Recipe ranges are not measured ground truth.",
            "Portion weights are assumed or user-provided.",
        ],
    }


def estimate_hybrid(
    caloriek_prediction: dict[str, Any],
    recognition: dict[str, Any],
    *,
    weight_g: float | None = None,
    item_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Approach C: blend CalorieK prior with recipe-conditioned estimates."""
    recipe = estimate_recipe_only(
        recognition,
        weight_g=weight_g or caloriek_prediction.get("weight_g"),
        item_weights=item_weights,
    )
    ck_cal = float(caloriek_prediction.get("calories_kcal") or 0.0)
    recipe_cal = float(recipe.get("calories_kcal") or 0.0)
    matched = int(recipe.get("matched_items") or 0)

    if matched <= 0:
        method = "caloriek_only_fallback"
        blend = {
            "calories_kcal": ck_cal,
            "weight_g": float(caloriek_prediction.get("weight_g") or 0.0),
            "protein_g": float(caloriek_prediction.get("protein_g") or 0.0),
            "carbohydrates_g": float(
                caloriek_prediction.get("carbohydrates_g") or 0.0
            ),
            "fat_g": float(caloriek_prediction.get("fat_g") or 0.0),
        }
        interval = caloriek_prediction.get("calories_interval_kcal") or {
            "low": max(0.0, ck_cal - 119),
            "high": ck_cal + 119,
            "level": 0.90,
            "method": "caloriek_conformal",
        }
    else:
        # Prefer recipe identity for Persian-known meals; keep CalorieK as prior.
        # Weight toward recipe when most items matched.
        recipe_weight = min(0.75, 0.35 + 0.15 * matched)
        ck_weight = 1.0 - recipe_weight
        method = "hybrid_caloriek_recipe"
        blend = {
            "calories_kcal": round(
                ck_weight * ck_cal + recipe_weight * recipe_cal,
                1,
            ),
            "weight_g": round(
                float(
                    weight_g
                    or recipe.get("weight_g")
                    or caloriek_prediction.get("weight_g")
                    or 0.0
                ),
                1,
            ),
            "protein_g": round(
                ck_weight * float(caloriek_prediction.get("protein_g") or 0)
                + recipe_weight * float(recipe.get("protein_g") or 0),
                1,
            ),
            "carbohydrates_g": round(
                ck_weight
                * float(caloriek_prediction.get("carbohydrates_g") or 0)
                + recipe_weight * float(recipe.get("carbohydrates_g") or 0),
                1,
            ),
            "fat_g": round(
                ck_weight * float(caloriek_prediction.get("fat_g") or 0)
                + recipe_weight * float(recipe.get("fat_g") or 0),
                1,
            ),
        }
        ck_interval = caloriek_prediction.get("calories_interval_kcal") or {}
        recipe_interval = recipe.get("calories_interval_kcal") or {}
        interval = {
            "low": round(
                min(
                    float(ck_interval.get("low", ck_cal)),
                    float(recipe_interval.get("low", recipe_cal)),
                ),
                1,
            ),
            "high": round(
                max(
                    float(ck_interval.get("high", ck_cal)),
                    float(recipe_interval.get("high", recipe_cal)),
                ),
                1,
            ),
            "level": ck_interval.get("level"),
            "method": "union_caloriek_recipe_ranges",
        }

    return {
        "method": method,
        "calories_kcal": blend["calories_kcal"],
        "weight_g": blend["weight_g"],
        "protein_g": blend["protein_g"],
        "carbohydrates_g": blend["carbohydrates_g"],
        "fat_g": blend["fat_g"],
        "calories_interval_kcal": interval,
        "arms": {
            "caloriek": {
                "calories_kcal": ck_cal,
                "weight_g": caloriek_prediction.get("weight_g"),
                "protein_g": caloriek_prediction.get("protein_g"),
                "carbohydrates_g": caloriek_prediction.get("carbohydrates_g"),
                "fat_g": caloriek_prediction.get("fat_g"),
                "calories_interval_kcal": caloriek_prediction.get(
                    "calories_interval_kcal"
                ),
            },
            "recipe": recipe,
        },
        "estimation_scope": "whole_image_hybrid",
        "limitations": [
            "Hybrid estimates are not clinical-grade.",
            "RGB portion mass is underdetermined without user weight input.",
            "Recipe ranges encode recipe variance, not measurement error alone.",
        ],
    }


def validate_nutrition(nutrition: dict[str, Any]) -> dict[str, Any]:
    """Deterministic nutrition sanity checks (consistency, not accuracy)."""
    warnings: list[str] = []
    calories = float(nutrition.get("calories_kcal") or 0.0)
    protein = float(nutrition.get("protein_g") or 0.0)
    carbs = float(nutrition.get("carbohydrates_g") or 0.0)
    fat = float(nutrition.get("fat_g") or 0.0)
    weight = float(nutrition.get("weight_g") or 0.0)

    for name, value in (
        ("calories_kcal", calories),
        ("protein_g", protein),
        ("carbohydrates_g", carbs),
        ("fat_g", fat),
        ("weight_g", weight),
    ):
        if value < 0:
            warnings.append(f"Negative value for {name}.")

    if weight <= 0 and calories > 0:
        warnings.append("Food weight is missing or non-positive.")

    macro_mass = protein + carbs + fat
    if weight > 0 and macro_mass > weight * 1.05:
        warnings.append(
            "Macronutrient mass exceeds predicted food weight."
        )

    if weight > 0:
        density = calories / weight
        if density > 9.5:
            warnings.append(
                "Unrealistic caloric density (>9.5 kcal/g)."
            )
        if density < 0.05 and calories > 0:
            warnings.append(
                "Unusually low caloric density for a food plate."
            )

    macro_calories = protein * 4 + carbs * 4 + fat * 9
    difference = abs(calories - macro_calories)
    difference_percent = difference / max(calories, 1.0) * 100
    if difference_percent > 20:
        warnings.append(
            "Predicted calories and macronutrients differ by more than 20%."
        )

    interval = nutrition.get("calories_interval_kcal") or {}
    if interval:
        low = interval.get("low")
        high = interval.get("high")
        if low is not None and high is not None and float(low) > float(high):
            warnings.append("Calorie interval low exceeds high.")
        if (
            low is not None
            and high is not None
            and not (float(low) <= calories <= float(high))
        ):
            warnings.append(
                "Point calorie estimate falls outside reported interval."
            )

    return {
        "calories_from_macros": round(macro_calories, 1),
        "calorie_difference_percent": round(difference_percent, 1),
        "warnings": warnings,
        "note": (
            "Mathematical consistency does not establish nutritional accuracy."
        ),
    }
