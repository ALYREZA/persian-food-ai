#!/usr/bin/env python3
"""Nutrition evaluation harness comparing CalorieK, recipe, and hybrid arms."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caloriek import get_caloriek
from nutrition import estimate_hybrid, estimate_recipe_only, validate_nutrition
from qwen_vision import recognize_food


MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_GT = MODULE_DIR / "datasets" / "nutrition" / "ground_truth.json"


def mae(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(abs(v) for v in values) / len(values), 2)


def rmse(values: list[float]) -> float | None:
    if not values:
        return None
    return round(math.sqrt(sum(v * v for v in values) / len(values)), 2)


def medape(pairs: list[tuple[float, float]]) -> float | None:
    """Median absolute percentage error; skips near-zero ground truth."""
    scores: list[float] = []
    for pred, truth in pairs:
        if abs(truth) < 1e-6:
            continue
        scores.append(abs(pred - truth) / abs(truth) * 100.0)
    if not scores:
        return None
    scores.sort()
    return round(scores[len(scores) // 2], 2)


def load_ground_truth(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Nutrition ground truth not found: {path}. "
            "See datasets/nutrition/README.md"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def score_arm(
    prediction: dict[str, Any],
    truth: dict[str, Any],
) -> dict[str, Any]:
    fields = [
        "calories_kcal",
        "weight_g",
        "protein_g",
        "carbohydrates_g",
        "fat_g",
    ]
    errors: dict[str, float] = {}
    for field in fields:
        if field not in truth or truth[field] is None:
            continue
        pred = float(prediction.get(field) or 0.0)
        actual = float(truth[field])
        errors[field] = pred - actual
    return {
        "prediction": {
            field: prediction.get(field)
            for field in fields
        },
        "truth": {
            field: truth.get(field)
            for field in fields
        },
        "errors": errors,
        "validation": validate_nutrition(prediction),
    }


def evaluate_meals(
    document: dict[str, Any],
    *,
    device: str | None,
    limit: int | None,
) -> dict[str, Any]:
    meals = list(document.get("meals") or [])
    if limit is not None:
        meals = meals[:limit]

    model = get_caloriek(device=device)
    per_meal: list[dict[str, Any]] = []
    arm_errors: dict[str, dict[str, list[float]]] = {
        "caloriek": {},
        "recipe": {},
        "hybrid": {},
    }
    arm_pairs: dict[str, list[tuple[float, float]]] = {
        "caloriek": [],
        "recipe": [],
        "hybrid": [],
    }

    for meal in meals:
        image = Path(meal["image_path"])
        if not image.is_file():
            image = MODULE_DIR / meal["image_path"]
        truth = meal.get("nutrition") or {}
        recognition = meal.get("recognition")
        if recognition is None and image.is_file():
            recognition = recognize_food(image)

        caloriek_pred = model.predict(image) if image.is_file() else {}
        recipe_pred = estimate_recipe_only(
            recognition or {},
            weight_g=meal.get("weight_g") or truth.get("weight_g"),
            item_weights=meal.get("item_weights"),
        )
        hybrid_pred = estimate_hybrid(
            caloriek_pred,
            recognition or {},
            weight_g=meal.get("weight_g") or truth.get("weight_g"),
            item_weights=meal.get("item_weights"),
        )

        scored = {
            "meal_id": meal.get("meal_id"),
            "tier": meal.get("tier"),
            "cuisine": meal.get("cuisine"),
            "arms": {
                "caloriek": score_arm(caloriek_pred, truth),
                "recipe": score_arm(recipe_pred, truth),
                "hybrid": score_arm(hybrid_pred, truth),
            },
        }
        per_meal.append(scored)

        for arm_name, arm_score in scored["arms"].items():
            for field, err in (arm_score.get("errors") or {}).items():
                arm_errors[arm_name].setdefault(field, []).append(float(err))
            if "calories_kcal" in (arm_score.get("errors") or {}):
                arm_pairs[arm_name].append((
                    float(arm_score["prediction"]["calories_kcal"] or 0),
                    float(arm_score["truth"]["calories_kcal"] or 0),
                ))

    summary: dict[str, Any] = {}
    for arm_name, fields in arm_errors.items():
        summary[arm_name] = {
            "calorie_mae": mae(fields.get("calories_kcal", [])),
            "calorie_rmse": rmse(fields.get("calories_kcal", [])),
            "calorie_medape": medape(arm_pairs[arm_name]),
            "protein_mae": mae(fields.get("protein_g", [])),
            "carbohydrate_mae": mae(fields.get("carbohydrates_g", [])),
            "fat_mae": mae(fields.get("fat_g", [])),
            "weight_mae": mae(fields.get("weight_g", [])),
            "bias_calories": (
                round(
                    sum(fields["calories_kcal"]) / len(fields["calories_kcal"]),
                    2,
                )
                if fields.get("calories_kcal")
                else None
            ),
        }

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "meal_count": len(per_meal),
        "summary": summary,
        "per_meal": per_meal,
        "notes": [
            "Compare arms only on identical meals.",
            "Stratify by tier (A measured / B recipe / C restaurant ranges).",
            "Near-zero GT calories are excluded from MedAPE.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", default=str(DEFAULT_GT))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate ground-truth JSON only",
    )
    args = parser.parse_args()

    document = load_ground_truth(Path(args.ground_truth))
    if args.dry_run:
        print(json.dumps({
            "meals": len(document.get("meals") or []),
            "schema_version": document.get("schema_version"),
        }, indent=2))
        return 0

    report = evaluate_meals(
        document,
        device=args.device,
        limit=args.limit,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
