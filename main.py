
import argparse
import json
import time
from pathlib import Path

from qwen_vision import MODEL_NAME, recognize_food
from caloriek import CalorieK


def validate_nutrition(nutrition):
    warnings = []

    calories = nutrition["calories_kcal"]
    protein = nutrition["protein_g"]
    carbs = nutrition["carbohydrates_g"]
    fat = nutrition["fat_g"]
    weight = nutrition["weight_g"]

    # Approximate energy calculated from macronutrients.
    macro_calories = (
        protein * 4 +
        carbs * 4 +
        fat * 9
    )

    difference = abs(calories - macro_calories)
    difference_percent = (
        difference / max(calories, 1) * 100
    )

    if difference_percent > 20:
        warnings.append(
            "Predicted calories and macronutrients "
            "differ by more than 20%."
        )

    if protein + carbs + fat > weight:
        warnings.append(
            "Macronutrient mass exceeds predicted food weight."
        )

    return {
        "calories_from_macros": round(macro_calories, 1),
        "calorie_difference_percent": round(
            difference_percent, 1
        ),
        "warnings": warnings
    }


def analyze_meal(image_path, device=None):
    if not Path(image_path).is_file():
        raise FileNotFoundError(image_path)

    start = time.perf_counter()

    print("Step 1: Recognizing food with Qwen...")

    recognition = recognize_food(image_path)
    qwen_seconds = time.perf_counter() - start

    if not recognition["is_food"]:
        return {
            "image": str(image_path),
            "is_food": False,
            "recognition": recognition,
            "nutrition": None
        }

    print("Step 2: Estimating nutrition with CalorieK...")

    nutrition_start = time.perf_counter()

    caloriek = CalorieK(device=device)
    nutrition = caloriek.predict(image_path)

    nutrition_seconds = (
        time.perf_counter() - nutrition_start
    )

    return {
        "image": str(image_path),
        "is_food": True,
        "recognition": recognition,
        "nutrition": nutrition,
        "validation": validate_nutrition(nutrition),
        "metadata": {
            "recognition_model": MODEL_NAME,
            "nutrition_model": "Dralkh/CalorieK",
            "nutrition_scope": "whole_image",
            "estimated": True,
            "qwen_seconds": round(qwen_seconds, 2),
            "caloriek_seconds": round(
                nutrition_seconds, 2
            ),
            "total_seconds": round(
                time.perf_counter() - start, 2
            )
        },
        "limitations": [
            "Portion sizes are visually estimated.",
            "Hidden cooking oils may not be detected.",
            "Persian cuisine accuracy is not validated."
        ]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("image")
    parser.add_argument(
        "--output",
        default="outputs/result.json"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default=None
    )

    args = parser.parse_args()

    result = analyze_meal(
        args.image,
        device=args.device
    )

    output = json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        output,
        encoding="utf-8"
    )

    print(output)
    print(f"\nResult saved to {output_path}")

