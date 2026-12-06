"""Unit tests for nutrition helpers (no model download required)."""

from __future__ import annotations

import unittest

from nutrition import (
    estimate_hybrid,
    estimate_recipe_only,
    reset_nutrition_cache,
    validate_nutrition,
)


class NutritionValidationTests(unittest.TestCase):
    def test_macro_energy_warning(self) -> None:
        result = validate_nutrition({
            "calories_kcal": 1000,
            "protein_g": 10,
            "carbohydrates_g": 10,
            "fat_g": 10,
            "weight_g": 200,
        })
        self.assertTrue(result["warnings"])
        self.assertIn("20%", " ".join(result["warnings"]))

    def test_negative_rejected(self) -> None:
        result = validate_nutrition({
            "calories_kcal": -1,
            "protein_g": 1,
            "carbohydrates_g": 1,
            "fat_g": 1,
            "weight_g": 10,
        })
        self.assertTrue(any("Negative" in item for item in result["warnings"]))


class HybridEstimationTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_nutrition_cache()

    def test_recipe_only_matches_known_dish(self) -> None:
        recognition = {
            "is_food": True,
            "dish_name_en": "Ghormeh Sabzi",
            "dish_name_fa": "قرمه سبزی",
            "items": [
                {
                    "name_en": "Ghormeh Sabzi",
                    "name_fa": "قرمه سبزی",
                }
            ],
        }
        result = estimate_recipe_only(recognition, weight_g=200)
        self.assertEqual(result["matched_items"], 1)
        self.assertGreater(result["calories_kcal"], 0)
        self.assertIn("calories_interval_kcal", result)

    def test_hybrid_falls_back_without_matches(self) -> None:
        caloriek = {
            "calories_kcal": 500,
            "weight_g": 300,
            "protein_g": 20,
            "carbohydrates_g": 40,
            "fat_g": 20,
            "calories_interval_kcal": {
                "low": 381,
                "high": 619,
                "level": 0.9,
                "method": "caloriek_conformal",
            },
        }
        recognition = {
            "items": [{"name_en": "Unknown Galactic Stew", "name_fa": ""}],
        }
        result = estimate_hybrid(caloriek, recognition)
        self.assertEqual(result["method"], "caloriek_only_fallback")
        self.assertEqual(result["calories_kcal"], 500)


if __name__ == "__main__":
    unittest.main()
