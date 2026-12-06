"""Unit tests for deterministic recognition normalization."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from food_normalizer import (
    generate_uncertainties,
    lookup_canonical,
    normalize_cooking_method,
    normalize_ingredient_lists,
    normalize_recognition,
    normalize_recognition_with_diagnostics,
    reset_canonical_cache,
)
from qwen_vision import FoodRecognition, recognize_food


FIXTURES = Path(__file__).resolve().parent / "fixtures"
V2_FIXTURE = FIXTURES / "result_4b_v2.json"


class CanonicalNamingTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_canonical_cache()

    def test_dill_persian_translation(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "وعده",
            "dish_name_en": "Meal",
            "items": [
                {
                    "name_fa": "پیاز سبز",
                    "name_en": "Dill garnish",
                    "visible_ingredients": ["fresh dill sprigs"],
                    "inferred_ingredients": [],
                    "cooking_method": "garnished after serving",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        result = normalize_recognition(payload)
        item = result["items"][0]
        self.assertEqual(item["name_en"], "Dill")
        self.assertEqual(item["name_fa"], "شوید")

    def test_radish_persian_translation(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "وعده",
            "dish_name_en": "Meal",
            "items": [
                {
                    "name_fa": "گل رادیش",
                    "name_en": "Radish flower garnish",
                    "visible_ingredients": [
                        "radish carved into a flower shape"
                    ],
                    "inferred_ingredients": [],
                    "cooking_method": "unknown",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        result = normalize_recognition(payload)
        item = result["items"][0]
        self.assertEqual(item["name_en"], "Radish flower garnish")
        self.assertEqual(item["name_fa"], "تربچه گل‌آرایی‌شده")

    def test_radish_garnish_alias(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "وعده",
            "dish_name_en": "Meal",
            "items": [
                {
                    "name_fa": "زردچوبه",
                    "name_en": "Radish garnish",
                    "visible_ingredients": [
                        "radish carved into flower shape"
                    ],
                    "inferred_ingredients": [],
                    "cooking_method": "carved for presentation",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        result = normalize_recognition(payload)
        item = result["items"][0]
        self.assertEqual(item["name_fa"], "تربچه گل‌آرایی‌شده")
        self.assertEqual(item["cooking_method"], "unknown")

    def test_canonical_dish_names(self) -> None:
        match = lookup_canonical("Ghormeh Sabzi stew")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match["name_fa"], "قرمه سبزی")
        self.assertEqual(match["name_en"], "Ghormeh Sabzi")

        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "خورش قرمه سبزی",
            "dish_name_en": "Ghormeh Sabzi stew",
            "items": [
                {
                    "name_fa": "خورش قرمه سبزی",
                    "name_en": "Ghormeh Sabzi stew",
                    "visible_ingredients": ["herb stew"],
                    "inferred_ingredients": [],
                    "cooking_method": "stewed",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        result = normalize_recognition(payload)
        self.assertEqual(result["dish_name_en"], "Ghormeh Sabzi")
        self.assertEqual(result["dish_name_fa"], "قرمه سبزی")
        self.assertEqual(result["items"][0]["name_fa"], "قرمه سبزی")

    def test_unknown_food_unchanged(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Italian",
            "dish_name_fa": "پاستا",
            "dish_name_en": "Spaghetti Carbonara",
            "items": [
                {
                    "name_fa": "اسپاگتی کربونارا",
                    "name_en": "Spaghetti Carbonara",
                    "visible_ingredients": ["pasta", "egg sauce"],
                    "inferred_ingredients": [],
                    "cooking_method": "boiled",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        result = normalize_recognition(payload)
        self.assertEqual(
            result["items"][0]["name_en"],
            "Spaghetti Carbonara",
        )
        self.assertEqual(
            result["items"][0]["name_fa"],
            "اسپاگتی کربونارا",
        )

    def test_name_disagreement_warning(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "قرمه سبزی",
            "dish_name_en": "Ghormeh Sabzi",
            "items": [
                {
                    "name_fa": "فسنجان",
                    "name_en": "Ghormeh Sabzi",
                    "visible_ingredients": ["dark stew"],
                    "inferred_ingredients": [],
                    "cooking_method": "stewed",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        normalized, diagnostics = normalize_recognition_with_diagnostics(
            payload
        )
        self.assertTrue(diagnostics.name_disagreement_warnings)
        # English canonical match corrects Persian translation, with a warning.
        self.assertEqual(
            normalized["items"][0]["name_en"],
            "Ghormeh Sabzi",
        )
        self.assertEqual(
            normalized["items"][0]["name_fa"],
            "قرمه سبزی",
        )


class IngredientNormalizationTests(unittest.TestCase):
    def test_explicit_inferred_migration(self) -> None:
        visible, inferred = normalize_ingredient_lists(
            [
                "finely diced cucumber",
                "finely diced tomato",
                "diced onion (not visible, inferred from context)",
                "light dressing (inferred)",
            ],
            ["onion"],
        )
        self.assertEqual(
            visible,
            ["finely diced cucumber", "finely diced tomato"],
        )
        self.assertEqual(
            inferred,
            ["onion", "light dressing"],
        )

    def test_duplicate_ingredient_removal(self) -> None:
        visible, inferred = normalize_ingredient_lists(
            ["kidney beans", "kidney beans (red)"],
            ["oil", "oil"],
        )
        self.assertEqual(len(visible), 1)
        self.assertEqual(inferred, ["oil"])

    def test_negation_preservation(self) -> None:
        visible, inferred = normalize_ingredient_lists(
            ["no visible onion", "cucumber"],
            [],
        )
        self.assertIn("no visible onion", visible)
        self.assertEqual(inferred, [])
        self.assertNotIn("onion", inferred)


class UncertaintyAndCookingTests(unittest.TestCase):
    def test_uncertainty_generation(self) -> None:
        payload = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "قرمه سبزی",
            "dish_name_en": "Ghormeh Sabzi",
            "items": [
                {
                    "name_fa": "قرمه سبزی",
                    "name_en": "Ghormeh Sabzi",
                    "visible_ingredients": ["meat chunks", "herb stew"],
                    "inferred_ingredients": ["oil"],
                    "cooking_method": "unknown",
                    "alternative_names": [],
                }
            ],
            "uncertainties": [],
        }
        statements = generate_uncertainties(payload)
        joined = " ".join(statements).lower()
        self.assertIn("visually unverified", joined)
        self.assertIn("meat species", joined)
        self.assertIn("cooking method", joined)

    def test_cooking_method_normalization(self) -> None:
        self.assertEqual(
            normalize_cooking_method("garnished after serving"),
            "unknown",
        )
        self.assertEqual(
            normalize_cooking_method("cooked and served separately"),
            "unknown",
        )
        self.assertEqual(
            normalize_cooking_method("stewed"),
            "stewed",
        )


class IdempotenceAndSafetyTests(unittest.TestCase):
    def test_idempotence(self) -> None:
        payload = json.loads(V2_FIXTURE.read_text(encoding="utf-8"))
        once = normalize_recognition(payload)
        twice = normalize_recognition(once)
        self.assertEqual(once, twice)

    def test_original_unchanged(self) -> None:
        payload = json.loads(V2_FIXTURE.read_text(encoding="utf-8"))
        original = copy.deepcopy(payload)
        normalize_recognition(payload)
        self.assertEqual(payload, original)

    def test_v2_fixture_regression(self) -> None:
        payload = json.loads(V2_FIXTURE.read_text(encoding="utf-8"))
        result, diagnostics = normalize_recognition_with_diagnostics(
            payload
        )

        names = {
            item["name_en"]: item["name_fa"] for item in result["items"]
        }
        self.assertEqual(names.get("Dill"), "شوید")
        self.assertEqual(
            names.get("Radish flower garnish"),
            "تربچه گل‌آرایی‌شده",
        )
        self.assertEqual(names.get("Ghormeh Sabzi"), "قرمه سبزی")

        salad = next(
            item
            for item in result["items"]
            if item["name_en"] == "Salad Shirazi"
        )
        self.assertNotIn(
            "inferred",
            " ".join(salad["visible_ingredients"]).lower(),
        )
        self.assertTrue(
            any("onion" in value.lower() for value in salad["inferred_ingredients"])
        )
        self.assertTrue(
            any(
                "dressing" in value.lower()
                for value in salad["inferred_ingredients"]
            )
        )
        self.assertTrue(result["uncertainties"])
        self.assertTrue(diagnostics.canonical_name_corrections)
        self.assertTrue(diagnostics.ingredients_moved)

        FoodRecognition.model_validate(result)

    def test_recognize_food_backward_compatible_signature(self) -> None:
        self.assertTrue(callable(recognize_food))


if __name__ == "__main__":
    unittest.main()
