"""Unit tests for evaluation metrics, schema, and caching (no Ollama)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.cache import (
    config_fingerprint,
    load_cached_prediction,
    prediction_cache_key,
    save_cached_prediction,
)
from evaluation.dataset import (
    add_image_stub,
    ensure_dataset_layout,
    load_annotation_file,
    load_split,
)
from evaluation.matching import main_dish_matches, names_match, resolve_canonical_id
from evaluation.metrics import (
    compute_confusion_matrix,
    evaluate_prediction,
    f1_score,
    precision_recall,
    summarize_evaluations,
)
from evaluation.schema import (
    AnnotationFile,
    FoodNameRef,
    ImageAnnotation,
    validate_annotation_file,
)
from PIL import Image


MODULE_DIR = Path(__file__).resolve().parents[1]
DEV_ANNOTATIONS = MODULE_DIR / "datasets" / "development" / "annotations.json"
FIXTURE_RESULT = MODULE_DIR / "tests" / "fixtures" / "result_4b_v3.json"


def _sample_recognition(**overrides: object) -> dict:
    base = {
        "is_food": True,
        "cuisine": "Persian",
        "dish_name_fa": "قرمه سبزی",
        "dish_name_en": "Ghormeh Sabzi",
        "items": [
            {
                "name_fa": "قرمه سبزی",
                "name_en": "Ghormeh Sabzi",
                "visible_ingredients": [
                    "dark green herb stew",
                    "kidney beans",
                    "meat chunks",
                ],
                "inferred_ingredients": [],
                "cooking_method": "simmered",
                "alternative_names": ["Qormeh Sabzi"],
            },
            {
                "name_fa": "چلو زعفرانی",
                "name_en": "Chelow with saffron rice",
                "visible_ingredients": ["white rice", "yellow rice"],
                "inferred_ingredients": [],
                "cooking_method": "steamed",
                "alternative_names": [],
            },
            {
                "name_fa": "سالاد شیرازی",
                "name_en": "Salad Shirazi",
                "visible_ingredients": ["cucumber", "tomato"],
                "inferred_ingredients": [],
                "cooking_method": "chopped",
                "alternative_names": ["Shirazi salad"],
            },
            {
                "name_fa": "تربچه",
                "name_en": "Radish",
                "visible_ingredients": ["radish"],
                "inferred_ingredients": [],
                "cooking_method": "unknown",
                "alternative_names": [],
            },
            {
                "name_fa": "شوید",
                "name_en": "Dill",
                "visible_ingredients": ["dill"],
                "inferred_ingredients": [],
                "cooking_method": "unknown",
                "alternative_names": [],
            },
        ],
        "uncertainties": ["meat species"],
    }
    base.update(overrides)
    return base


def _meal_annotation() -> ImageAnnotation:
    document = load_annotation_file(DEV_ANNOTATIONS)
    return document.images[0]


class AnnotationSchemaTests(unittest.TestCase):
    def test_development_annotations_validate(self) -> None:
        document = load_annotation_file(DEV_ANNOTATIONS)
        self.assertEqual(document.split, "development")
        self.assertGreaterEqual(len(document.images), 1)
        self.assertEqual(document.images[0].image_id, "meal_dev_001")

    def test_duplicate_image_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_annotation_file({
                "schema_version": "1.0",
                "split": "evaluation",
                "images": [
                    {
                        "image_id": "a",
                        "image_path": "images/a.jpg",
                        "is_food": True,
                    },
                    {
                        "image_id": "a",
                        "image_path": "images/b.jpg",
                        "is_food": True,
                    },
                ],
            })

    def test_non_food_cannot_have_items(self) -> None:
        with self.assertRaises(ValueError):
            ImageAnnotation(
                image_id="x",
                image_path="images/x.jpg",
                is_food=False,
                expected_items=[
                    FoodNameRef(name_en="Pizza", role="main"),
                ],
            )

    def test_unsupported_extension_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ImageAnnotation(
                image_id="x",
                image_path="images/x.gif",
                is_food=True,
            )

    def test_empty_dataset_ok(self) -> None:
        document = AnnotationFile(
            split="evaluation",
            images=[],
        )
        self.assertEqual(document.images, [])


class MatchingTests(unittest.TestCase):
    def test_canonical_alias_match(self) -> None:
        self.assertTrue(
            names_match(
                "Qormeh Sabzi",
                "",
                "Ghormeh Sabzi",
                "قرمه سبزی",
            )
        )
        self.assertEqual(
            resolve_canonical_id("Ghormeh Sabzi"),
            "ghormeh_sabzi",
        )

    def test_rice_family_match(self) -> None:
        self.assertTrue(
            names_match(
                "Chelow",
                "",
                "Chelow with saffron rice",
                "",
                "chelow",
                "chelow_saffron",
            )
        )

    def test_main_dish_alias_aware(self) -> None:
        recognition = _sample_recognition(
            dish_name_en="Khoresh Ghormeh Sabzi",
        )
        self.assertTrue(
            main_dish_matches(
                recognition,
                expected_en="Ghormeh Sabzi",
                expected_id="ghormeh_sabzi",
            )
        )

    def test_ambiguous_ground_truth(self) -> None:
        recognition = _sample_recognition(
            dish_name_en="Gheymeh",
            items=[{
                "name_en": "Gheymeh",
                "name_fa": "قیمه",
                "visible_ingredients": [],
                "inferred_ingredients": [],
                "cooking_method": "simmered",
                "alternative_names": [],
            }],
        )
        self.assertTrue(
            main_dish_matches(
                recognition,
                expected_en="Ghormeh Sabzi",
                expected_id="ghormeh_sabzi",
                acceptable=[{
                    "name_en": "Gheymeh",
                    "canonical_id": "gheymeh",
                }],
            )
        )


class MetricsTests(unittest.TestCase):
    def test_f1_and_precision_recall(self) -> None:
        scores = precision_recall(2, 1, 1)
        self.assertAlmostEqual(scores["precision"], 2 / 3, places=4)
        self.assertAlmostEqual(scores["recall"], 2 / 3, places=4)
        self.assertIsNotNone(scores["f1"])
        self.assertIsNone(f1_score(None, 0.5))
        empty = precision_recall(0, 0, 0)
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])

    def test_main_dish_accuracy(self) -> None:
        annotation = _meal_annotation()
        result = evaluate_prediction(
            _sample_recognition(),
            annotation,
            metrics={"json_valid": True, "semantic_warnings": []},
            schema_valid=True,
        )
        self.assertTrue(result["main_dish"]["alias_aware_match"])
        self.assertTrue(result["food_detection"]["correct"])

    def test_multi_item_precision_recall(self) -> None:
        annotation = _meal_annotation()
        result = evaluate_prediction(
            _sample_recognition(),
            annotation,
            metrics={"json_valid": True},
            schema_valid=True,
        )
        multi = result["multi_item"]
        self.assertTrue(multi["applicable"])
        self.assertGreaterEqual(multi["true_positives"], 4)
        self.assertIsNotNone(multi["precision"])
        self.assertIsNotNone(multi["recall"])
        self.assertIsNotNone(multi["f1"])

    def test_missing_annotations_yield_null_metrics(self) -> None:
        annotation = ImageAnnotation(
            image_id="sparse",
            image_path="images/sparse.jpg",
            is_food=True,
        )
        result = evaluate_prediction(
            _sample_recognition(),
            annotation,
            metrics={"json_valid": True},
            schema_valid=True,
        )
        self.assertFalse(result["main_dish"]["applicable"])
        self.assertIsNone(result["main_dish"]["alias_aware_match"])
        self.assertFalse(result["multi_item"]["applicable"])
        self.assertIsNone(result["multi_item"]["f1"])
        self.assertFalse(result["ingredients"]["applicable"])

    def test_non_food_classification(self) -> None:
        annotation = ImageAnnotation(
            image_id="desk",
            image_path="images/desk.jpg",
            is_food=False,
            difficulty="non_food",
        )
        correct = evaluate_prediction(
            {
                "is_food": False,
                "cuisine": "unknown",
                "dish_name_en": "",
                "dish_name_fa": "",
                "items": [],
                "uncertainties": [],
            },
            annotation,
            metrics={"json_valid": True},
            schema_valid=True,
        )
        self.assertTrue(correct["food_detection"]["correct"])
        self.assertTrue(correct["main_dish"]["alias_aware_match"])

        wrong = evaluate_prediction(
            _sample_recognition(),
            annotation,
            metrics={"json_valid": True},
            schema_valid=True,
        )
        self.assertFalse(wrong["food_detection"]["correct"])

    def test_confusion_matrix(self) -> None:
        matrix = compute_confusion_matrix([
            ("ghormeh_sabzi", "ghormeh_sabzi"),
            ("ghormeh_sabzi", "gheymeh"),
            ("gheymeh", "gheymeh"),
        ])
        self.assertEqual(matrix["labels"], ["gheymeh", "ghormeh_sabzi"])
        self.assertEqual(sum(sum(row) for row in matrix["matrix"]), 3)

    def test_summarize_empty_dataset(self) -> None:
        summary = summarize_evaluations([])
        self.assertEqual(summary["dataset_size"], 0)
        self.assertIsNone(summary["food_detection"]["accuracy"])
        self.assertIsNone(summary["main_dish"]["alias_aware_accuracy"])
        self.assertIsNone(summary["multi_item"])

    def test_summarize_does_not_zero_fill_missing(self) -> None:
        annotation = ImageAnnotation(
            image_id="sparse",
            image_path="images/sparse.jpg",
            is_food=True,
        )
        row = evaluate_prediction(
            _sample_recognition(),
            annotation,
            metrics={"json_valid": True, "total_seconds": 1.5},
            schema_valid=True,
        )
        summary = summarize_evaluations([row])
        self.assertIsNone(summary["main_dish"]["alias_aware_accuracy"])
        self.assertIsNone(summary["multi_item"])

    def test_error_handling_row(self) -> None:
        annotation = _meal_annotation()
        row = evaluate_prediction(
            None,
            annotation,
            error="timeout talking to ollama",
            timed_out=True,
            schema_valid=False,
        )
        self.assertEqual(row["status"], "error")
        self.assertTrue(row["reliability"]["timed_out"])
        self.assertFalse(row["reliability"]["json_valid"])


class CacheAndResumeTests(unittest.TestCase):
    def test_prediction_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            key = prediction_cache_key(
                image_hash="abc",
                config_hash="cfg",
                prompt_hash="prm",
                knowledge_hash="know",
                run_index=1,
            )
            self.assertIsNone(load_cached_prediction(cache_dir, key))
            save_cached_prediction(
                cache_dir,
                key,
                {"status": "ok", "recognition_normalized": {"is_food": True}},
            )
            loaded = load_cached_prediction(cache_dir, key)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["status"], "ok")

    def test_config_fingerprint_stable(self) -> None:
        left = config_fingerprint({"b": 2, "a": 1})
        right = config_fingerprint({"a": 1, "b": 2})
        self.assertEqual(left, right)

    def test_resume_skips_cached_inference(self) -> None:
        from evaluate_vision import evaluate_one
        from qwen_vision import VisionConfig

        annotation = _meal_annotation()
        image_path = (
            MODULE_DIR / "datasets" / "development" / "images" / "meal.jpg"
        )
        self.assertTrue(image_path.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            fingerprints = {
                "config_hash": "cfg",
                "prompt_hash": "prm",
                "knowledge_hash": "know",
                "config": {"model": "qwen3-vl:4b-instruct"},
                "config_name": "C",
            }
            key = prediction_cache_key(
                image_hash=__import__(
                    "evaluation.cache", fromlist=["file_sha256"]
                ).file_sha256(image_path),
                config_hash="cfg",
                prompt_hash="prm",
                knowledge_hash="know",
                run_index=1,
            )
            save_cached_prediction(
                cache_dir,
                key,
                {
                    "status": "ok",
                    "error": None,
                    "timed_out": False,
                    "recognition_normalized": _sample_recognition(),
                    "recognition_raw": _sample_recognition(),
                    "metrics": {
                        "json_valid": True,
                        "total_seconds": 1.0,
                        "semantic_warnings": [],
                    },
                    "schema_valid": True,
                },
            )

            with patch(
                "evaluate_vision.run_inference",
                side_effect=AssertionError("should not call model"),
            ):
                row = evaluate_one(
                    annotation=annotation,
                    image_path=image_path,
                    config=VisionConfig(stream=False),
                    fingerprints=fingerprints,
                    cache_dir=cache_dir,
                    run_index=1,
                    force=False,
                    compare_raw=True,
                )
            self.assertTrue(row["from_cache"])
            self.assertEqual(row["prediction_status"], "ok")


class DatasetUtilityTests(unittest.TestCase):
    def test_ensure_layout_and_stub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ensure_dataset_layout(root)
            image_path = root / "sample.png"
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_path)
            stub = add_image_stub(
                "evaluation",
                image_path,
                root=root,
                cuisine="Persian",
            )
            self.assertEqual(stub.image_id, "sample")
            document, rows = load_split(
                "evaluation",
                root=root,
                require_images=True,
            )
            self.assertEqual(len(document.images), 1)
            self.assertEqual(len(rows), 1)

    def test_fixture_result_scores_against_dev_annotation(self) -> None:
        if not FIXTURE_RESULT.is_file():
            self.skipTest("fixture missing")
        recognition = json.loads(
            FIXTURE_RESULT.read_text(encoding="utf-8")
        )
        result = evaluate_prediction(
            recognition,
            _meal_annotation(),
            metrics={"json_valid": True},
            schema_valid=True,
        )
        self.assertTrue(result["main_dish"]["alias_aware_match"])


if __name__ == "__main__":
    unittest.main()
