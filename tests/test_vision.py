"""Unit tests for vision recognition helpers (no live Ollama)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import qwen_vision as vision


MODULE_DIR = Path(__file__).resolve().parents[1]
MEAL_IMAGE = MODULE_DIR / "meal.jpg"
TEST_IMAGE = Path(__file__).resolve().parent / "images" / "meal.jpg"


class ConfigTests(unittest.TestCase):
    def test_default_config(self) -> None:
        config = vision.load_config({})
        self.assertEqual(config.model, "qwen3-vl:4b-instruct")
        self.assertEqual(config.image_size, 1024)
        self.assertEqual(config.num_ctx, 8192)
        self.assertEqual(config.num_predict, 2048)
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.keep_alive, "5m")
        self.assertEqual(config.timeout, 180.0)
        self.assertTrue(config.stream)

    def test_invalid_image_size(self) -> None:
        with self.assertRaises(vision.ConfigError):
            vision.load_config({"VISION_IMAGE_SIZE": "0"})

    def test_invalid_bool(self) -> None:
        with self.assertRaises(vision.ConfigError):
            vision.load_config({"VISION_STREAM": "maybe"})

    def test_custom_values(self) -> None:
        config = vision.load_config({
            "VISION_MODEL": "qwen3-vl:4b-instruct",
            "VISION_IMAGE_SIZE": "768",
            "VISION_NUM_CTX": "4096",
            "VISION_NUM_PREDICT": "1024",
            "VISION_TEMPERATURE": "0.2",
            "VISION_KEEP_ALIVE": "10m",
            "VISION_TIMEOUT": "90",
            "VISION_STREAM": "false",
        })
        self.assertEqual(config.image_size, 768)
        self.assertEqual(config.num_ctx, 4096)
        self.assertEqual(config.temperature, 0.2)
        self.assertFalse(config.stream)


class PromptAndKnowledgeTests(unittest.TestCase):
    def test_load_persian_foods(self) -> None:
        foods = vision.load_persian_foods()
        self.assertGreaterEqual(len(foods), 5)
        ids = {food["id"] for food in foods}
        self.assertIn("ghormeh_sabzi", ids)
        self.assertIn("zereshk_polo", ids)

    def test_load_system_prompt(self) -> None:
        prompt = vision.load_system_prompt()
        self.assertIn("Ghormeh Sabzi", prompt)
        self.assertIn("visible_ingredients", prompt)
        self.assertIn("Zereshk Polo", prompt)
        self.assertNotIn("{persian_knowledge}", prompt)

    def test_missing_prompt_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            vision.load_system_prompt(
                prompt_path=Path("/tmp/does-not-exist-prompt.txt")
            )


class ImagePreprocessTests(unittest.TestCase):
    def test_prepare_existing_image(self) -> None:
        image_path = TEST_IMAGE if TEST_IMAGE.is_file() else MEAL_IMAGE
        self.assertTrue(image_path.is_file())
        data = vision.prepare_image(image_path, max_size=256)
        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 100)

    def test_prepare_missing_image(self) -> None:
        with self.assertRaises(FileNotFoundError):
            vision.prepare_image("/tmp/missing-meal-image.jpg")

    def test_prepare_corrupted_image(self) -> None:
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False,
        ) as handle:
            handle.write(b"not-an-image")
            path = Path(handle.name)

        try:
            with self.assertRaises(vision.ImageProcessingError):
                vision.prepare_image(path)
        finally:
            path.unlink(missing_ok=True)

    def test_thumbnail_preserves_aspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wide.png"
            Image.new("RGB", (800, 200), color=(10, 20, 30)).save(
                path
            )
            data = vision.prepare_image(path, max_size=100)
            with Image.open(
                __import__("io").BytesIO(data)
            ) as image:
                self.assertLessEqual(max(image.size), 100)
                self.assertEqual(
                    round(image.size[0] / image.size[1], 2),
                    4.0,
                )


class ParsingAndValidationTests(unittest.TestCase):
    SAMPLE = {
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
                "inferred_ingredients": ["dried Persian lime"],
                "cooking_method": "stewed",
                "alternative_names": [],
            },
            {
                "name_fa": "چلو زعفرانی",
                "name_en": "Chelow with saffron rice",
                "visible_ingredients": [
                    "white rice",
                    "yellow rice",
                ],
                "inferred_ingredients": ["saffron"],
                "cooking_method": "steamed",
                "alternative_names": ["Chelow"],
            },
        ],
        "uncertainties": ["meat species unknown"],
    }

    def test_parse_valid_json(self) -> None:
        result = vision.parse_recognition(json.dumps(self.SAMPLE))
        self.assertTrue(result.is_food)
        self.assertEqual(len(result.items), 2)

    def test_parse_fenced_json(self) -> None:
        raw = "```json\n" + json.dumps(self.SAMPLE) + "\n```"
        result = vision.parse_recognition(raw)
        self.assertEqual(result.dish_name_en, "Ghormeh Sabzi")

    def test_empty_response(self) -> None:
        with self.assertRaises(vision.RecognitionError):
            vision.parse_recognition("   ")

    def test_truncated_json(self) -> None:
        with self.assertRaises(vision.RecognitionError):
            vision.parse_recognition('{"is_food": true, "items": [')

    def test_missing_required_fields(self) -> None:
        with self.assertRaises(vision.RecognitionError):
            vision.parse_recognition('{"is_food": true}')

    def test_duplicate_detection(self) -> None:
        payload = json.loads(json.dumps(self.SAMPLE))
        payload["items"].append(payload["items"][0])
        result = vision.parse_recognition(json.dumps(payload))
        duplicates = vision.find_duplicate_items(result.items)
        self.assertIn("ghormeh sabzi", duplicates)

    def test_semantic_inferred_text_in_visible(self) -> None:
        payload = json.loads(json.dumps(self.SAMPLE))
        payload["items"][1]["visible_ingredients"].append(
            "onion (not visible, inferred)"
        )
        result = vision.parse_recognition(json.dumps(payload))
        warnings = vision.semantic_validate(result)
        self.assertTrue(
            any(
                "looks inferred" in warning
                for warning in warnings
            )
        )

    def test_semantic_zereshk_without_barberries(self) -> None:
        payload = json.loads(json.dumps(self.SAMPLE))
        payload["items"].append({
            "name_fa": "زرشک پلو",
            "name_en": "Zereshk Polo",
            "visible_ingredients": ["yellow rice"],
            "inferred_ingredients": ["barberries"],
            "cooking_method": "cooked",
            "alternative_names": [],
        })
        result = vision.parse_recognition(json.dumps(payload))
        warnings = vision.semantic_validate(result)
        self.assertTrue(
            any("barberry evidence" in warning for warning in warnings)
        )

    def test_semantic_duplicate_rice(self) -> None:
        payload = json.loads(json.dumps(self.SAMPLE))
        payload["items"].append({
            "name_fa": "چلو",
            "name_en": "Chelow",
            "visible_ingredients": ["white rice"],
            "inferred_ingredients": [],
            "cooking_method": "boiled",
            "alternative_names": [],
        })
        result = vision.parse_recognition(json.dumps(payload))
        warnings = vision.semantic_validate(result)
        self.assertTrue(
            any("Multiple rice" in warning for warning in warnings)
        )

    def test_needs_corrective_inference(self) -> None:
        self.assertTrue(
            vision.needs_corrective_inference(
                "Truncated JSON",
                [],
            )
        )
        self.assertTrue(
            vision.needs_corrective_inference(
                None,
                ["Zereshk Polo claimed without visible barberry evidence"],
            )
        )
        self.assertFalse(
            vision.needs_corrective_inference(
                None,
                ["Ambiguous language present but uncertainties array is empty"],
            )
        )


class RecognizeFoodApiTests(unittest.TestCase):
    def test_recognize_food_public_interface(self) -> None:
        sample = {
            "is_food": True,
            "cuisine": "Persian",
            "dish_name_fa": "قرمه سبزی",
            "dish_name_en": "Ghormeh Sabzi",
            "items": [
                {
                    "name_fa": "قرمه سبزی",
                    "name_en": "Ghormeh Sabzi",
                    "visible_ingredients": ["herb stew", "kidney beans"],
                    "inferred_ingredients": [],
                    "cooking_method": "stewed",
                    "alternative_names": [],
                }
            ],
            "uncertainties": ["meat species unknown"],
        }

        fake_meta = {
            "load_duration": 2_000_000_000,
            "prompt_eval_duration": 1_000_000_000,
            "eval_duration": 3_000_000_000,
            "prompt_eval_count": 100,
            "eval_count": 50,
            "done": True,
        }

        with patch.object(
            vision,
            "prepare_image",
            return_value=b"fake-jpeg",
        ), patch.object(
            vision,
            "load_system_prompt",
            return_value="system",
        ), patch.object(
            vision,
            "_create_client",
        ) as create_client:
            client = MagicMock()
            create_client.return_value = client

            response = MagicMock()
            response.message.content = json.dumps(sample)
            response.model_dump.return_value = fake_meta
            client.chat.return_value = response

            config = vision.VisionConfig(stream=False)
            result, metrics = vision.recognize_food_with_metrics(
                "meal.jpg",
                config=config,
                stream_to_stderr=False,
                allow_correction=False,
            )

        self.assertTrue(result["is_food"])
        self.assertEqual(result["dish_name_en"], "Ghormeh Sabzi")
        self.assertTrue(metrics.json_valid)
        self.assertEqual(metrics.item_count, 1)
        self.assertEqual(metrics.load_seconds, 2.0)

    def test_recognize_food_wrapper_returns_dict(self) -> None:
        payload = {"is_food": True, "dish_name_en": "Ghormeh Sabzi"}
        fake_metrics = vision.InferenceMetrics(json_valid=True)

        with patch.object(
            vision,
            "recognize_food_with_metrics",
            return_value=(payload, fake_metrics),
        ) as mocked:
            result = vision.recognize_food("meal.jpg")

        self.assertEqual(result, payload)
        mocked.assert_called_once_with("meal.jpg")

    def test_connection_error_handling(self) -> None:
        with patch.object(
            vision,
            "prepare_image",
            return_value=b"fake-jpeg",
        ), patch.object(
            vision,
            "load_system_prompt",
            return_value="system",
        ), patch.object(
            vision,
            "_create_client",
        ) as create_client:
            client = MagicMock()
            create_client.return_value = client
            client.chat.side_effect = Exception(
                "connection refused"
            )

            with self.assertRaises(vision.RecognitionError) as ctx:
                vision.recognize_food_with_metrics(
                    "meal.jpg",
                    config=vision.VisionConfig(stream=False),
                    stream_to_stderr=False,
                    allow_correction=False,
                )

        self.assertIn("Cannot connect to Ollama", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
