"""API contract tests (no model inference)."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api import app


class ApiContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health(self) -> None:
        response = self.client.get("/v1/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")

    def test_food_lookup_known(self) -> None:
        response = self.client.get("/v1/foods/ghormeh_sabzi")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["food"]["id"], "ghormeh_sabzi")
        self.assertIsNotNone(payload["nutrition"])

    def test_food_lookup_missing(self) -> None:
        response = self.client.get("/v1/foods/not_a_real_food")
        self.assertEqual(response.status_code, 404)

    def test_portion_adjust(self) -> None:
        response = self.client.post(
            "/v1/portion-adjust",
            json={
                "recognition": {
                    "items": [
                        {
                            "name_en": "Ghormeh Sabzi",
                            "name_fa": "قرمه سبزی",
                        }
                    ]
                },
                "caloriek_prediction": {
                    "calories_kcal": 400,
                    "weight_g": 300,
                    "protein_g": 20,
                    "carbohydrates_g": 30,
                    "fat_g": 15,
                    "calories_interval_kcal": {
                        "low": 281,
                        "high": 519,
                        "level": 0.9,
                        "method": "caloriek_conformal",
                    },
                },
                "weight_g": 250,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("nutrition", payload)
        self.assertIn("validation", payload)


if __name__ == "__main__":
    unittest.main()
