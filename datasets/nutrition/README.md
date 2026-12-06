# Nutrition ground truth

Measured and recipe-based labels for nutrition evaluation (`evaluate_nutrition.py`).

## Tiers

| Tier | Meaning | Use |
| --- | --- | --- |
| A | Weighed cooked components + measured oil | Gold accuracy claims |
| B | Recipe quantities with cooked yield / weighed plate | Secondary |
| C | Restaurant estimates / ranges only | Qualitative / ranges |

## File

`ground_truth.json` schema:

```json
{
  "schema_version": "1.0",
  "meals": [
    {
      "meal_id": "nut_001",
      "image_path": "images/example.jpg",
      "tier": "B",
      "cuisine": "Persian",
      "weight_g": 450,
      "item_weights": {"ghormeh_sabzi": 200, "chelow_saffron": 200},
      "nutrition": {
        "calories_kcal": 700,
        "weight_g": 450,
        "protein_g": 35,
        "carbohydrates_g": 70,
        "fat_g": 25
      },
      "source": "home recipe log",
      "notes": "Oil estimated"
    }
  ]
}
```

Do not mix tier C restaurant guesses into headline MAE without stratification.
