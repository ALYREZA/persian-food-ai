import ollama
from pydantic import BaseModel, Field
from pathlib import Path


MODEL_NAME = "qwen3-vl:2b"

# qwen3-vl:2b is a thinking model. Prefilling an empty think block
# skips reasoning so structured JSON lands in message.content.
EMPTY_THINK_PREFILL = "<think>\n\n</think>\n\n"


class FoodItem(BaseModel):
    name_fa: str
    name_en: str
    visible_ingredients: list[str] = Field(max_length=8)
    inferred_ingredients: list[str] = Field(max_length=8)
    cooking_method: str
    alternative_names: list[str] = Field(max_length=4)


class FoodRecognition(BaseModel):
    is_food: bool
    cuisine: str
    dish_name_fa: str
    dish_name_en: str
    items: list[FoodItem] = Field(max_length=6)
    uncertainties: list[str] = Field(max_length=5)


SYSTEM_PROMPT = """
You are a food recognition expert specializing in
Iranian and Persian cuisine.

Analyze the provided food photograph.

Recognize traditional Iranian dishes, including:

- Ghormeh Sabzi (قورمه سبزی)
- Gheimeh (قیمه)
- Fesenjan (فسنجان)
- Tahchin (ته چین)
- Kabab Koobideh (کباب کوبیده)
- Zereshk Polo (زرشک پلو)
- Loobia Polo (لوبیا پلو)
- Adas Polo (عدس پلو)
- Ash Reshteh (آش رشته)
- Abgoosht (آبگوشت)
- Mirza Ghasemi (میرزا قاسمی)
- Kashk Bademjan (کشک بادمجان)
- Kuku Sabzi (کوکو سبزی)

Instructions:

1. Identify all distinct visible food items.
2. Return both Persian and English food names.
3. Separate visible and inferred ingredients.
4. Identify probable cooking methods.
5. Provide alternatives when identification is uncertain.
6. Do not assume every meal is Iranian.
7. Do not estimate calories or macronutrients.
8. Keep every list short. Do not repeat values.
9. Return valid JSON matching the provided schema.
"""


def recognition_schema():
    """Inline nested schema so Ollama does not need $ref/$defs."""
    item_schema = {
        "type": "object",
        "properties": {
            "name_fa": {"type": "string"},
            "name_en": {"type": "string"},
            "visible_ingredients": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 8
            },
            "inferred_ingredients": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 8
            },
            "cooking_method": {"type": "string"},
            "alternative_names": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 4
            }
        },
        "required": [
            "name_fa",
            "name_en",
            "visible_ingredients",
            "inferred_ingredients",
            "cooking_method",
            "alternative_names"
        ]
    }

    return {
        "type": "object",
        "properties": {
            "is_food": {"type": "boolean"},
            "cuisine": {"type": "string"},
            "dish_name_fa": {"type": "string"},
            "dish_name_en": {"type": "string"},
            "items": {
                "type": "array",
                "items": item_schema,
                "maxItems": 6
            },
            "uncertainties": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 5
            }
        },
        "required": [
            "is_food",
            "cuisine",
            "dish_name_fa",
            "dish_name_en",
            "items",
            "uncertainties"
        ]
    }


def recognize_food(image_path):
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": "Identify the food in this image.",
                "images": [
                    str(Path(image_path).resolve())
                ]
            },
            {
                "role": "assistant",
                "content": EMPTY_THINK_PREFILL
            }
        ],
        format=recognition_schema(),
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 1024,
            "repeat_penalty": 1.2
        },
        keep_alive=0
    )

    content = (response.message.content or "").strip()

    if not content:
        thinking = (getattr(response.message, "thinking", None) or "").strip()
        raise RuntimeError(
            "Qwen returned empty content. "
            f"Model={MODEL_NAME!r}, "
            f"done_reason={getattr(response, 'done_reason', None)!r}. "
            f"Thinking preview: {thinking[:200]!r}"
        )

    result = FoodRecognition.model_validate_json(content)

    return result.model_dump()


if __name__ == "__main__":
    import sys
    import json

    result = recognize_food(sys.argv[1])

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ))
