
import os
import sys
import json
import time
import ollama

from pydantic import BaseModel
from PIL import Image, ImageOps
from io import BytesIO


MODEL_NAME = os.getenv(
    "VISION_MODEL",
    "qwen3-vl:4b-instruct"
)


# ==========================================
# Output schemas
# ==========================================

class FoodItem(BaseModel):
    name_fa: str
    name_en: str
    visible_ingredients: list[str]
    inferred_ingredients: list[str]
    cooking_method: str
    alternative_names: list[str]


class FoodRecognition(BaseModel):
    is_food: bool
    cuisine: str
    dish_name_fa: str
    dish_name_en: str
    items: list[FoodItem]
    uncertainties: list[str]


# ==========================================
# System prompt
# ==========================================

SYSTEM_PROMPT = """
You are a visual food recognition assistant
specializing in Iranian cuisine and capable
of recognizing international foods.

Identify food using visible evidence.

PERSIAN FOOD KNOWLEDGE:

- Ghormeh Sabzi (قرمه سبزی):
  Dark green or brown herb stew with kidney
  beans, meat chunks and dried Persian lime.

- Gheymeh (قیمه):
  Tomato-based stew with yellow split peas,
  meat, dried lime and often fried potatoes.

- Fesenjan (فسنجان):
  Thick dark brown walnut and pomegranate stew.

- Karafs (خورش کرفس):
  Herb stew with visible celery pieces.

- Bademjan (خورش بادمجان):
  Eggplant and tomato-based stew.

- Chelow (چلو):
  Cooked white long-grain rice.

- Saffron rice (برنج زعفرانی):
  Yellow or orange-colored rice grains,
  often served on top of white rice.

- Salad Shirazi (سالاد شیرازی):
  Finely diced cucumber, tomato and onion.

- Zereshk Polo (زرشک پلو):
  Rice with red barberries.

- Baghali Polo (باقالی پلو):
  Rice with dill and broad beans.

- Adas Polo (عدس پلو):
  Rice mixed with lentils.

VISUAL DISAMBIGUATION:

- Yellow grains on white rice may be saffron
  rice rather than shredded cheese.
- Round brown objects in Persian stews may
  be dried Persian limes rather than eggs.
- Distinguish kidney beans from chickpeas
  and yellow split peas.
- Dark herb stew containing kidney beans
  is consistent with Ghormeh Sabzi.
- Dark color alone does not establish Fesenjan.

RULES:

- Identify only food actually present.
- Do not force a Persian classification.
- Treat mixed stews as one food item.
- Separate visible side dishes.
- Provide Persian and English names.
- Distinguish visible and inferred ingredients.
- Do not assume meat species.
- Use "unknown" when uncertain.
- Do not invent ingredients.
- Do not estimate nutritional values.
- Return only valid JSON matching the schema.
"""


# ==========================================
# Image preprocessing
# ==========================================

def prepare_image(image_path):
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source)
        image = image.convert("RGB")

        image.thumbnail(
            (1280, 1280),
            Image.Resampling.LANCZOS
        )

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=95
        )

        return buffer.getvalue()


# ==========================================
# Food recognition
# ==========================================

def recognize_food(image_path):
    start = time.perf_counter()

    print(
        f"Model: {MODEL_NAME}",
        file=sys.stderr,
        flush=True
    )

    print(
        "Preparing image...",
        file=sys.stderr,
        flush=True
    )

    image = prepare_image(image_path)

    print(
        "Sending request to Ollama...",
        file=sys.stderr,
        flush=True
    )

    stream = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "Identify this meal and its distinct "
                    "visible food items. Use visual evidence "
                    "to distinguish similar dishes."
                ),
                "images": [image]
            }
        ],
        format=FoodRecognition.model_json_schema(),
        options={
            "temperature": 0,
            "num_ctx": 8192,
            "num_predict": 2048,
            "repeat_penalty": 1.1,
            "seed": 42
        },
        stream=True,
        keep_alive="5m"
    )

    chunks = []

    for chunk in stream:
        content = chunk.message.content or ""

        print(
            content,
            end="",
            file=sys.stderr,
            flush=True
        )

        chunks.append(content)

    raw_response = "".join(chunks)

    elapsed = time.perf_counter() - start

    print(
        f"\nInference completed in {elapsed:.2f}s",
        file=sys.stderr,
        flush=True
    )

    result = FoodRecognition.model_validate_json(
        raw_response
    )

    return result.model_dump()


# ==========================================
# CLI entry point
# ==========================================

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: python qwen_vision.py <image_path>",
            file=sys.stderr
        )
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print(
            f"Image not found: {image_path}",
            file=sys.stderr
        )
        sys.exit(1)

    try:
        print(
            "Starting food recognition...",
            file=sys.stderr,
            flush=True
        )

        result = recognize_food(image_path)

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ))

    except Exception as exc:
        print(
            f"\nError: {exc}",
            file=sys.stderr
        )
        raise
