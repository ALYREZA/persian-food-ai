
import ollama
import time
import json
import sys
from pathlib import Path

MODEL = "qwen3-vl:4b-instruct"
IMAGE = sys.argv[1] if len(sys.argv) > 1 else "meal.jpg"
OUTPUT_PATH = Path("outputs/diagnostic_results.json")

TESTS = {
    "visual_description": """
Describe the food visible in this image.
Describe colors, textures and visible ingredients.
Answer in English. Do not guess dish names.
""",

    "food_identification": """
What food is shown in this image?
Identify the most likely dish and side dishes.
Answer briefly in English.
If uncertain, say so.
""",

    "persian_food_identification": """
Identify the food in this photograph.
Consider Iranian cuisine if visually appropriate.
Return the most likely dish name in English.
Explain briefly what visual evidence supports it.
""",

    "simple_json": """
Identify the food shown in the photograph.
Return a JSON object with three fields:
dish_name, visible_foods, and description.

Use English only.
Do not invent dish names.
"""
}

results = {}

for name, prompt in TESTS.items():
    print("\n" + "=" * 50)
    print("TEST:", name)
    print("=" * 50)

    start = time.perf_counter()

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [IMAGE]
            }
        ],
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 256
        },
        keep_alive="5m"
    )

    elapsed = time.perf_counter() - start
    answer = response.message.content

    print(answer)
    print(f"\nTime: {elapsed:.2f} seconds")

    results[name] = {
        "response": answer,
        "seconds": round(elapsed, 2)
    }

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False
    )

ollama.generate(
    model=MODEL,
    prompt="",
    keep_alive=0
)

print(f"\nResults saved to {OUTPUT_PATH}")
