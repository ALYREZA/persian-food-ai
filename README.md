# Persian Food AI

Local meal-photo analysis: identify Iranian and international dishes with Qwen3-VL via Ollama, then estimate calories and macros with CalorieK.

## Architecture

1. **Recognition** — `qwen_vision.py` sends a resized meal photo to a local Ollama vision model (`qwen3-vl:4b-instruct` by default) and returns structured JSON (Persian + English names, visible vs inferred ingredients, cooking method, uncertainties).
2. **Normalization** — `food_normalizer.py` applies deterministic post-processing: canonical bilingual names, visible/inferred ingredient cleanup, cooking-method cleanup, and evidence-based uncertainties. No extra model calls.
3. **Nutrition** — `caloriek.py` runs [CalorieK](https://huggingface.co/Dralkh/CalorieK) (SigLIP2 + nutrition head) for whole-image calorie and macronutrient estimates.
4. **Validation** — `main.py` cross-checks predicted calories against macros (`4P + 4C + 9F`). Recognition also applies lightweight semantic warnings (duplicates, Zereshk Polo without barberries, contradictory claims).

Prompt text and Persian dish knowledge live outside the Python module:

```text
persian-food-ai/
├── main.py
├── qwen_vision.py
├── food_normalizer.py
├── caloriek.py
├── benchmark_vision.py
├── prompts/
│   └── recognition.txt
├── knowledge/
│   └── persian_foods.json
├── tests/
│   ├── images/
│   ├── fixtures/
│   ├── ground_truth.json
│   ├── test_vision.py
│   └── test_normalizer.py
├── benchmarks/
├── meal.jpg
└── README.md
```

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally
- Vision model:

```bash
ollama pull qwen3-vl:4b-instruct
```

- GPU optional (`cuda` / `mps`); CPU works but is slower for CalorieK

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install ollama pydantic torch torchvision transformers pillow huggingface_hub
```

CalorieK weights download from Hugging Face on first run (`Dralkh/CalorieK`).

## Configuration

Recognition settings are controlled by environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `VISION_MODEL` | `qwen3-vl:4b-instruct` | Ollama model name |
| `VISION_IMAGE_SIZE` | `1024` | Max image edge (px), aspect ratio preserved |
| `VISION_NUM_CTX` | `8192` | Context window |
| `VISION_NUM_PREDICT` | `2048` | Max output tokens |
| `VISION_TEMPERATURE` | `0` | Sampling temperature |
| `VISION_KEEP_ALIVE` | `5m` | How long Ollama keeps the model loaded |
| `VISION_TIMEOUT` | `180` | Request timeout (seconds) |
| `VISION_STREAM` | `true` | Stream tokens to stderr |
| `VISION_DIAGNOSTICS` | `false` | Emit raw vs normalized diagnostics to stderr |
| `VISION_DIAGNOSTICS_PATH` | _(empty)_ | Optional path for a diagnostics JSON file |

Invalid values raise a clear configuration error.

## Usage

### Full pipeline

```bash
python main.py meal.jpg
python main.py meal.jpg --output outputs/result.json
python main.py meal.jpg --device mps
```

### Recognition only

```bash
python qwen_vision.py meal.jpg
python qwen_vision.py meal.jpg --diagnostics

VISION_MODEL=qwen3-vl:4b-instruct \
python -u qwen_vision.py meal.jpg > result_4b_v3.json
```

Live model output streams to stderr; final JSON goes to stdout.

### Normalize an existing recognition JSON

```bash
python - <<'PY'
import json
from pathlib import Path
from food_normalizer import normalize_recognition

raw = json.loads(Path("result_4b_v2.json").read_text(encoding="utf-8"))
Path("result_4b_v2_normalized.json").write_text(
    json.dumps(normalize_recognition(raw), indent=2, ensure_ascii=False),
    encoding="utf-8",
)
PY
```

## Normalization behavior

- **Canonical names** — exact alias matching against `knowledge/persian_foods.json` (case-insensitive). Fixes unambiguous Persian translations such as Dill → شوید. Unknown/international names are left unchanged.
- **Alternative names** — for known foods, populated only from verified knowledge aliases. Incorrect model-generated aliases (for example زردچوبه for radish, or دیل for dill) are rejected into diagnostics, not kept in the public JSON.
- **Ingredient lists** — moves explicitly inferred/uncertain entries out of `visible_ingredients`, preserves absence/negation statements, and removes conservative duplicates.
- **Uncertainties** — generated from inferred ingredients, unknown meat species, and weak cooking methods. Distinct from semantic validation warnings.
- **Cooking methods** — presentation phrases such as "garnished after serving" become `unknown`.
- **Idempotent** — running normalization twice yields the same result and does not mutate the input.

### Nutrition only

```bash
python caloriek.py meal.jpg
```

### Diagnostics

```bash
python test_qwen.py meal.jpg
```

## Visible vs inferred ingredients

- **visible_ingredients** — only what can be seen in the photograph (color, shape, texture).
- **inferred_ingredients** — recipe-likely items that are not clearly observable (for example oil quantity or seasoning).

The model must not list a traditional recipe ingredient as visible merely because the dish name suggests it.

## Semantic validation

After structured parsing, recognition runs warning-only checks such as:

- duplicate food items
- multiple rice dishes that are likely one plated rice serving
- Zereshk Polo without reported barberry evidence
- contradictory or overconfident classifications

Warnings are printed to stderr and recorded in benchmark metrics. They do **not** silently rewrite dish names. At most one corrective inference is attempted when JSON is invalid or a significant contradiction is detected.

## Benchmarks

```bash
# Default matrix: 768/4096, 1024/4096, 1024/8192, 1280/8192
python benchmark_vision.py --image meal.jpg --runs 1

# Single configuration
python benchmark_vision.py --quick --image meal.jpg

# Custom settings
python benchmark_vision.py \
  --model qwen3-vl:4b-instruct \
  --image-size 1024 \
  --num-ctx 8192 \
  --image meal.jpg \
  --output-dir benchmarks \
  --runs 2
```

Each run records total time, load / prompt-eval / generation timings when Ollama provides them, tokens/sec, JSON validity, item counts, ground-truth comparison (when available), and semantic warnings. Cold-start vs warm is inferred from `load_duration`. Timestamped JSON files are written under `benchmarks/`; previous files are not overwritten.

Ground truth in `tests/ground_truth.json` is used **only for evaluation**, never injected into recognition prompts.

## Tests

Unit tests mock Ollama and do not load the vision model:

```bash
python -m unittest tests.test_vision tests.test_normalizer -v
```

## Output

Example fields in `outputs/result.json`:

| Field | Description |
| --- | --- |
| `recognition` | Cuisine, dish names (FA/EN), items, ingredients, uncertainties |
| `nutrition` | `calories_kcal`, `weight_g`, `protein_g`, `carbohydrates_g`, `fat_g` |
| `validation` | Macro-derived calories and warnings |
| `metadata` | Models used and timing |
| `limitations` | Known estimation caveats |

## Performance tips

- Prefer `VISION_IMAGE_SIZE=1024` as a balance of detail and speed on Apple Silicon.
- Keep `VISION_KEEP_ALIVE=5m` (or longer) during interactive use so the model stays warm.
- Use `VISION_TEMPERATURE=0` for more stable structured JSON.
- Reduce `VISION_NUM_CTX` to `4096` if memory is tight and prompts stay short.
- Stream to stderr (`VISION_STREAM=true`) for progress; redirect stdout only when saving JSON.

## Known limitations

- Portions and nutrition are visual estimates for the **whole image**, not per dish.
- Hidden oils, sauces, and seasoning are often invisible.
- Small garnishes can still be missed by a 4B vision model.
- Similar Iranian stews (Ghormeh Sabzi / Gheymeh / Fesenjan) remain confusable under poor lighting.
- Semantic validation cannot see the image; it only checks internal consistency of the JSON.
- Persian-cuisine recognition is prompted with a small curated knowledge file, not fine-tuned.
