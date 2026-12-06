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
├── evaluate_vision.py          # dataset evaluation harness
├── benchmark_vision.py         # single-image latency matrix
├── evaluation/                 # schema, metrics, cache, reports
├── datasets/
│   ├── development/            # regression fixtures (meal.jpg)
│   ├── evaluation/             # held-out images (empty until collected)
│   └── templates/
├── prompts/
│   └── recognition.txt
├── knowledge/
│   └── persian_foods.json
├── tests/
├── benchmarks/
│   ├── predictions/            # cached model outputs
│   ├── reports/                # evaluation reports
│   └── logs/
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

## Dataset evaluation

Scientific evaluation lives in `evaluate_vision.py` and the `evaluation/` package. The V3.1 recognition prompt, `qwen3-vl:4b-instruct`, and normalization layer stay frozen during measurement.

### Dataset structure

See [`datasets/README.md`](datasets/README.md).

| Split | Role |
| --- | --- |
| `datasets/development/` | Regression fixtures (`meal.jpg`). Not held-out. |
| `datasets/evaluation/` | Unseen images for generalization. Currently empty. |

Annotations support food/non-food, cuisine, main dish, canonical IDs, multi-item roles (main/side/garnish), visible vs ambiguous ingredients, and acceptable alternate labels for ambiguous photos. Supported formats: JPG, JPEG, PNG, WebP.

**Leakage prevention:** annotations are scored offline only. They are never injected into recognition prompts. Do not move evaluation images into development after prompt iteration.

### Adding evaluation images

1. Copy images into `datasets/evaluation/images/`.
2. Add entries using `datasets/templates/annotation_template.json`.
3. Prefer canonical IDs from `knowledge/persian_foods.json`.
4. Validate without calling the model:

```bash
python evaluate_vision.py --dataset evaluation --dry-run
```

### Evaluation commands

```bash
# Dry-run / annotation check (development fixture)
python evaluate_vision.py --dataset development --dry-run

# Score development regression set with config C (1024 / 8192)
python evaluate_vision.py --dataset development --configs C --warmup

# Compare A–D on the same annotated images (when enough labels exist)
python evaluate_vision.py --dataset evaluation --configs all --warmup

# Resume interrupted runs (default); force rerun:
python evaluate_vision.py --dataset evaluation --configs C --force

# Limit images / repeat runs
python evaluate_vision.py --dataset development --limit 1 --runs 2
```

Reports are written under `benchmarks/reports/<split>_<timestamp>/`:

| Artifact | Contents |
| --- | --- |
| `evaluation_summary.json` | Aggregated measured metrics (null = not measured) |
| `per_image_results.json` | Per-image scores + predictions |
| `confusion_matrix.csv` | Main-dish confusion when IDs exist |
| `evaluation_report.md` | Human-readable report |
| `errors.json` | Failures that did not abort the run |
| `configuration.json` | Model, prompt/knowledge hashes, dataset stats |

Predictions are cached in `benchmarks/predictions/` by image content hash plus model/prompt/config fingerprints. Completed cache entries are reused unless `--force` is set. Execution is sequential by default.

### Benchmark configurations

| Config | Image size | Context |
| --- | --- | --- |
| A | 768 | 4096 |
| B | 1024 | 4096 |
| C | 1024 | 8192 |
| D | 1280 | 8192 |

Keep all other settings constant. Do **not** pick a production configuration from `meal.jpg` alone. When both raw and normalized payloads are available, reports compare them to quantify the normalization layer.

### Metric definitions

| Family | What is measured |
| --- | --- |
| Food detection | Accuracy / precision / recall / F1 for food vs non-food |
| Main dish | Exact canonical ID accuracy, alias-aware accuracy, unknown rate, per-category accuracy, confusion matrix |
| Multi-item | TP/FP/FN, precision/recall/F1, missing sides/garnishes, duplicates |
| Ingredients | Visible recall when GT exists; unannotated predicted ingredients are **not** auto-counted as hallucinations |
| Reliability | Valid JSON, schema validation, timeouts, errors, semantic warning rate |
| Performance | Mean/median/P95 latency, cold vs warm, load / prompt-eval / generation / normalization time, tokens/sec |

Missing metrics are reported as `null` / `N/A`, never as zero success.

### Interpreting results

- Measured values are empirical on the annotated set; they are not target KPIs.
- Development scores on `meal.jpg` are regression checks, not generalization proof.
- Prefer held-out `evaluation/` results with broad category coverage before changing production defaults.
- Compare raw vs normalized summaries to see post-processing contribution without extra model calls.

### Single-image latency matrix

`benchmark_vision.py` remains available for quick latency sweeps on one image:

```bash
python benchmark_vision.py --image meal.jpg --runs 1
python benchmark_vision.py --quick --image meal.jpg
```

Legacy provisional labels in `tests/ground_truth.json` are evaluation-only and are not injected into prompts.

## Tests

Unit tests mock Ollama and do not load the vision model:

```bash
python -m unittest tests.test_vision tests.test_normalizer tests.test_evaluation -v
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
