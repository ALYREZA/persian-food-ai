# Persian Food AI

Analyze a meal photo: identify Iranian/Persian dishes (and other cuisines) with a vision LLM, then estimate calories and macros with CalorieK.

## Pipeline

1. **Recognition** — [Qwen3-VL 2B](https://ollama.com/library/qwen3-vl) via [Ollama](https://ollama.com) returns structured JSON (Persian + English names, ingredients, cooking method).
2. **Nutrition** — [CalorieK](https://huggingface.co/Dralkh/CalorieK) (SigLIP2 vision + nutrition head) estimates calories, weight, protein, carbs, and fat for the whole image.
3. **Validation** — cross-checks predicted calories against macros (`4P + 4C + 9F`) and flags large mismatches.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally
- Vision model:

```bash
ollama pull qwen3-vl:2b
```

- GPU optional (`cuda` / `mps`); CPU works but is slower for CalorieK

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install ollama pydantic torch torchvision transformers pillow huggingface_hub
```

CalorieK weights download from Hugging Face on first run (`Dralkh/CalorieK`).

## Usage

Full pipeline (recognition + nutrition → JSON file):

```bash
python main.py meal.jpg
python main.py meal.jpg --output outputs/result.json
python main.py meal.jpg --device mps   # or cpu / cuda
```

Modules alone:

```bash
python qwen_vision.py meal.jpg
python caloriek.py meal.jpg
python test_qwen.py meal.jpg   # writes outputs/diagnostic_results.json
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

## Project layout

```
main.py           # CLI orchestration
qwen_vision.py    # Ollama + Qwen3-VL food recognition
caloriek.py       # CalorieK nutrition estimator
test_qwen.py      # Prompt diagnostics
meal.jpg          # Sample image
outputs/          # result + diagnostic JSON
```

## Limitations

- Portions are visual estimates only.
- Hidden oils and sauces are often missed.
- Persian-cuisine recognition is prompted, not formally validated.
- Nutrition is for the **whole image**, not per dish item.
