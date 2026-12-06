# Datasets

Offline annotations for Persian Food AI recognition evaluation.

**Annotations are never sent to the vision model.** They are used only by `evaluate_vision.py` after inference.

## Layout

```text
datasets/
├── development/
│   ├── images/           # Regression / prompt-dev fixtures
│   └── annotations.json
├── evaluation/
│   ├── images/           # Held-out images only
│   └── annotations.json
├── templates/
│   └── annotation_template.json
└── README.md
```

| Split | Purpose |
| --- | --- |
| `development` | Prompt/regression fixtures such as `meal.jpg`. OK to inspect during debugging. |
| `evaluation` | Held-out images for generalization measurement. Keep disjoint from development. |

## Supported image formats

`.jpg`, `.jpeg`, `.png`, `.webp`

## Annotation fields

| Field | Required | Notes |
| --- | --- | --- |
| `image_id` | yes | Unique within the split |
| `image_path` | yes | Relative path, usually `images/<file>` |
| `is_food` | yes | Food vs non-food |
| `expected_main_dish` | recommended | Canonical ID when available |
| `acceptable_main_dishes` | optional | For genuinely ambiguous images |
| `expected_items` | recommended | Main / side / garnish roles |
| `visible_ingredients` | optional | Only clearly visible items |
| `ambiguous_ingredients` | optional | Possible but uncertain visibles |
| `unexpected_item_names_en` | optional | Hard negatives (e.g. Zereshk Polo) |
| `source` / `license` | optional | Provenance |

Do **not** require annotators to invent hidden recipe ingredients.

Prefer IDs from `knowledge/persian_foods.json` (`ghormeh_sabzi`, `chelow_saffron`, …).

## Target coverage (planned)

The schema supports these categories. **No claim is made that real images exist until they are placed under `images/` and listed in `annotations.json`.**

- Persian stews: Ghormeh Sabzi, Gheymeh, Fesenjan, Karafs, Bademjan
- Rice: Chelow, Zereshk Polo, Baghali Polo, Adas Polo, Tahchin, Loobia Polo, Sabzi Polo
- Kebabs: Koobideh, Joojeh Kabab, Barg, Chenjeh
- Other Persian: Ash Reshteh, Abgoosht, Kuku Sabzi, Mirza Ghasemi, Kashk Bademjan, Kotlet, Salad Shirazi
- Breakfasts, mixed meals, international cuisine
- Visually ambiguous dishes, non-food images, poor lighting / unusual angles

## Current contents

| Split | Images present | Notes |
| --- | --- | --- |
| development | `meal.jpg` | Regression fixture only |
| evaluation | *(none yet)* | Empty held-out set |

## Adding images

1. Copy the file into `datasets/evaluation/images/` (or `development/`).
2. Duplicate an entry from `templates/annotation_template.json`.
3. Fill labels carefully; leave unknown fields empty rather than guessing.
4. Validate:

```bash
python evaluate_vision.py --dataset evaluation --dry-run
```

Helper for a stub entry:

```bash
python - <<'PY'
from evaluation.dataset import add_image_stub
add_image_stub("evaluation", "path/to/photo.jpg", cuisine="Persian")
PY
```

## Leakage prevention

- Never put evaluation images in `development/` after they have been used for prompt iteration.
- Never inject annotation JSON into `prompts/recognition.txt` or user prompts.
- Do not tune production settings against `meal.jpg` alone.
- Cache keys use image **content** hashes, not filenames.
