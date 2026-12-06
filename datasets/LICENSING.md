# Dataset licensing and acquisition matrix

This document records sources considered for Persian Food AI evaluation images.
No image may enter `datasets/evaluation/` without `source` and `license` fields in
`annotations.json` and a matching row below (or a new approved row).

## Decision rules

1. Prefer original project photographs with explicit contributor consent (`project-local`).
2. Accept third-party images only when redistribution for research/evaluation is clearly allowed.
3. Reject unlicensed web scrapes for any accuracy claim or public release.
4. Keep evaluation images disjoint from development fixtures used for prompt iteration.
5. Record attribution text for every CC / public-domain image.

## Source matrix

| Source | Type | Approx. size | Access | License / terms | Persian dishes? | Decision | Notes |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| Project originals | Photographs | Growing | Local | `project-local` (contributor consent) | Yes | **Accepted** | Preferred core of eval set |
| Development fixture `meal.jpg` | Project fixture | 1 | Local | `project-local` | Yes | Development only | Must not be treated as held-out |
| Wikimedia Commons food photos | Public media | Large | Public API/download | Typically CC BY / CC BY-SA / CC0 / Public Domain | Sparse Persian | **Accepted with attribution** | Use for international, non-food, and clearly licensed Persian plates |
| Roboflow `persian_food_project` | Detection dataset | ~104–250 | Roboflow Universe | Check Universe / project terms before reuse | Yes (limited classes) | **Pending license review** | Do not bulk-import until terms confirmed |
| SSRN / University of Isfahan Persian food dataset (2025) | Research dataset | Unknown | Author/SSRN request | Unknown until provided | Yes | **Pending access + license** | Contact authors; do not assume open download |
| University of Tehran Iranian food YOLO study | Research dataset | Unknown | Author request | Unknown / often not public | Yes | **Pending access** | Detection/segmentation oriented |
| PersianSeeFood (GitHub) | Classification project | Small | GitHub | Images gathered from internet; license unclear | Few classes | **Rejected for eval claims** | Upstream scrape risk |
| Food-101 | Classification | 101k | Academic mirrors | Restricted research use; check terms | No (international) | **Conditional** | International controls only; not for Persian labels |
| Nutrition5k frames | RGB + nutrition | Large | Google research terms | Research license | No | **Conditional** | Nutrition GT / international plates; not Persian specialty labels |
| MM-Food-100K | Crowdsourced nutrition | Large | Dataset terms | Check host terms; labels noisy | Mixed | **Conditional** | Nutrition OOD only; not gold Persian GT |
| `sorenfit/iran-foods-calories` | Nutrition table (no images) | 597 foods | Hugging Face | CC BY 4.0 | N/A (text) | **Accepted for nutrition DB research** | Verify values before production claims |
| Iranian Food Composition Table 2017 | Official FCT | National | EuroFIR FoodEXplorer | Restricted access | N/A (text) | **Pending access** | Preferred authoritative nutrition source when obtainable |
| USDA FoodData Central | Ingredient nutrition | Large | Public | Public domain US gov data | Ingredient-level | **Accepted** | Use for ingredient composition, not whole Persian recipes |
| Unlicensed Instagram / Google Images scrapes | Web scrape | — | — | No redistribution rights | Often | **Rejected** | Never for benchmarks or releases |

## Seed evaluation set policy (V4)

- Seed target: ~40–50 annotated images before scaling toward ~200.
- Allowed in seed without further legal review: `project-local` originals, Wikimedia Commons images with recorded license + attribution, synthetic non-food controls generated for this project (`project-local` / generated).
- Blocked until reviewed: Roboflow Persian set, Isfahan dataset, Tehran YOLO set, any scraped social media images.

## Attribution file

Per-image attribution for third-party media lives in:

- `datasets/evaluation/annotations.json` (`source`, `license` fields)
- `datasets/ATTRIBUTIONS.md` (human-readable credit list)

## Rejected / deferred summary

| Item | Reason |
| --- | --- |
| Anonymous web scrapes | No license, leakage and legal risk |
| PersianSeeFood internet images | Unclear rights chain |
| Roboflow import | Terms not verified yet |
| Isfahan / Tehran research sets | Access and license unknown |

## Acquisition checklist for new images

1. Confirm license allows local research use and redistribution if the repo is shared.
2. Save original URL / photographer / collection name in `source`.
3. Set `license` to a concrete string (`CC-BY-4.0`, `CC0`, `project-local`, …).
4. Add attribution line to `datasets/ATTRIBUTIONS.md` when not project-local.
5. Run duplicate detection (`evaluation.duplicates`) before adding.
6. Validate with `python evaluate_vision.py --dataset evaluation --dry-run`.
