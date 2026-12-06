# V4 KPI calibration

Provisional roadmap targets are **not** acceptance gates until measured on a diverse held-out set.

## Provisional targets (pre-measurement)

| Metric | Provisional target |
| --- | --- |
| Food detection accuracy | ≥ 95% |
| Persian main dish accuracy | ≥ 85% |
| Food item precision | ≥ 90% |
| Food item recall | ≥ 85% |
| Valid JSON rate | ≥ 99% |
| Canonical naming consistency | ≥ 99% for known IDs |
| Unsupported ingredient rate | ≤ 5% |

## Calibration process

1. Freeze V3.1 recognition (prompt, knowledge injection policy, normalizer, model).
2. Run `python evaluate_vision.py --dataset evaluation --configs all --warmup`.
3. Record measured values from `benchmarks/reports/*/evaluation_summary.json`.
4. Replace provisional targets with calibrated gates in this file.
5. Do not retune prompts solely to hit unmeasured KPIs on `meal.jpg`.

## Current seed baseline status

- Seed evaluation set construction started with licensed Wikimedia food images + synthetic non-food controls.
- Full A–D baseline numbers must be pasted here after the first complete seed evaluation report lands under `benchmarks/reports/`.
- Until then, treat all provisional percentages as **aspirational engineering goals**.

## Regression gate (development)

- `datasets/development` fixture `meal.jpg` must continue to recognize Ghormeh Sabzi as main dish under config C after any non-frozen experiment branch merges.
