"""Offline evaluation metrics for food recognition predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from evaluation.matching import (
    ingredient_mentioned,
    main_dish_matches,
    names_match,
    normalize_text,
    resolve_canonical_id,
)
from evaluation.schema import ImageAnnotation


def precision_recall(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> dict[str, float | None]:
    """Compute precision, recall, and F1; missing denominators stay None."""
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else None
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else None
    )
    return {
        "precision": _round_or_none(precision),
        "recall": _round_or_none(recall),
        "f1": f1_score(precision, recall),
    }


def f1_score(
    precision: float | None,
    recall: float | None,
) -> float | None:
    """Harmonic mean of precision and recall."""
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return _round_or_none(2 * precision * recall / (precision + recall))


def _round_or_none(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def evaluate_food_detection(
    recognition: dict[str, Any],
    annotation: ImageAnnotation,
) -> dict[str, Any]:
    """Binary food vs non-food comparison for one image."""
    predicted = bool(recognition.get("is_food"))
    expected = bool(annotation.is_food)
    return {
        "expected_is_food": expected,
        "predicted_is_food": predicted,
        "correct": predicted == expected,
    }


def evaluate_main_dish(
    recognition: dict[str, Any],
    annotation: ImageAnnotation,
) -> dict[str, Any]:
    """Main-dish exact and alias-aware accuracy for one image."""
    if not annotation.is_food:
        predicted_food = bool(recognition.get("is_food"))
        return {
            "applicable": True,
            "expected": None,
            "predicted_en": recognition.get("dish_name_en"),
            "predicted_fa": recognition.get("dish_name_fa"),
            "exact_canonical_match": None,
            "alias_aware_match": not predicted_food,
            "unknown_predicted": _is_unknown_dish(recognition),
            "notes": "Non-food image; main dish scored via is_food",
        }

    expected = annotation.expected_main_dish
    acceptable = [
        option.model_dump()
        for option in annotation.acceptable_main_dishes
    ]
    if expected is None and not acceptable:
        return {
            "applicable": False,
            "expected": None,
            "predicted_en": recognition.get("dish_name_en"),
            "predicted_fa": recognition.get("dish_name_fa"),
            "exact_canonical_match": None,
            "alias_aware_match": None,
            "unknown_predicted": _is_unknown_dish(recognition),
            "notes": "No main-dish ground truth for this image",
        }

    expected_en = expected.name_en if expected else ""
    expected_fa = expected.name_fa if expected else ""
    expected_id = expected.canonical_id if expected else None

    alias_ok = main_dish_matches(
        recognition,
        expected_en=expected_en,
        expected_fa=expected_fa,
        expected_id=expected_id,
        acceptable=acceptable,
    )

    pred_en = str(recognition.get("dish_name_en") or "")
    pred_fa = str(recognition.get("dish_name_fa") or "")
    pred_id = resolve_canonical_id(pred_en, pred_fa)
    exact = False
    if expected_id and pred_id:
        exact = pred_id == expected_id
    elif expected_en:
        exact = normalize_text(pred_en) == normalize_text(expected_en)

    category = annotation.category
    if expected_id and not category:
        category = _category_for_id(expected_id)

    return {
        "applicable": True,
        "expected": {
            "name_en": expected_en or None,
            "name_fa": expected_fa or None,
            "canonical_id": expected_id,
            "acceptable": acceptable,
        },
        "predicted_en": pred_en or None,
        "predicted_fa": pred_fa or None,
        "predicted_canonical_id": pred_id,
        "exact_canonical_match": exact,
        "alias_aware_match": alias_ok,
        "unknown_predicted": _is_unknown_dish(recognition),
        "category": category,
    }


def evaluate_multi_item(
    recognition: dict[str, Any],
    annotation: ImageAnnotation,
) -> dict[str, Any]:
    """Set-based multi-item precision/recall against annotated items."""
    expected_items = list(annotation.expected_items)
    if not annotation.is_food:
        predicted_items = recognition.get("items") or []
        return {
            "applicable": True,
            "true_positives": 0 if predicted_items else 1,
            "false_positives": len(predicted_items),
            "false_negatives": 0,
            "matched_expected": [],
            "missing_items": [],
            "unexpected_items": [
                str(item.get("name_en") or item.get("name_fa") or "")
                for item in predicted_items
            ],
            "missing_side_dishes": [],
            "missing_garnishes": [],
            "duplicate_food_items": _duplicate_predicted_names(recognition),
            **precision_recall(
                0 if predicted_items else 1,
                len(predicted_items),
                0,
            ),
        }

    if not expected_items:
        return {
            "applicable": False,
            "true_positives": None,
            "false_positives": None,
            "false_negatives": None,
            "matched_expected": [],
            "missing_items": [],
            "unexpected_items": [],
            "missing_side_dishes": [],
            "missing_garnishes": [],
            "duplicate_food_items": _duplicate_predicted_names(recognition),
            "precision": None,
            "recall": None,
            "f1": None,
            "notes": "No expected_items annotated",
        }

    predicted = list(recognition.get("items") or [])
    matched_expected: list[str] = []
    missing: list[dict[str, Any]] = []
    used_pred: set[int] = set()

    for expected in expected_items:
        found_index: int | None = None
        for index, item in enumerate(predicted):
            if index in used_pred:
                continue
            if names_match(
                str(item.get("name_en") or ""),
                str(item.get("name_fa") or ""),
                expected.name_en,
                expected.name_fa,
                resolve_canonical_id(
                    str(item.get("name_en") or ""),
                    str(item.get("name_fa") or ""),
                ),
                expected.canonical_id,
            ):
                found_index = index
                break
            for alias in item.get("alternative_names") or []:
                if names_match(
                    str(alias),
                    "",
                    expected.name_en,
                    expected.name_fa,
                    resolve_canonical_id(str(alias), ""),
                    expected.canonical_id,
                ):
                    found_index = index
                    break
            if found_index is not None:
                break

        label = expected.name_en or expected.name_fa or expected.canonical_id
        if found_index is None:
            missing.append({
                "name_en": expected.name_en,
                "name_fa": expected.name_fa,
                "canonical_id": expected.canonical_id,
                "role": expected.role,
            })
        else:
            used_pred.add(found_index)
            matched_expected.append(str(label))

    unexpected: list[str] = []
    for index, item in enumerate(predicted):
        if index in used_pred:
            continue
        unexpected.append(
            str(item.get("name_en") or item.get("name_fa") or f"item_{index}")
        )

    # Explicitly banned names count as false positives even if matched.
    for banned in annotation.unexpected_item_names_en:
        for item in predicted:
            if names_match(
                str(item.get("name_en") or ""),
                str(item.get("name_fa") or ""),
                banned,
                "",
            ):
                if banned not in unexpected:
                    unexpected.append(banned)

    tp = len(matched_expected)
    fn = len(missing)
    fp = len(unexpected)
    rates = precision_recall(tp, fp, fn)

    missing_sides = [
        row["name_en"] or row["name_fa"]
        for row in missing
        if row.get("role") == "side"
    ]
    missing_garnishes = [
        row["name_en"] or row["name_fa"]
        for row in missing
        if row.get("role") == "garnish"
    ]

    return {
        "applicable": True,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "matched_expected": matched_expected,
        "missing_items": missing,
        "unexpected_items": unexpected,
        "missing_side_dishes": missing_sides,
        "missing_garnishes": missing_garnishes,
        "duplicate_food_items": _duplicate_predicted_names(recognition),
        **rates,
    }


def evaluate_ingredients(
    recognition: dict[str, Any],
    annotation: ImageAnnotation,
) -> dict[str, Any]:
    """Visible-ingredient metrics when ground truth exists."""
    visible_gt = [
        value.strip()
        for value in annotation.visible_ingredients
        if value and value.strip()
    ]
    ambiguous = {
        normalize_text(value)
        for value in annotation.ambiguous_ingredients
        if value
    }

    if not visible_gt:
        return {
            "applicable": False,
            "precision": None,
            "recall": None,
            "f1": None,
            "matched": [],
            "missing_visible": [],
            "unsupported_claims": None,
            "visible_inferred_errors": None,
            "notes": (
                "Ingredient metrics skipped: no visible_ingredients "
                "ground truth"
            ),
        }

    matched: list[str] = []
    missing: list[str] = []
    for ingredient in visible_gt:
        if normalize_text(ingredient) in ambiguous:
            continue
        if ingredient_mentioned(recognition, ingredient):
            matched.append(ingredient)
        else:
            missing.append(ingredient)

    predicted_visible: list[str] = []
    for item in recognition.get("items") or []:
        for value in item.get("visible_ingredients") or []:
            predicted_visible.append(str(value))

    # Unsupported claims are only scored when GT provides a closed set
    # of visible ingredients; ambiguous entries are ignored rather than
    # treated as hallucinations.
    unsupported: list[str] = []
    gt_keys = {normalize_text(value) for value in visible_gt}
    gt_keys |= ambiguous
    for claim in predicted_visible:
        key = normalize_text(claim)
        if not key:
            continue
        if any(key in gt or gt in key for gt in gt_keys if gt):
            continue
        # Conservative: do not auto-count unannotated claims.
        # Only flag when the annotation marks unexpected item bans that
        # also appear as ingredient phrases.
        continue

    visible_inferred_errors: list[str] = []
    for item in recognition.get("items") or []:
        for value in item.get("inferred_ingredients") or []:
            text = str(value)
            if any(
                normalize_text(text) == normalize_text(gt)
                or normalize_text(gt) in normalize_text(text)
                for gt in visible_gt
            ):
                visible_inferred_errors.append(
                    f"Visible GT ingredient listed as inferred: {text}"
                )

    tp = len(matched)
    fn = len(missing)
    # Precision over predicted visible is intentionally omitted unless
    # annotations are exhaustive. Report recall against annotated visibles.
    recall = _safe_rate(tp, tp + fn)

    return {
        "applicable": True,
        "matched": matched,
        "missing_visible": missing,
        "unsupported_claims": unsupported if unsupported else [],
        "visible_inferred_errors": visible_inferred_errors,
        "precision": None,
        "recall": recall,
        "f1": None,
        "notes": (
            "Visible-ingredient precision is omitted unless annotations "
            "are exhaustive; unannotated predicted ingredients are not "
            "counted as hallucinations."
        ),
    }


def evaluate_reliability(
    *,
    recognition: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
    error: str | None,
    schema_valid: bool | None,
    timed_out: bool = False,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Output reliability signals for one prediction attempt."""
    semantic_warnings = []
    if metrics:
        semantic_warnings = list(metrics.get("semantic_warnings") or [])

    invalid_alts: list[str] = []
    if diagnostics:
        for row in diagnostics.get("rejected_alternative_names") or []:
            if isinstance(row, dict):
                item = row.get("item") or ""
                alias = row.get("alias") or ""
                reason = row.get("reason") or "rejected"
                invalid_alts.append(f"{item}: {alias} ({reason})")
            else:
                invalid_alts.append(str(row))
    elif metrics:
        for value in metrics.get("rejected_alternative_names") or []:
            invalid_alts.append(str(value))

    persian_consistency_issues: list[str] = []
    if recognition:
        for item in recognition.get("items") or []:
            name_en = str(item.get("name_en") or "")
            name_fa = str(item.get("name_fa") or "")
            en_id = resolve_canonical_id(name_en, "")
            fa_id = resolve_canonical_id("", name_fa)
            if en_id and fa_id and en_id != fa_id:
                persian_consistency_issues.append(
                    f"{name_en!r} / {name_fa!r} resolve to different IDs"
                )

    return {
        "json_valid": bool(metrics.get("json_valid")) if metrics else False,
        "schema_valid": schema_valid,
        "timed_out": timed_out,
        "error": error,
        "semantic_warning_count": len(semantic_warnings),
        "semantic_warnings": semantic_warnings,
        "invalid_alternative_names": invalid_alts,
        "invalid_alternative_name_count": len(invalid_alts),
        "persian_translation_issues": persian_consistency_issues,
    }


def evaluate_performance(
    metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract latency/token fields; absent values remain None."""
    if not metrics:
        return {
            "total_seconds": None,
            "load_seconds": None,
            "prompt_eval_seconds": None,
            "eval_seconds": None,
            "tokens_per_second": None,
            "normalization_seconds": None,
            "vision_seconds": None,
            "cold_start": None,
        }
    return {
        "total_seconds": metrics.get("total_seconds"),
        "load_seconds": metrics.get("load_seconds"),
        "prompt_eval_seconds": metrics.get("prompt_eval_seconds"),
        "eval_seconds": metrics.get("eval_seconds"),
        "tokens_per_second": metrics.get("tokens_per_second"),
        "normalization_seconds": metrics.get("normalization_seconds"),
        "vision_seconds": metrics.get("vision_seconds"),
        "cold_start": metrics.get("cold_start"),
    }


def evaluate_prediction(
    recognition: dict[str, Any] | None,
    annotation: ImageAnnotation,
    *,
    metrics: dict[str, Any] | None = None,
    error: str | None = None,
    schema_valid: bool | None = None,
    timed_out: bool = False,
    label: str = "normalized",
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one recognition payload against one annotation."""
    if recognition is None:
        return {
            "label": label,
            "image_id": annotation.image_id,
            "status": "error",
            "error": error or "Missing recognition payload",
            "food_detection": None,
            "main_dish": None,
            "multi_item": None,
            "ingredients": None,
            "reliability": evaluate_reliability(
                recognition=None,
                metrics=metrics,
                error=error,
                schema_valid=schema_valid,
                timed_out=timed_out,
                diagnostics=diagnostics,
            ),
            "performance": evaluate_performance(metrics),
        }

    return {
        "label": label,
        "image_id": annotation.image_id,
        "status": "ok",
        "error": error,
        "food_detection": evaluate_food_detection(recognition, annotation),
        "main_dish": evaluate_main_dish(recognition, annotation),
        "multi_item": evaluate_multi_item(recognition, annotation),
        "ingredients": evaluate_ingredients(recognition, annotation),
        "reliability": evaluate_reliability(
            recognition=recognition,
            metrics=metrics,
            error=error,
            schema_valid=schema_valid,
            timed_out=timed_out,
            diagnostics=diagnostics,
        ),
        "performance": evaluate_performance(metrics),
    }


def compute_confusion_matrix(
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Build a confusion matrix from (expected, predicted) label pairs."""
    labels: list[str] = sorted({label for pair in pairs for label in pair})
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for expected, predicted in pairs:
        matrix[index[expected]][index[predicted]] += 1
    return {
        "labels": labels,
        "matrix": matrix,
    }


def summarize_evaluations(
    per_image: list[dict[str, Any]],
    *,
    label: str = "normalized",
) -> dict[str, Any]:
    """Aggregate per-image evaluation rows into summary metrics.

    Missing/not-applicable metrics are reported as null, never as zero
    success rates.
    """
    rows = [row for row in per_image if row.get("label") == label]
    if not rows:
        rows = per_image

    total = len(rows)
    failed = [row for row in rows if row.get("status") != "ok"]
    ok_rows = [row for row in rows if row.get("status") == "ok"]

    food_scores = [
        row["food_detection"]["correct"]
        for row in ok_rows
        if row.get("food_detection") is not None
    ]
    food_tp = food_fp = food_fn = food_tn = 0
    for row in ok_rows:
        detection = row.get("food_detection") or {}
        expected = detection.get("expected_is_food")
        predicted = detection.get("predicted_is_food")
        if expected is None or predicted is None:
            continue
        if expected and predicted:
            food_tp += 1
        elif expected and not predicted:
            food_fn += 1
        elif not expected and predicted:
            food_fp += 1
        else:
            food_tn += 1

    main_exact = [
        row["main_dish"]["exact_canonical_match"]
        for row in ok_rows
        if (row.get("main_dish") or {}).get("applicable")
        and row["main_dish"].get("exact_canonical_match") is not None
    ]
    main_alias = [
        row["main_dish"]["alias_aware_match"]
        for row in ok_rows
        if (row.get("main_dish") or {}).get("applicable")
        and row["main_dish"].get("alias_aware_match") is not None
    ]
    unknown_flags = [
        row["main_dish"]["unknown_predicted"]
        for row in ok_rows
        if row.get("main_dish") is not None
    ]

    per_category: dict[str, dict[str, Any]] = {}
    category_buckets: dict[str, list[bool]] = defaultdict(list)
    for row in ok_rows:
        main = row.get("main_dish") or {}
        if not main.get("applicable"):
            continue
        category = main.get("category") or "uncategorized"
        match = main.get("alias_aware_match")
        if match is not None:
            category_buckets[category].append(bool(match))
    for category, values in sorted(category_buckets.items()):
        per_category[category] = {
            "count": len(values),
            "alias_aware_accuracy": _safe_rate(
                sum(1 for value in values if value),
                len(values),
            ),
        }

    confusion_pairs: list[tuple[str, str]] = []
    for row in ok_rows:
        main = row.get("main_dish") or {}
        expected = (main.get("expected") or {}).get("canonical_id")
        predicted = main.get("predicted_canonical_id")
        if expected and predicted:
            confusion_pairs.append((str(expected), str(predicted)))
        elif expected and main.get("predicted_en"):
            confusion_pairs.append(
                (str(expected), str(main["predicted_en"]))
            )

    item_tp = item_fp = item_fn = 0
    item_applicable = 0
    missing_sides = 0
    missing_garnishes = 0
    duplicate_total = 0
    for row in ok_rows:
        multi = row.get("multi_item") or {}
        if not multi.get("applicable"):
            continue
        if multi.get("true_positives") is None:
            continue
        item_applicable += 1
        item_tp += int(multi["true_positives"])
        item_fp += int(multi["false_positives"])
        item_fn += int(multi["false_negatives"])
        missing_sides += len(multi.get("missing_side_dishes") or [])
        missing_garnishes += len(multi.get("missing_garnishes") or [])
        duplicate_total += len(multi.get("duplicate_food_items") or [])

    ingredient_recalls: list[float] = []
    ingredient_applicable = 0
    for row in ok_rows:
        ingredients = row.get("ingredients") or {}
        if not ingredients.get("applicable"):
            continue
        ingredient_applicable += 1
        recall = ingredients.get("recall")
        if recall is not None:
            ingredient_recalls.append(float(recall))

    reliability_rows = [row.get("reliability") or {} for row in rows]
    json_valid_scores = [
        bool(row.get("json_valid")) for row in reliability_rows
    ]
    schema_scores = [
        row.get("schema_valid")
        for row in reliability_rows
        if row.get("schema_valid") is not None
    ]
    timeout_count = sum(
        1 for row in reliability_rows if row.get("timed_out")
    )
    semantic_warning_images = sum(
        1
        for row in reliability_rows
        if int(row.get("semantic_warning_count") or 0) > 0
    )

    cold_times: list[float] = []
    warm_times: list[float] = []
    all_times: list[float] = []
    load_times: list[float] = []
    prompt_times: list[float] = []
    gen_times: list[float] = []
    norm_times: list[float] = []
    tokens: list[float] = []

    for row in rows:
        perf = row.get("performance") or {}
        total_seconds = perf.get("total_seconds")
        if isinstance(total_seconds, (int, float)):
            all_times.append(float(total_seconds))
            if perf.get("cold_start") is True:
                cold_times.append(float(total_seconds))
            elif perf.get("cold_start") is False:
                warm_times.append(float(total_seconds))
        for bucket, key in (
            (load_times, "load_seconds"),
            (prompt_times, "prompt_eval_seconds"),
            (gen_times, "eval_seconds"),
            (norm_times, "normalization_seconds"),
        ):
            value = perf.get(key)
            if isinstance(value, (int, float)):
                bucket.append(float(value))
        tps = perf.get("tokens_per_second")
        if isinstance(tps, (int, float)):
            tokens.append(float(tps))

    common_errors = _common_errors(ok_rows)

    return {
        "label": label,
        "dataset_size": total,
        "evaluated_image_count": len(ok_rows),
        "failed_image_count": len(failed),
        "food_detection": {
            "accuracy": _safe_rate(
                sum(1 for value in food_scores if value),
                len(food_scores),
            ),
            "precision": _safe_rate(food_tp, food_tp + food_fp),
            "recall": _safe_rate(food_tp, food_tp + food_fn),
            "f1": f1_score(
                _safe_rate(food_tp, food_tp + food_fp),
                _safe_rate(food_tp, food_tp + food_fn),
            ),
            "true_positives": food_tp,
            "false_positives": food_fp,
            "false_negatives": food_fn,
            "true_negatives": food_tn,
            "sample_count": len(food_scores),
        },
        "main_dish": {
            "exact_canonical_accuracy": _safe_rate(
                sum(1 for value in main_exact if value),
                len(main_exact),
            ),
            "alias_aware_accuracy": _safe_rate(
                sum(1 for value in main_alias if value),
                len(main_alias),
            ),
            "unknown_classification_rate": _safe_rate(
                sum(1 for value in unknown_flags if value),
                len(unknown_flags),
            ),
            "sample_count_exact": len(main_exact),
            "sample_count_alias": len(main_alias),
            "per_category": per_category or None,
        },
        "multi_item": (
            {
                "true_positives": item_tp,
                "false_positives": item_fp,
                "false_negatives": item_fn,
                **precision_recall(item_tp, item_fp, item_fn),
                "missing_side_dishes": missing_sides,
                "missing_garnishes": missing_garnishes,
                "duplicate_food_items": duplicate_total,
                "sample_count": item_applicable,
            }
            if item_applicable
            else None
        ),
        "ingredients": (
            {
                "mean_visible_recall": (
                    round(
                        sum(ingredient_recalls) / len(ingredient_recalls),
                        4,
                    )
                    if ingredient_recalls
                    else None
                ),
                "sample_count": ingredient_applicable,
                "notes": (
                    "Precision omitted when annotations are not exhaustive"
                ),
            }
            if ingredient_applicable
            else None
        ),
        "reliability": {
            "valid_json_rate": _safe_rate(
                sum(1 for value in json_valid_scores if value),
                len(json_valid_scores),
            ),
            "schema_validation_success_rate": _safe_rate(
                sum(1 for value in schema_scores if value),
                len(schema_scores),
            ),
            "timeout_rate": _safe_rate(timeout_count, total),
            "error_rate": _safe_rate(len(failed), total),
            "semantic_validation_warning_rate": _safe_rate(
                semantic_warning_images,
                len(ok_rows) if ok_rows else 0,
            ),
        },
        "performance": {
            "mean_inference_time": _mean(all_times),
            "median_inference_time": _median(all_times),
            "p95_inference_time": _percentile(all_times, 95),
            "mean_cold_start_time": _mean(cold_times),
            "mean_warm_time": _mean(warm_times),
            "mean_load_seconds": _mean(load_times),
            "mean_prompt_eval_seconds": _mean(prompt_times),
            "mean_generation_seconds": _mean(gen_times),
            "mean_normalization_seconds": _mean(norm_times),
            "mean_tokens_per_second": _mean(tokens),
            "cold_start_sample_count": len(cold_times),
            "warm_sample_count": len(warm_times),
        },
        "confusion_matrix": (
            compute_confusion_matrix(confusion_pairs)
            if confusion_pairs
            else None
        ),
        "common_recognition_errors": common_errors,
    }


def _common_errors(ok_rows: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in ok_rows:
        main = row.get("main_dish") or {}
        if main.get("applicable") and main.get("alias_aware_match") is False:
            expected = (main.get("expected") or {}).get("canonical_id") or (
                (main.get("expected") or {}).get("name_en")
            )
            predicted = main.get("predicted_canonical_id") or main.get(
                "predicted_en"
            )
            counter[f"main:{expected}->{predicted}"] += 1
        multi = row.get("multi_item") or {}
        for missing in multi.get("missing_items") or []:
            name = missing.get("name_en") or missing.get("canonical_id")
            if name:
                counter[f"missing_item:{name}"] += 1
        for unexpected in multi.get("unexpected_items") or []:
            counter[f"unexpected_item:{unexpected}"] += 1
    return [
        {"error": key, "count": count}
        for key, count in counter.most_common(limit)
    ]


def _duplicate_predicted_names(recognition: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for item in recognition.get("items") or []:
        key = resolve_canonical_id(
            str(item.get("name_en") or ""),
            str(item.get("name_fa") or ""),
        ) or normalize_text(str(item.get("name_en") or ""))
        if key:
            keys.append(key)
    counts = Counter(keys)
    return [key for key, count in counts.items() if count > 1]


def _is_unknown_dish(recognition: dict[str, Any]) -> bool:
    dish = normalize_text(str(recognition.get("dish_name_en") or ""))
    if not dish:
        return True
    return dish in {"unknown", "n/a", "none", "not food", "non food"}


def _category_for_id(canonical_id: str) -> str | None:
    from evaluation.schema import CATEGORY_COVERAGE

    for category, ids in CATEGORY_COVERAGE.items():
        if canonical_id in ids:
            return category
    return None


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 4)
    return round((ordered[mid - 1] + ordered[mid]) / 2, 4)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (percentile / 100) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 4)
