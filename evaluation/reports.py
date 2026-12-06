"""Evaluation report writers."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: Any) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return file_path


def write_confusion_matrix_csv(
    path: str | Path,
    confusion: dict[str, Any] | None,
) -> Path | None:
    if not confusion or not confusion.get("labels"):
        return None
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(confusion["labels"])
    matrix = confusion["matrix"]
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["expected\\predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])
    return file_path


def write_evaluation_report_md(
    path: str | Path,
    *,
    configuration: dict[str, Any],
    summary: dict[str, Any],
    raw_summary: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> Path:
    """Human-readable markdown report. Missing metrics stay marked N/A."""
    lines: list[str] = []
    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(
        f"Generated: {datetime.now(timezone.utc).isoformat()}"
    )
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- Model: `{configuration.get('model')}`")
    lines.append(
        f"- Image size: `{configuration.get('image_size')}`"
    )
    lines.append(f"- Context: `{configuration.get('num_ctx')}`")
    lines.append(
        f"- Prompt hash: `{configuration.get('prompt_hash', 'n/a')[:12]}…`"
        if configuration.get("prompt_hash")
        else "- Prompt hash: N/A"
    )
    lines.append(
        f"- Knowledge hash: `{configuration.get('knowledge_hash', 'n/a')[:12]}…`"
        if configuration.get("knowledge_hash")
        else "- Knowledge hash: N/A"
    )
    lines.append(
        f"- Dataset: `{configuration.get('dataset_path')}`"
    )
    lines.append(
        f"- Evaluated images: "
        f"**{summary.get('evaluated_image_count')}** / "
        f"{summary.get('dataset_size')} "
        f"(failed: {summary.get('failed_image_count')})"
    )
    lines.append("")
    lines.append(
        "Metrics below are **measured**. Target metrics are not implied."
    )
    lines.append("")

    lines.append("## Food detection")
    lines.append("")
    food = summary.get("food_detection") or {}
    lines.extend(_metric_bullets(food, [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("sample_count", "Sample count"),
    ]))
    lines.append("")

    lines.append("## Main dish recognition")
    lines.append("")
    main = summary.get("main_dish") or {}
    lines.extend(_metric_bullets(main, [
        ("exact_canonical_accuracy", "Exact canonical accuracy"),
        ("alias_aware_accuracy", "Alias-aware accuracy"),
        ("unknown_classification_rate", "Unknown classification rate"),
        ("sample_count_alias", "Sample count"),
    ]))
    per_category = main.get("per_category") or {}
    if per_category:
        lines.append("")
        lines.append("### Per-category alias-aware accuracy")
        lines.append("")
        for category, stats in per_category.items():
            lines.append(
                f"- `{category}`: {_fmt(stats.get('alias_aware_accuracy'))} "
                f"(n={stats.get('count')})"
            )
    lines.append("")

    lines.append("## Multi-item recognition")
    lines.append("")
    multi = summary.get("multi_item")
    if multi is None:
        lines.append("- Not measured (insufficient item annotations)")
    else:
        lines.extend(_metric_bullets(multi, [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("missing_side_dishes", "Missing side dishes"),
            ("missing_garnishes", "Missing garnishes"),
            ("duplicate_food_items", "Duplicate food items"),
            ("sample_count", "Sample count"),
        ]))
    lines.append("")

    lines.append("## Ingredient recognition")
    lines.append("")
    ingredients = summary.get("ingredients")
    if ingredients is None:
        lines.append(
            "- Not measured (no visible_ingredients ground truth)"
        )
    else:
        lines.extend(_metric_bullets(ingredients, [
            ("mean_visible_recall", "Mean visible recall"),
            ("sample_count", "Sample count"),
        ]))
        if ingredients.get("notes"):
            lines.append(f"- Note: {ingredients['notes']}")
    lines.append("")

    lines.append("## Output reliability")
    lines.append("")
    reliability = summary.get("reliability") or {}
    lines.extend(_metric_bullets(reliability, [
        ("valid_json_rate", "Valid JSON rate"),
        ("schema_validation_success_rate", "Schema validation success"),
        ("timeout_rate", "Timeout rate"),
        ("error_rate", "Error rate"),
        ("semantic_validation_warning_rate", "Semantic warning rate"),
    ]))
    lines.append("")

    lines.append("## Performance")
    lines.append("")
    performance = summary.get("performance") or {}
    lines.extend(_metric_bullets(performance, [
        ("mean_inference_time", "Mean inference time (s)"),
        ("median_inference_time", "Median inference time (s)"),
        ("p95_inference_time", "P95 inference time (s)"),
        ("mean_cold_start_time", "Mean cold-start time (s)"),
        ("mean_warm_time", "Mean warm time (s)"),
        ("mean_load_seconds", "Mean model load (s)"),
        ("mean_prompt_eval_seconds", "Mean prompt eval (s)"),
        ("mean_generation_seconds", "Mean generation (s)"),
        ("mean_normalization_seconds", "Mean normalization (s)"),
        ("mean_tokens_per_second", "Mean tokens/sec"),
    ]))
    lines.append("")

    if raw_summary is not None:
        lines.append("## Raw vs normalized")
        lines.append("")
        lines.append(
            "Comparison uses the same images/predictions; only the "
            "normalization layer differs."
        )
        lines.append("")
        raw_main = (raw_summary.get("main_dish") or {}).get(
            "alias_aware_accuracy"
        )
        norm_main = (summary.get("main_dish") or {}).get(
            "alias_aware_accuracy"
        )
        raw_multi = (raw_summary.get("multi_item") or {})
        norm_multi = (summary.get("multi_item") or {})
        lines.append(
            f"- Main dish alias-aware: raw={_fmt(raw_main)} / "
            f"normalized={_fmt(norm_main)}"
        )
        lines.append(
            f"- Multi-item F1: raw={_fmt(raw_multi.get('f1') if raw_multi else None)} / "
            f"normalized={_fmt(norm_multi.get('f1') if norm_multi else None)}"
        )
        lines.append("")

    errors = summary.get("common_recognition_errors") or []
    lines.append("## Common recognition errors")
    lines.append("")
    if not errors:
        lines.append("- None recorded for measured images.")
    else:
        for row in errors:
            lines.append(f"- `{row['error']}` × {row['count']}")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    default_limitations = limitations or [
        "Results are only as strong as the annotated dataset size.",
        "Missing metrics mean insufficient labels, not a score of zero.",
        "meal.jpg belongs to the development split and is not held-out.",
        "Ingredient precision is omitted unless annotations are exhaustive.",
        "Do not choose a production configuration from a single image.",
    ]
    for item in default_limitations:
        lines.append(f"- {item}")
    lines.append("")

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(lines), encoding="utf-8")
    return file_path


def write_full_report_bundle(
    output_dir: str | Path,
    *,
    configuration: dict[str, Any],
    per_image_results: list[dict[str, Any]],
    summary: dict[str, Any],
    raw_summary: dict[str, Any] | None,
    errors: list[dict[str, Any]],
) -> dict[str, Path | None]:
    """Write the standard evaluation artifact set."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path | None] = {}
    paths["configuration"] = write_json(
        directory / "configuration.json",
        configuration,
    )
    paths["per_image_results"] = write_json(
        directory / "per_image_results.json",
        per_image_results,
    )
    paths["evaluation_summary"] = write_json(
        directory / "evaluation_summary.json",
        {
            "normalized": summary,
            "raw": raw_summary,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    paths["errors"] = write_json(directory / "errors.json", errors)
    paths["confusion_matrix"] = write_confusion_matrix_csv(
        directory / "confusion_matrix.csv",
        summary.get("confusion_matrix"),
    )
    paths["evaluation_report"] = write_evaluation_report_md(
        directory / "evaluation_report.md",
        configuration=configuration,
        summary=summary,
        raw_summary=raw_summary,
    )
    return paths


def _metric_bullets(
    payload: dict[str, Any],
    fields: list[tuple[str, str]],
) -> list[str]:
    lines: list[str] = []
    for key, label in fields:
        lines.append(f"- {label}: {_fmt(payload.get(key))}")
    return lines


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A (not measured)"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
