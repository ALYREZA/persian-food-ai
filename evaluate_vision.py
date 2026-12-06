"""Scientific evaluation harness for Persian Food AI recognition.

Runs held-out or development annotations through the frozen V3.1
recognition pipeline. Ground-truth labels are never injected into prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.cache import (
    build_run_fingerprint,
    file_sha256,
    load_cached_prediction,
    prediction_cache_key,
    save_cached_prediction,
)
from evaluation.dataset import (
    annotation_stats,
    ensure_dataset_layout,
    load_split,
)
from evaluation.metrics import evaluate_prediction, summarize_evaluations
from evaluation.reports import write_full_report_bundle
from evaluation.schema import ImageAnnotation
from qwen_vision import (
    KNOWLEDGE_PATH,
    PROMPT_PATH,
    VisionConfig,
    get_last_diagnostics,
    load_config,
    parse_recognition,
    recognize_food_with_metrics,
)


MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = MODULE_DIR / "benchmarks" / "reports"
DEFAULT_PREDICTIONS_DIR = MODULE_DIR / "benchmarks" / "predictions"
DEFAULT_LOGS_DIR = MODULE_DIR / "benchmarks" / "logs"

DEFAULT_CONFIGS = [
    {"name": "A", "image_size": 768, "num_ctx": 4096},
    {"name": "B", "image_size": 1024, "num_ctx": 4096},
    {"name": "C", "image_size": 1024, "num_ctx": 8192},
    {"name": "D", "image_size": 1280, "num_ctx": 8192},
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Qwen3-VL recognition on annotated datasets "
            "(labels never sent to the model)"
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("development", "evaluation"),
        default="development",
        help="Dataset split to evaluate (default: development)",
    )
    parser.add_argument(
        "--dataset-root",
        default=str(MODULE_DIR / "datasets"),
        help="Root datasets/ directory",
    )
    parser.add_argument(
        "--annotations",
        default=None,
        help="Optional explicit annotations.json path",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Report output directory (default: benchmarks/reports/<stamp>)",
    )
    parser.add_argument(
        "--predictions-dir",
        default=str(DEFAULT_PREDICTIONS_DIR),
        help="Prediction cache directory",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Vision model (default: VISION_MODEL / qwen3-vl:4b-instruct)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Single image size; omit to use --configs matrix",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Single context window; omit to use --configs matrix",
    )
    parser.add_argument(
        "--configs",
        choices=("all", "default", "A", "B", "C", "D", "custom"),
        default="default",
        help=(
            "Configuration matrix. 'default' = current production-like "
            "1024/8192 (C). 'all' = A–D. Use --image-size/--num-ctx for custom."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repeated runs per image/config (default: 1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of images",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one discarded warm-up inference before scoring",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore prediction cache and rerun inferences",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not reuse cached predictions (alias of --force)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset/annotations only; no model calls",
    )
    parser.add_argument(
        "--compare-raw",
        action="store_true",
        default=True,
        help="Also score pre-normalization predictions (default: true)",
    )
    parser.add_argument(
        "--no-compare-raw",
        action="store_false",
        dest="compare_raw",
        help="Skip raw vs normalized comparison",
    )
    return parser.parse_args(argv)


def select_configs(
    args: argparse.Namespace,
    base: VisionConfig,
) -> list[dict[str, Any]]:
    if args.image_size is not None or args.num_ctx is not None:
        return [{
            "name": "custom",
            "image_size": args.image_size or base.image_size,
            "num_ctx": args.num_ctx or base.num_ctx,
        }]
    if args.configs == "all":
        return list(DEFAULT_CONFIGS)
    if args.configs in {"A", "B", "C", "D"}:
        return [
            cfg for cfg in DEFAULT_CONFIGS if cfg["name"] == args.configs
        ]
    # default → production-like C
    return [cfg for cfg in DEFAULT_CONFIGS if cfg["name"] == "C"]


def _is_timeout_error(message: str | None) -> bool:
    if not message:
        return False
    lowered = message.lower()
    return "timeout" in lowered or "timed out" in lowered


def run_inference(
    *,
    image_path: Path,
    config: VisionConfig,
    compare_raw: bool,
) -> dict[str, Any]:
    """Run one recognition call and capture raw + normalized payloads."""
    started = time.perf_counter()
    # Always enable diagnostics so rejected aliases are measurable (V4-04).
    recognition, metrics = recognize_food_with_metrics(
        image_path,
        config=config,
        stream_to_stderr=False,
        allow_correction=True,
        enable_diagnostics=True,
    )
    diagnostics = get_last_diagnostics()
    raw_payload = None
    if diagnostics:
        raw_payload = diagnostics.get("parsed_before_normalization")
    elif compare_raw:
        raw_payload = None

    schema_valid = True
    try:
        parse_recognition(json.dumps(recognition))
    except Exception:
        schema_valid = False

    metrics_payload = asdict(metrics)
    if diagnostics:
        metrics_payload["rejected_alternative_names"] = list(
            diagnostics.get("rejected_alternative_names") or []
        )

    return {
        "status": "ok",
        "error": None,
        "timed_out": False,
        "recognition_normalized": recognition,
        "recognition_raw": raw_payload,
        "diagnostics": diagnostics,
        "metrics": metrics_payload,
        "schema_valid": schema_valid,
        "wall_seconds": round(time.perf_counter() - started, 4),
        "from_cache": False,
    }


def evaluate_one(
    *,
    annotation: ImageAnnotation,
    image_path: Path,
    config: VisionConfig,
    fingerprints: dict[str, Any],
    cache_dir: Path,
    run_index: int,
    force: bool,
    compare_raw: bool,
) -> dict[str, Any]:
    image_hash = file_sha256(image_path)
    cache_key = prediction_cache_key(
        image_hash=image_hash,
        config_hash=str(fingerprints["config_hash"]),
        prompt_hash=str(fingerprints["prompt_hash"]),
        knowledge_hash=str(fingerprints["knowledge_hash"]),
        run_index=run_index,
    )

    cached = None if force else load_cached_prediction(cache_dir, cache_key)
    if cached is not None and cached.get("status") == "ok":
        prediction = dict(cached)
        prediction["from_cache"] = True
    else:
        try:
            prediction = run_inference(
                image_path=image_path,
                config=config,
                compare_raw=compare_raw,
            )
        except Exception as exc:
            prediction = {
                "status": "error",
                "error": str(exc),
                "timed_out": _is_timeout_error(str(exc)),
                "recognition_normalized": None,
                "recognition_raw": None,
                "metrics": None,
                "schema_valid": False,
                "wall_seconds": None,
                "from_cache": False,
                "traceback": traceback.format_exc(),
            }
        save_cached_prediction(
            cache_dir,
            cache_key,
            {
                **prediction,
                "image_id": annotation.image_id,
                "image_path": str(image_path),
                "image_hash": image_hash,
                "cache_key": cache_key,
                "config": fingerprints["config"],
                "saved_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    metrics = prediction.get("metrics")
    timed_out = bool(prediction.get("timed_out"))
    error = prediction.get("error")

    diagnostics = prediction.get("diagnostics")
    normalized_eval = evaluate_prediction(
        prediction.get("recognition_normalized"),
        annotation,
        metrics=metrics,
        error=error,
        schema_valid=prediction.get("schema_valid"),
        timed_out=timed_out,
        label="normalized",
        diagnostics=diagnostics,
    )
    results = [normalized_eval]

    raw_payload = prediction.get("recognition_raw")
    if compare_raw and prediction.get("status") == "ok":
        # If diagnostics were unavailable, reconstruct raw≈normalized by
        # skipping normalization is not possible; only score raw when present.
        if raw_payload is not None:
            # Ensure raw path is also schema-shaped without re-inference.
            raw_for_score = raw_payload
            try:
                # Keep raw as-is; optionally verify it still parses.
                parse_recognition(json.dumps(raw_payload))
                raw_schema_valid = True
            except Exception:
                raw_schema_valid = False
                # Still attempt scoring if dict-shaped.
            results.append(
                evaluate_prediction(
                    raw_for_score,
                    annotation,
                    metrics=metrics,
                    error=None,
                    schema_valid=raw_schema_valid,
                    timed_out=False,
                    label="raw",
                    diagnostics=None,
                )
            )

    return {
        "image_id": annotation.image_id,
        "image_path": str(image_path),
        "run_index": run_index,
        "from_cache": bool(prediction.get("from_cache")),
        "prediction_status": prediction.get("status"),
        "error": error,
        "cache_key": cache_key,
        "config_name": fingerprints.get("config_name"),
        "evaluations": results,
        "recognition_normalized": prediction.get("recognition_normalized"),
        "recognition_raw": prediction.get("recognition_raw"),
        "metrics": metrics,
    }


def warmup_if_requested(
    *,
    enabled: bool,
    image_path: Path | None,
    config: VisionConfig,
) -> None:
    if not enabled or image_path is None:
        return
    print(
        f"Warm-up inference on {image_path.name}...",
        file=sys.stderr,
        flush=True,
    )
    try:
        recognize_food_with_metrics(
            image_path,
            config=config,
            stream_to_stderr=False,
            allow_correction=False,
            enable_diagnostics=False,
        )
    except Exception as exc:
        print(
            f"Warm-up failed (continuing): {exc}",
            file=sys.stderr,
            flush=True,
        )


def flatten_evaluations(
    image_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for row in image_results:
        for evaluation in row.get("evaluations") or []:
            enriched = dict(evaluation)
            enriched["run_index"] = row.get("run_index")
            enriched["from_cache"] = row.get("from_cache")
            enriched["image_path"] = row.get("image_path")
            flat.append(enriched)
    return flat


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        print("--runs must be >= 1", file=sys.stderr)
        return 1

    ensure_dataset_layout(args.dataset_root)

    try:
        base = load_config()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    model = args.model or base.model
    configs = select_configs(args, base)

    try:
        document, rows = load_split(
            args.dataset,  # type: ignore[arg-type]
            root=args.dataset_root,
            annotations=args.annotations,
            limit=args.limit,
            require_images=not args.dry_run,
        )
    except FileNotFoundError as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        print(
            "Add images under datasets/<split>/images/ and annotate them "
            "in annotations.json. See datasets/README.md.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"Annotation error: {exc}", file=sys.stderr)
        return 1

    stats = annotation_stats(document)
    print(
        f"Split={document.split} annotated={stats['image_count']} "
        f"resolved={len(rows)} model={model} configs={len(configs)}",
        file=sys.stderr,
        flush=True,
    )

    if args.dry_run:
        payload = {
            "dry_run": True,
            "stats": stats,
            "images": [
                {
                    "image_id": annotation.image_id,
                    "image_path": str(image_path),
                    "exists": image_path.is_file(),
                }
                for annotation, image_path in rows
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not rows:
        print(
            "No annotated images available to evaluate. "
            "The evaluation infrastructure is ready; add images first.",
            file=sys.stderr,
        )
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(
        args.output_dir
        or (DEFAULT_OUTPUT_ROOT / f"{args.dataset}_{stamp}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = Path(args.predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = DEFAULT_LOGS_DIR
    logs_dir.mkdir(parents=True, exist_ok=True)

    force = bool(args.force or args.no_resume)
    all_image_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    config_summaries: list[dict[str, Any]] = []

    first_image = rows[0][1]

    for cfg in configs:
        vision_config = VisionConfig(
            model=model,
            image_size=int(cfg["image_size"]),
            num_ctx=int(cfg["num_ctx"]),
            num_predict=base.num_predict,
            temperature=base.temperature,
            keep_alive=base.keep_alive,
            timeout=base.timeout,
            stream=False,
        )
        fingerprints = build_run_fingerprint(
            model=vision_config.model,
            image_size=vision_config.image_size,
            num_ctx=vision_config.num_ctx,
            num_predict=vision_config.num_predict,
            temperature=vision_config.temperature,
            prompt_path=PROMPT_PATH,
            knowledge_path=KNOWLEDGE_PATH,
        )
        fingerprints["config_name"] = cfg["name"]

        print(
            f"\n=== Config {cfg['name']}: "
            f"size={cfg['image_size']} ctx={cfg['num_ctx']} ===",
            file=sys.stderr,
            flush=True,
        )

        warmup_if_requested(
            enabled=args.warmup,
            image_path=first_image,
            config=vision_config,
        )

        config_results: list[dict[str, Any]] = []
        for annotation, image_path in rows:
            for run_index in range(1, args.runs + 1):
                print(
                    f"Evaluating {annotation.image_id} "
                    f"run={run_index}...",
                    file=sys.stderr,
                    flush=True,
                )
                row = evaluate_one(
                    annotation=annotation,
                    image_path=image_path,
                    config=vision_config,
                    fingerprints=fingerprints,
                    cache_dir=predictions_dir,
                    run_index=run_index,
                    force=force,
                    compare_raw=args.compare_raw,
                )
                row["config"] = {
                    "name": cfg["name"],
                    "model": model,
                    "image_size": cfg["image_size"],
                    "num_ctx": cfg["num_ctx"],
                }
                config_results.append(row)
                all_image_results.append(row)

                if row.get("prediction_status") != "ok":
                    errors.append({
                        "image_id": annotation.image_id,
                        "config": cfg["name"],
                        "run_index": run_index,
                        "error": row.get("error"),
                    })
                    print(
                        f"  error: {row.get('error')}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    cache_flag = "cache" if row.get("from_cache") else "fresh"
                    print(
                        f"  ok ({cache_flag})",
                        file=sys.stderr,
                        flush=True,
                    )

        flat = flatten_evaluations(config_results)
        summary = summarize_evaluations(flat, label="normalized")
        raw_summary = (
            summarize_evaluations(flat, label="raw")
            if args.compare_raw
            else None
        )
        configuration = {
            "model": model,
            "model_version": model,
            "config_name": cfg["name"],
            "image_size": cfg["image_size"],
            "num_ctx": cfg["num_ctx"],
            "num_predict": vision_config.num_predict,
            "temperature": vision_config.temperature,
            "prompt_path": str(PROMPT_PATH),
            "prompt_hash": fingerprints["prompt_hash"],
            "knowledge_path": str(KNOWLEDGE_PATH),
            "knowledge_hash": fingerprints["knowledge_hash"],
            "dataset_split": document.split,
            "dataset_path": str(
                Path(args.annotations)
                if args.annotations
                else Path(args.dataset_root) / args.dataset / "annotations.json"
            ),
            "dataset_stats": stats,
            "runs": args.runs,
            "limit": args.limit,
            "warmup": args.warmup,
            "compare_raw": args.compare_raw,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        config_output = output_dir / f"config_{cfg['name']}"
        write_full_report_bundle(
            config_output,
            configuration=configuration,
            per_image_results=config_results,
            summary=summary,
            raw_summary=raw_summary,
            errors=[
                err for err in errors if err.get("config") == cfg["name"]
            ],
        )
        config_summaries.append({
            "config": configuration,
            "summary": summary,
            "raw_summary": raw_summary,
            "output_dir": str(config_output),
        })

    comparison_path = output_dir / "configuration_comparison.json"
    comparison_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "configs": [
                    {
                        "name": row["config"]["config_name"],
                        "image_size": row["config"]["image_size"],
                        "num_ctx": row["config"]["num_ctx"],
                        "main_dish_alias_aware_accuracy": (
                            (row["summary"].get("main_dish") or {}).get(
                                "alias_aware_accuracy"
                            )
                        ),
                        "multi_item_f1": (
                            (row["summary"].get("multi_item") or {}).get("f1")
                            if row["summary"].get("multi_item")
                            else None
                        ),
                        "mean_inference_time": (
                            (row["summary"].get("performance") or {}).get(
                                "mean_inference_time"
                            )
                        ),
                        "valid_json_rate": (
                            (row["summary"].get("reliability") or {}).get(
                                "valid_json_rate"
                            )
                        ),
                        "evaluated_image_count": row["summary"].get(
                            "evaluated_image_count"
                        ),
                        "output_dir": row["output_dir"],
                    }
                    for row in config_summaries
                ],
                "notes": [
                    "Do not select a production configuration from a "
                    "single image or an under-powered dataset.",
                    "Null metrics mean not measured, not zero.",
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Top-level convenience copies from the last (or only) config.
    if len(config_summaries) == 1:
        only = config_summaries[0]
        write_full_report_bundle(
            output_dir,
            configuration=only["config"],
            per_image_results=all_image_results,
            summary=only["summary"],
            raw_summary=only["raw_summary"],
            errors=errors,
        )
    else:
        (output_dir / "evaluation_summary.json").write_text(
            json.dumps(
                {
                    "configs": [
                        {
                            "name": row["config"]["config_name"],
                            "summary": row["summary"],
                            "raw_summary": row["raw_summary"],
                        }
                        for row in config_summaries
                    ]
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (output_dir / "errors.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output_dir / "per_image_results.json").write_text(
            json.dumps(all_image_results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    log_path = logs_dir / f"evaluate_{stamp}.log"
    log_path.write_text(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "configs": [cfg["name"] for cfg in configs],
                "images": len(rows),
                "errors": len(errors),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps({
        "output_dir": str(output_dir),
        "evaluated_images": len(rows),
        "configs": [cfg["name"] for cfg in configs],
        "failed": len(errors),
        "comparison": str(comparison_path),
    }, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    sys.exit(main())
