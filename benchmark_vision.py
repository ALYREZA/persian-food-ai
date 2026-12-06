"""Benchmark Qwen3-VL food recognition accuracy and performance."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qwen_vision import (
    VisionConfig,
    load_config,
    recognize_food_with_metrics,
    semantic_validate,
    parse_recognition,
)


MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_GROUND_TRUTH = MODULE_DIR / "tests" / "ground_truth.json"
DEFAULT_OUTPUT_DIR = MODULE_DIR / "benchmarks"

DEFAULT_CONFIGS = [
    {"image_size": 768, "num_ctx": 4096},
    {"image_size": 1024, "num_ctx": 4096},
    {"image_size": 1024, "num_ctx": 8192},
    {"image_size": 1280, "num_ctx": 8192},
]


def load_ground_truth(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_images(
    image: str | None,
    image_dir: str | None,
) -> list[Path]:
    paths: list[Path] = []

    if image:
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        paths.append(path)

    if image_dir:
        directory = Path(image_dir)
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {directory}"
            )
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            paths.extend(sorted(directory.glob(pattern)))

    if not paths:
        default = MODULE_DIR / "meal.jpg"
        if default.is_file():
            paths.append(default)
        else:
            raise FileNotFoundError(
                "No images found. Pass --image or --image-dir."
            )

    # De-duplicate while preserving order.
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _name_matches(candidate: str, expected: str) -> bool:
    left = _normalize(candidate)
    right = _normalize(expected)
    return right in left or left in right


def evaluate_against_ground_truth(
    recognition: dict[str, Any],
    truth: dict[str, Any],
) -> dict[str, Any]:
    """Compare recognition output to provisional ground truth."""
    if not truth:
        return {
            "has_ground_truth": False,
            "main_dish_correct": None,
            "missing_items": [],
            "unexpected_items": [],
            "notes": "No ground truth available for this image",
        }

    items = recognition.get("items") or []
    item_names = [
        str(item.get("name_en", "")) for item in items
    ]
    item_blob = " ".join(
        [
            str(item.get("name_en", "")),
            str(item.get("name_fa", "")),
            " ".join(item.get("visible_ingredients") or []),
        ]
        for item in items
    ).lower()

    main = truth.get("main_dish") or {}
    main_name = main.get("name_en", "")
    main_correct = False
    if main_name:
        dish_en = str(recognition.get("dish_name_en", ""))
        main_correct = _name_matches(dish_en, main_name) or any(
            _name_matches(name, main_name) for name in item_names
        )

    missing: list[str] = []
    for expected in truth.get("expected_item_names_en") or []:
        expected_norm = _normalize(expected)
        rice_names = [
            _normalize(name)
            for name in (truth.get("acceptable_rice_names") or [])
        ]

        if expected_norm in {"chelow", "saffron rice"} or any(
            expected_norm == rice for rice in rice_names
        ):
            rice_ok = any(
                any(
                    token in _normalize(name)
                    for token in (
                        "chelow",
                        "rice",
                        "polo",
                        "saffron",
                        "berenj",
                    )
                )
                for name in item_names
            )
            if not rice_ok:
                missing.append(expected)
            continue

        if expected_norm in {"radish", "dill"}:
            if expected_norm not in item_blob:
                missing.append(expected)
            continue

        found = any(
            _name_matches(name, expected) for name in item_names
        )
        if not found and expected_norm not in item_blob:
            missing.append(expected)

    unexpected: list[str] = []
    for banned in truth.get("unexpected_item_names_en") or []:
        if any(_name_matches(name, banned) for name in item_names):
            unexpected.append(banned)

    return {
        "has_ground_truth": True,
        "main_dish_correct": main_correct,
        "missing_items": missing,
        "unexpected_items": unexpected,
    }


def run_single(
    *,
    image_path: Path,
    config: VisionConfig,
    ground_truth: dict[str, Any],
    run_index: int,
    label: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    status = "ok"
    error: str | None = None
    recognition: dict[str, Any] | None = None
    metrics_data: dict[str, Any] = {}
    evaluation: dict[str, Any] = {
        "has_ground_truth": False,
        "main_dish_correct": None,
        "missing_items": [],
        "unexpected_items": [],
    }

    try:
        recognition, metrics = recognize_food_with_metrics(
            image_path,
            config=config,
            stream_to_stderr=False,
            allow_correction=True,
        )
        metrics_data = asdict(metrics)
        truth = ground_truth.get(image_path.name, {})
        evaluation = evaluate_against_ground_truth(
            recognition,
            truth,
        )
        # Recompute semantic warnings for the saved payload.
        parsed = parse_recognition(json.dumps(recognition))
        metrics_data["semantic_warnings"] = semantic_validate(
            parsed
        )
    except Exception as exc:
        status = "error"
        error = str(exc)
        metrics_data = {
            "total_seconds": round(time.perf_counter() - started, 2),
            "json_valid": False,
            "semantic_warnings": [str(exc)],
            "item_count": 0,
        }

    return {
        "label": label,
        "image": str(image_path),
        "run_index": run_index,
        "status": status,
        "error": error,
        "config": {
            "model": config.model,
            "image_size": config.image_size,
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
            "temperature": config.temperature,
        },
        "metrics": metrics_data,
        "evaluation": evaluation,
        "recognition": recognition,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    executed = [row for row in results if row["status"] == "ok"]
    failed = [row for row in results if row["status"] != "ok"]

    def avg(values: list[float]) -> float | None:
        if not values:
            return None
        return round(sum(values) / len(values), 2)

    main_scores = [
        row["evaluation"]["main_dish_correct"]
        for row in executed
        if row["evaluation"].get("main_dish_correct") is not None
    ]

    return {
        "total_runs": len(results),
        "successful_runs": len(executed),
        "failed_runs": len(failed),
        "avg_total_seconds": avg(
            [
                float(row["metrics"].get("total_seconds") or 0)
                for row in executed
            ]
        ),
        "avg_tokens_per_second": avg(
            [
                float(row["metrics"]["tokens_per_second"])
                for row in executed
                if row["metrics"].get("tokens_per_second")
                is not None
            ]
        ),
        "main_dish_accuracy": (
            round(
                sum(1 for value in main_scores if value)
                / len(main_scores),
                3,
            )
            if main_scores
            else None
        ),
        "json_validity_rate": (
            round(
                sum(
                    1
                    for row in executed
                    if row["metrics"].get("json_valid")
                )
                / len(executed),
                3,
            )
            if executed
            else 0.0
        ),
        "not_executed": [
            {
                "label": row["label"],
                "image": row["image"],
                "error": row["error"],
            }
            for row in failed
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Qwen3-VL recognition speed and accuracy"
        )
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Vision model name (default: VISION_MODEL / config)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Single image path",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory of test images",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for benchmark JSON outputs",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repeated runs per configuration (default: 1)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="If set, benchmark only this image size",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="If set, benchmark only this context window",
    )
    parser.add_argument(
        "--ground-truth",
        default=str(DEFAULT_GROUND_TRUTH),
        help="Path to ground_truth.json",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the default 1024/8192 configuration",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.runs < 1:
        print("--runs must be >= 1", file=sys.stderr)
        return 1

    try:
        base = load_config()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    model = args.model or base.model

    try:
        images = resolve_images(args.image, args.image_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ground_truth = load_ground_truth(Path(args.ground_truth))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        configs = [{"image_size": 1024, "num_ctx": 8192}]
    elif args.image_size is not None or args.num_ctx is not None:
        configs = [{
            "image_size": args.image_size or base.image_size,
            "num_ctx": args.num_ctx or base.num_ctx,
        }]
    else:
        configs = list(DEFAULT_CONFIGS)

    results: list[dict[str, Any]] = []

    print(
        f"Benchmarking model={model} images={len(images)} "
        f"configs={len(configs)} runs={args.runs}",
        file=sys.stderr,
        flush=True,
    )

    for cfg in configs:
        for image_path in images:
            for run_index in range(1, args.runs + 1):
                label = (
                    f"{model}|size={cfg['image_size']}|"
                    f"ctx={cfg['num_ctx']}|run={run_index}"
                )
                print(
                    f"\n=== {label} | {image_path.name} ===",
                    file=sys.stderr,
                    flush=True,
                )

                vision_config = VisionConfig(
                    model=model,
                    image_size=cfg["image_size"],
                    num_ctx=cfg["num_ctx"],
                    num_predict=base.num_predict,
                    temperature=base.temperature,
                    keep_alive=base.keep_alive,
                    timeout=base.timeout,
                    stream=False,
                )

                row = run_single(
                    image_path=image_path,
                    config=vision_config,
                    ground_truth=ground_truth,
                    run_index=run_index,
                    label=label,
                )
                results.append(row)

                metrics = row["metrics"]
                print(
                    f"status={row['status']} "
                    f"time={metrics.get('total_seconds')}s "
                    f"items={metrics.get('item_count')} "
                    f"cold_start={metrics.get('cold_start')} "
                    f"main_ok={row['evaluation'].get('main_dish_correct')}",
                    file=sys.stderr,
                    flush=True,
                )
                if row["error"]:
                    print(
                        f"error={row['error']}",
                        file=sys.stderr,
                        flush=True,
                    )

    summary = build_summary(results)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "images": [str(path) for path in images],
        "configs": configs,
        "runs_per_config": args.runs,
        "summary": summary,
        "results": results,
        "notes": [
            "Cold-start vs warm is inferred from Ollama load_duration.",
            "Tests that could not be executed are listed under "
            "summary.not_executed.",
            "Ground truth is provisional and used only for evaluation.",
        ],
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"benchmark_{stamp}.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Also write a stable latest pointer without deleting history.
    latest_path = output_dir / "benchmark_latest.json"
    latest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nBenchmark saved to {output_path}", file=sys.stderr)
    return 0 if summary["failed_runs"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
