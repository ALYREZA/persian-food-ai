#!/usr/bin/env python3
"""End-to-end latency and peak-memory profiler for Persian Food AI."""

from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

from caloriek import get_caloriek as load_caloriek
from services import analyze_meal
from qwen_vision import load_config, recognize_food_with_metrics


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if usage > 10_000_000:
        return round(usage / (1024 * 1024), 1)
    return round(usage / 1024, 1)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((pct / 100.0) * (len(ordered) - 1)))
    return round(ordered[index], 2)


def run_profile(
    image: Path,
    *,
    runs: int,
    warmup: bool,
    device: str | None,
    nutrition_method: str,
) -> dict:
    config = load_config()
    rows: list[dict] = []

    if warmup:
        recognize_food_with_metrics(
            image,
            config=config,
            stream_to_stderr=False,
        )
        load_caloriek(device=device)

    for index in range(runs):
        before = peak_rss_mb()
        started = time.perf_counter()
        result = analyze_meal(
            image,
            device=device,
            nutrition_method=nutrition_method,
            stream_to_stderr=False,
        )
        elapsed = time.perf_counter() - started
        after = peak_rss_mb()
        metadata = result.get("metadata") or {}
        rows.append({
            "run": index + 1,
            "total_seconds": round(elapsed, 2),
            "qwen_seconds": metadata.get("qwen_seconds"),
            "caloriek_seconds": metadata.get("caloriek_seconds"),
            "peak_rss_mb_before": before,
            "peak_rss_mb_after": after,
            "is_food": result.get("is_food"),
            "nutrition_method": metadata.get("nutrition_method"),
        })

    totals = [float(row["total_seconds"]) for row in rows]
    return {
        "image": str(image),
        "device": device,
        "nutrition_method": nutrition_method,
        "vision_config": {
            "model": config.model,
            "image_size": config.image_size,
            "num_ctx": config.num_ctx,
        },
        "runs": rows,
        "summary": {
            "count": len(totals),
            "mean_seconds": round(sum(totals) / len(totals), 2) if totals else None,
            "p50_seconds": percentile(totals, 50),
            "p95_seconds": percentile(totals, 95),
            "peak_rss_mb_max": max(
                (row["peak_rss_mb_after"] for row in rows),
                default=None,
            ),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": [
            "8 GB unified memory hosts should keep recognition and nutrition sequential.",
            "Warm runs exclude model download time but may still include Ollama load.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="meal.jpg")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument(
        "--nutrition-method",
        choices=["hybrid", "caloriek"],
        default="hybrid",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path under benchmarks/reports/",
    )
    args = parser.parse_args()

    image = Path(args.image)
    if not image.is_file():
        raise SystemExit(f"Image not found: {image}")

    report = run_profile(
        image,
        runs=args.runs,
        warmup=args.warmup,
        device=args.device,
        nutrition_method=args.nutrition_method,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
