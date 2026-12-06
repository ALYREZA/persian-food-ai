import argparse
import json
from pathlib import Path

from services import analyze_meal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze a meal photo (recognition + hybrid nutrition)"
    )
    parser.add_argument("image")
    parser.add_argument(
        "--output",
        default="outputs/result.json",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default=None,
    )
    parser.add_argument(
        "--nutrition-method",
        choices=["hybrid", "caloriek"],
        default="hybrid",
    )
    parser.add_argument(
        "--weight-g",
        type=float,
        default=None,
        help="Optional total plated weight override in grams",
    )

    args = parser.parse_args()

    result = analyze_meal(
        args.image,
        device=args.device,
        weight_g=args.weight_g,
        nutrition_method=args.nutrition_method,
        stream_to_stderr=True,
    )

    output = json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        output,
        encoding="utf-8",
    )

    print(output)
    print(f"\nResult saved to {output_path}")
