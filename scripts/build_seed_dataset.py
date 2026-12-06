#!/usr/bin/env python3
"""Build a licensed seed evaluation dataset for V4.

Creates synthetic non-food controls (project-local) and downloads selected
Wikimedia Commons images with recorded licenses.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from evaluation.cache import file_sha256  # noqa: E402
from evaluation.dataset import (  # noqa: E402
    ensure_dataset_layout,
    load_annotation_file,
    write_annotation_file,
)
from evaluation.schema import (  # noqa: E402
    FoodNameRef,
    ImageAnnotation,
    empty_annotation_file,
)


EVAL_IMAGES = MODULE_DIR / "datasets" / "evaluation" / "images"
ANNOTATIONS = MODULE_DIR / "datasets" / "evaluation" / "annotations.json"
ATTRIBUTIONS = MODULE_DIR / "datasets" / "ATTRIBUTIONS.md"
USER_AGENT = "PersianFoodAI-SeedBuilder/1.0 (local research evaluation)"

SEED_QUERIES = [
    {
        "image_id": "eval_intl_pizza_001",
        "query": "Pizza Margherita",
        "category": "international",
        "cuisine": "Italian",
        "main": ("Pizza Margherita", "پیتزا مارگاریتا", None, "main"),
        "items": [("Pizza Margherita", "پیتزا مارگاریتا", None, "main")],
        "visible": ["tomato sauce", "cheese", "basil"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_burger_001",
        "query": "Hamburger fries",
        "category": "international",
        "cuisine": "American",
        "main": ("Hamburger", "همبرگر", None, "main"),
        "items": [
            ("Hamburger", "همبرگر", None, "main"),
            ("French fries", "سیب‌زمینی سرخ‌کرده", None, "side"),
        ],
        "visible": ["bun", "patty", "fries"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_sushi_001",
        "query": "Sushi platter",
        "category": "international",
        "cuisine": "Japanese",
        "main": ("Sushi", "سوشی", None, "main"),
        "items": [("Sushi", "سوشی", None, "main")],
        "visible": ["rice", "fish", "nori"],
        "difficulty": "medium",
    },
    {
        "image_id": "eval_intl_pasta_001",
        "query": "Spaghetti tomato",
        "category": "international",
        "cuisine": "Italian",
        "main": ("Spaghetti", "اسپاگتی", None, "main"),
        "items": [("Spaghetti", "اسپاگتی", None, "main")],
        "visible": ["pasta", "tomato sauce"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_salad_001",
        "query": "Greek salad",
        "category": "international",
        "cuisine": "Greek",
        "main": ("Greek salad", "سالاد یونانی", None, "main"),
        "items": [("Greek salad", "سالاد یونانی", None, "main")],
        "visible": ["tomato", "cucumber", "feta"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_steak_001",
        "query": "Grilled steak",
        "category": "international",
        "cuisine": "International",
        "main": ("Grilled steak", "استیک گریل", None, "main"),
        "items": [("Grilled steak", "استیک گریل", None, "main")],
        "visible": ["beef steak", "grill marks"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_soup_001",
        "query": "Tomato soup bowl",
        "category": "international",
        "cuisine": "International",
        "main": ("Tomato soup", "سوپ گوجه", None, "main"),
        "items": [("Tomato soup", "سوپ گوجه", None, "main")],
        "visible": ["red soup"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_rice_001",
        "query": "Cooked white rice bowl",
        "category": "international",
        "cuisine": "International",
        "main": ("White rice", "برنج سفید", "chelow", "main"),
        "items": [("White rice", "برنج سفید", "chelow", "main")],
        "visible": ["white rice"],
        "difficulty": "easy",
        "acceptable": [
            ("Chelow", "چلو", "chelow", "main"),
            ("White rice", "برنج سفید", None, "main"),
        ],
    },
    {
        "image_id": "eval_intl_kebab_001",
        "query": "Shish kebab grilled",
        "category": "kebabs",
        "cuisine": "International",
        "main": ("Shish kebab", "شیش کباب", None, "main"),
        "items": [("Shish kebab", "شیش کباب", None, "main")],
        "visible": ["grilled meat", "skewer"],
        "difficulty": "medium",
        "acceptable": [
            ("Chenjeh", "چنجه", "chenjeh", "main"),
            ("Shish kebab", "شیش کباب", None, "main"),
        ],
    },
    {
        "image_id": "eval_intl_omelette_001",
        "query": "Omelette plate",
        "category": "international",
        "cuisine": "International",
        "main": ("Omelette", "املت", None, "main"),
        "items": [("Omelette", "املت", None, "main")],
        "visible": ["egg"],
        "difficulty": "easy",
        "acceptable": [
            ("Omelet Gojeh", "املت گوجه", "omelet_gojeh", "main"),
            ("Omelette", "املت", None, "main"),
        ],
    },
    {
        "image_id": "eval_intl_sandwich_001",
        "query": "Club sandwich",
        "category": "international",
        "cuisine": "International",
        "main": ("Sandwich", "ساندویچ", None, "main"),
        "items": [("Sandwich", "ساندویچ", None, "main")],
        "visible": ["bread", "filling"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_fried_chicken_001",
        "query": "Fried chicken",
        "category": "international",
        "cuisine": "International",
        "main": ("Fried chicken", "مرغ سوخاری", None, "main"),
        "items": [("Fried chicken", "مرغ سوخاری", None, "main")],
        "visible": ["breaded chicken"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_ramen_001",
        "query": "Ramen bowl",
        "category": "international",
        "cuisine": "Japanese",
        "main": ("Ramen", "رامن", None, "main"),
        "items": [("Ramen", "رامن", None, "main")],
        "visible": ["noodles", "broth"],
        "difficulty": "medium",
    },
    {
        "image_id": "eval_intl_taco_001",
        "query": "Tacos food",
        "category": "international",
        "cuisine": "Mexican",
        "main": ("Tacos", "تاکو", None, "main"),
        "items": [("Tacos", "تاکو", None, "main")],
        "visible": ["tortilla", "filling"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_curry_001",
        "query": "Chicken curry rice",
        "category": "international",
        "cuisine": "Indian",
        "main": ("Curry", "کاری", None, "main"),
        "items": [
            ("Curry", "کاری", None, "main"),
            ("Rice", "برنج", None, "side"),
        ],
        "visible": ["curry sauce", "rice"],
        "difficulty": "medium",
    },
    {
        "image_id": "eval_intl_croissant_001",
        "query": "Croissant pastry",
        "category": "international",
        "cuisine": "French",
        "main": ("Croissant", "کروسان", None, "main"),
        "items": [("Croissant", "کروسان", None, "main")],
        "visible": ["pastry"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_pancakes_001",
        "query": "Pancakes syrup",
        "category": "international",
        "cuisine": "International",
        "main": ("Pancakes", "پنکیک", None, "main"),
        "items": [("Pancakes", "پنکیک", None, "main")],
        "visible": ["pancakes", "syrup"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_noodles_001",
        "query": "Stir fried noodles",
        "category": "international",
        "cuisine": "Asian",
        "main": ("Stir-fried noodles", "نودل تفت‌داده", None, "main"),
        "items": [("Stir-fried noodles", "نودل تفت‌داده", None, "main")],
        "visible": ["noodles", "vegetables"],
        "difficulty": "medium",
    },
    {
        "image_id": "eval_intl_fish_001",
        "query": "Grilled fish fillet",
        "category": "international",
        "cuisine": "International",
        "main": ("Grilled fish", "ماهی گریل", None, "main"),
        "items": [("Grilled fish", "ماهی گریل", None, "main")],
        "visible": ["fish fillet"],
        "difficulty": "easy",
    },
    {
        "image_id": "eval_intl_fruit_001",
        "query": "Fruit salad bowl",
        "category": "international",
        "cuisine": "International",
        "main": ("Fruit salad", "سالاد میوه", None, "main"),
        "items": [("Fruit salad", "سالاد میوه", None, "main")],
        "visible": ["cut fruit"],
        "difficulty": "easy",
    },
]


NON_FOOD_SPECS = [
    ("eval_nonfood_desk_001", "wooden desk surface", (140, 110, 80), "stripes"),
    ("eval_nonfood_keyboard_001", "computer keyboard pattern", (40, 40, 45), "grid"),
    ("eval_nonfood_books_001", "bookshelf colors", (90, 70, 50), "bars"),
    ("eval_nonfood_plant_001", "houseplant leaves abstract", (30, 110, 40), "circles"),
    ("eval_nonfood_phone_001", "smartphone rectangle", (20, 20, 25), "phone"),
    ("eval_nonfood_car_001", "car body panel", (160, 30, 30), "diagonal"),
    ("eval_nonfood_sky_001", "blue sky gradient", (90, 160, 220), "gradient"),
    ("eval_nonfood_brick_001", "brick wall pattern", (150, 80, 60), "bricks"),
    ("eval_nonfood_shoe_001", "shoe silhouette", (50, 50, 55), "oval"),
    ("eval_nonfood_watch_001", "wristwatch face", (200, 200, 205), "watch"),
    ("eval_nonfood_chair_001", "office chair fabric", (35, 55, 75), "dots"),
    ("eval_nonfood_lamp_001", "desk lamp shape", (220, 200, 120), "triangle"),
    ("eval_nonfood_envelope_001", "paper envelope", (235, 225, 200), "envelope"),
    ("eval_nonfood_mug_empty_001", "empty ceramic mug interior", (210, 210, 215), "ring"),
    ("eval_nonfood_cable_001", "cable tangle abstract", (60, 60, 60), "wave"),
    ("eval_nonfood_keys_001", "metal keys", (170, 170, 175), "keys"),
    ("eval_nonfood_notebook_001", "blank notebook page", (245, 245, 240), "lines"),
    ("eval_nonfood_pen_001", "blue pen on paper", (230, 230, 235), "pen"),
    ("eval_nonfood_monitor_001", "blank monitor bezel", (15, 15, 18), "frame"),
    ("eval_nonfood_window_001", "window frame abstract", (180, 200, 220), "window"),
]


def _api_get(params: dict[str, str]) -> dict:
    query = urllib.parse.urlencode(params)
    url = f"https://commons.wikimedia.org/w/api.php?{query}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _name_ref(
    name_en: str,
    name_fa: str,
    canonical_id: str | None,
    role: str,
) -> FoodNameRef:
    return FoodNameRef(
        name_en=name_en,
        name_fa=name_fa,
        canonical_id=canonical_id,
        role=role,  # type: ignore[arg-type]
    )


def search_commons_file(query: str) -> str:
    payload = _api_get({
        "action": "query",
        "format": "json",
        "list": "search",
        "srnamespace": "6",
        "srlimit": "8",
        "srsearch": f"filetype:bitmap {query}",
    })
    hits = payload.get("query", {}).get("search", [])
    for hit in hits:
        title = hit.get("title") or ""
        if title.lower().startswith("file:"):
            return title[5:]
        if title:
            return title
    raise RuntimeError(f"No Commons hit for query: {query}")


def commons_image_info(title: str) -> dict[str, str]:
    payload = _api_get({
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "titles": f"File:{title}",
        "iiprop": "url|extmetadata|size|mime",
        "iiurlwidth": "1280",
    })
    pages = payload["query"]["pages"]
    page = next(iter(pages.values()))
    if "imageinfo" not in page:
        raise RuntimeError(f"No imageinfo for File:{title}")
    info = page["imageinfo"][0]
    meta = info.get("extmetadata") or {}
    license_short = (
        meta.get("LicenseShortName", {}).get("value")
        or meta.get("License", {}).get("value")
        or "unknown"
    )
    artist = meta.get("Artist", {}).get("value") or "Unknown"
    artist_plain = artist
    while "<" in artist_plain and ">" in artist_plain:
        start = artist_plain.find("<")
        end = artist_plain.find(">", start)
        if end == -1:
            break
        artist_plain = artist_plain[:start] + " " + artist_plain[end + 1:]
    return {
        "url": info.get("thumburl") or info["url"],
        "license": license_short.strip(),
        "artist": " ".join(artist_plain.split()),
        "page": (
            "https://commons.wikimedia.org/wiki/File:"
            + urllib.parse.quote(title.replace(" ", "_"))
        ),
        "title": title,
    }


def download_to_jpeg(url: str, dest_jpg: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    tmp = dest_jpg.with_suffix(".download")
    tmp.write_bytes(data)
    with Image.open(tmp) as image:
        image.convert("RGB").save(dest_jpg, format="JPEG", quality=92)
    tmp.unlink(missing_ok=True)


def make_nonfood_image(
    path: Path,
    color: tuple[int, int, int],
    label: str,
    pattern: str,
    seed: int,
) -> None:
    image = Image.new("RGB", (640, 480), color)
    draw = ImageDraw.Draw(image)
    accent = (
        (color[0] + 80) % 256,
        (color[1] + 40) % 256,
        (color[2] + 20) % 256,
    )
    if pattern == "stripes":
        for x in range(0, 640, 24):
            draw.rectangle((x, 0, x + 10, 480), fill=accent)
    elif pattern == "grid":
        for x in range(0, 640, 32):
            draw.line((x, 0, x, 480), fill=accent, width=2)
        for y in range(0, 480, 24):
            draw.line((0, y, 640, y), fill=accent, width=2)
    elif pattern == "bars":
        for index in range(8):
            draw.rectangle(
                (40 + index * 70, 40, 90 + index * 70, 440),
                fill=(
                    (color[0] + index * 20) % 256,
                    (color[1] + index * 10) % 256,
                    color[2],
                ),
            )
    elif pattern == "circles":
        for index in range(12):
            cx = 80 + (index * 47 + seed) % 500
            cy = 80 + (index * 31 + seed * 3) % 340
            r = 20 + (index * 7) % 40
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=accent, width=3)
    elif pattern == "phone":
        draw.rounded_rectangle((220, 60, 420, 420), radius=30, fill=accent)
        draw.rectangle((240, 100, 400, 360), fill=(10, 10, 12))
    elif pattern == "diagonal":
        for offset in range(-480, 640, 28):
            draw.line((offset, 0, offset + 480, 480), fill=accent, width=8)
    elif pattern == "gradient":
        for y in range(480):
            shade = int(40 + 180 * y / 480)
            draw.line((0, y, 640, y), fill=(shade // 2, shade, min(255, shade + 40)))
    elif pattern == "bricks":
        for row in range(12):
            for col in range(10):
                x0 = col * 70 + (20 if row % 2 else 0)
                y0 = row * 40
                draw.rectangle((x0, y0, x0 + 60, y0 + 30), outline=accent, width=2)
    elif pattern == "oval":
        draw.ellipse((120, 160, 520, 320), fill=accent)
    elif pattern == "watch":
        draw.ellipse((170, 90, 470, 390), outline=accent, width=12)
        draw.line((320, 240, 320, 140), fill=accent, width=4)
        draw.line((320, 240, 400, 240), fill=accent, width=4)
    elif pattern == "dots":
        for index in range(80):
            x = (index * 37 + seed * 11) % 640
            y = (index * 53 + seed * 7) % 480
            draw.ellipse((x, y, x + 8, y + 8), fill=accent)
    elif pattern == "triangle":
        draw.polygon([(320, 60), (120, 400), (520, 400)], fill=accent)
    elif pattern == "envelope":
        draw.rectangle((120, 140, 520, 360), outline=accent, width=6)
        draw.line((120, 140, 320, 260), fill=accent, width=4)
        draw.line((520, 140, 320, 260), fill=accent, width=4)
    elif pattern == "ring":
        draw.ellipse((160, 80, 480, 400), outline=accent, width=24)
    elif pattern == "wave":
        points = [
            (x, int(240 + 80 * math.sin((x + seed * 13) / 40.0)))
            for x in range(0, 640, 4)
        ]
        draw.line(points, fill=accent, width=6)
    elif pattern == "keys":
        for index in range(5):
            y = 80 + index * 70
            draw.rectangle((80, y, 420, y + 28), fill=accent)
            draw.ellipse((400, y - 10, 480, y + 40), outline=accent, width=4)
    elif pattern == "lines":
        for y in range(60, 440, 28):
            draw.line((60, y, 580, y), fill=accent, width=2)
    elif pattern == "pen":
        draw.line((100, 400, 520, 80), fill=(20, 80, 180), width=10)
        draw.ellipse((500, 60, 540, 100), fill=(20, 80, 180))
    elif pattern == "frame":
        draw.rectangle((40, 40, 600, 440), outline=accent, width=20)
        draw.rectangle((80, 80, 560, 400), fill=(5, 5, 8))
    elif pattern == "window":
        draw.rectangle((80, 60, 560, 420), outline=accent, width=10)
        draw.line((320, 60, 320, 420), fill=accent, width=8)
        draw.line((80, 240, 560, 240), fill=accent, width=8)
    draw.text((24, 24), f"NON-FOOD #{seed}\n{label}", fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=90)


def existing_sha_set(directory: Path) -> set[str]:
    digests: set[str] = set()
    if not directory.is_dir():
        return digests
    for path in directory.iterdir():
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file():
            digests.add(file_sha256(path))
    return digests


def append_attribution(lines: list[str]) -> None:
    ATTRIBUTIONS.parent.mkdir(parents=True, exist_ok=True)
    header = "# Attributions\n\nThird-party media used in evaluation datasets.\n\n"
    body = "\n".join(lines) + "\n"
    if ATTRIBUTIONS.is_file():
        existing = ATTRIBUTIONS.read_text(encoding="utf-8")
        ATTRIBUTIONS.write_text(existing.rstrip() + "\n\n" + body, encoding="utf-8")
    else:
        ATTRIBUTIONS.write_text(header + body, encoding="utf-8")


def reset_annotations() -> None:
    """Start from an empty evaluation annotation file for a clean seed rebuild."""
    ensure_dataset_layout(MODULE_DIR / "datasets")
    write_annotation_file(
        empty_annotation_file(
            "evaluation",
            (
                "Held-out seed evaluation set. Synthetic non-food controls are "
                "project-local; food images are Wikimedia Commons with attribution."
            ),
        ),
        ANNOTATIONS,
    )
    # Remove previously generated seed images for a clean rebuild.
    if EVAL_IMAGES.is_dir():
        for path in EVAL_IMAGES.iterdir():
            if path.name.startswith("eval_") and path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".webp", ".download",
            }:
                path.unlink(missing_ok=True)


def build_seed(*, reset: bool = True) -> dict[str, object]:
    if reset:
        reset_annotations()
    ensure_dataset_layout(MODULE_DIR / "datasets")
    EVAL_IMAGES.mkdir(parents=True, exist_ok=True)
    document = load_annotation_file(ANNOTATIONS)
    existing_ids = {row.image_id for row in document.images}
    sha_set = existing_sha_set(EVAL_IMAGES)
    attribution_lines: list[str] = []
    added = 0
    skipped = 0
    errors: list[str] = []

    for index, (image_id, label, color, pattern) in enumerate(NON_FOOD_SPECS):
        if image_id in existing_ids:
            skipped += 1
            continue
        dest = EVAL_IMAGES / f"{image_id}.jpg"
        make_nonfood_image(dest, color, label, pattern, seed=index + 1)
        digest = file_sha256(dest)
        if digest in sha_set:
            errors.append(f"Exact duplicate non-food skipped: {image_id}")
            dest.unlink(missing_ok=True)
            continue
        sha_set.add(digest)
        document.images.append(
            ImageAnnotation(
                image_id=image_id,
                image_path=f"images/{dest.name}",
                source="persian-food-ai synthetic non-food control",
                license="project-local",
                is_food=False,
                notes=f"Synthetic non-food control: {label}",
                difficulty="non_food",
                split="evaluation",
            )
        )
        existing_ids.add(image_id)
        added += 1

    for spec in SEED_QUERIES:
        image_id = str(spec["image_id"])
        if image_id in existing_ids:
            skipped += 1
            continue
        try:
            title = search_commons_file(str(spec["query"]))
            info = commons_image_info(title)
            license_name = info["license"].lower()
            if "unknown" in license_name:
                raise RuntimeError(f"Unclear license for {title}: {info['license']}")
            dest = EVAL_IMAGES / f"{image_id}.jpg"
            download_to_jpeg(info["url"], dest)
            digest = file_sha256(dest)
            if digest in sha_set:
                errors.append(f"Exact duplicate commons image: {image_id}")
                dest.unlink(missing_ok=True)
                continue
            sha_set.add(digest)

            main = spec["main"]
            items = [_name_ref(*item) for item in spec["items"]]  # type: ignore[arg-type]
            acceptable = [
                _name_ref(*item) for item in spec.get("acceptable", [])  # type: ignore[arg-type]
            ]
            document.images.append(
                ImageAnnotation(
                    image_id=image_id,
                    image_path=f"images/{dest.name}",
                    source=info["page"],
                    license=info["license"],
                    is_food=True,
                    cuisine=str(spec["cuisine"]),
                    category=str(spec["category"]),
                    expected_main_dish=_name_ref(*main),  # type: ignore[arg-type]
                    acceptable_main_dishes=acceptable,
                    canonical_food_ids=[value for value in [main[2]] if value],
                    expected_items=items,
                    visible_ingredients=list(spec.get("visible") or []),
                    notes=(
                        f"Wikimedia Commons seed. File:{info['title']}. "
                        f"Artist: {info['artist']}"
                    ),
                    difficulty=str(spec.get("difficulty") or "medium"),  # type: ignore[arg-type]
                    split="evaluation",
                )
            )
            attribution_lines.append(
                f"- `{image_id}` — File:{info['title']} — {info['license']} — "
                f"{info['artist']} — {info['page']}"
            )
            existing_ids.add(image_id)
            added += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{image_id}: {exc}")

    write_annotation_file(document, ANNOTATIONS)
    if attribution_lines:
        if ATTRIBUTIONS.is_file():
            ATTRIBUTIONS.unlink()
        append_attribution(attribution_lines)

    return {
        "added": added,
        "skipped": skipped,
        "total_annotations": len(document.images),
        "food_count": sum(1 for row in document.images if row.is_food),
        "non_food_count": sum(1 for row in document.images if not row.is_food),
        "errors": errors,
    }


def main() -> int:
    result = build_seed(reset=True)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["total_annotations"] >= 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
