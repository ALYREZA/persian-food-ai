"""Dataset loading and management utilities."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Literal

from evaluation.schema import (
    SUPPORTED_IMAGE_EXTENSIONS,
    AnnotationFile,
    ImageAnnotation,
    empty_annotation_file,
    validate_annotation_file,
)


MODULE_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = MODULE_DIR / "datasets"


def dataset_root(root: str | Path | None = None) -> Path:
    """Resolve the datasets root directory."""
    return Path(root) if root is not None else DATASETS_DIR


def split_dir(
    split: Literal["development", "evaluation"],
    root: str | Path | None = None,
) -> Path:
    return dataset_root(root) / split


def annotations_path(
    split: Literal["development", "evaluation"],
    root: str | Path | None = None,
) -> Path:
    return split_dir(split, root) / "annotations.json"


def images_dir(
    split: Literal["development", "evaluation"],
    root: str | Path | None = None,
) -> Path:
    return split_dir(split, root) / "images"


def ensure_dataset_layout(root: str | Path | None = None) -> dict[str, Path]:
    """Create the standard datasets/ and empty annotation shells if needed."""
    base = dataset_root(root)
    paths = {
        "root": base,
        "development_images": images_dir("development", base),
        "evaluation_images": images_dir("evaluation", base),
        "development_annotations": annotations_path("development", base),
        "evaluation_annotations": annotations_path("evaluation", base),
        "templates": base / "templates",
        "readme": base / "README.md",
    }
    for key in (
        "development_images",
        "evaluation_images",
        "templates",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)

    if not paths["development_annotations"].is_file():
        write_annotation_file(
            empty_annotation_file(
                "development",
                "Development / regression images (may include meal.jpg).",
            ),
            paths["development_annotations"],
        )
    if not paths["evaluation_annotations"].is_file():
        write_annotation_file(
            empty_annotation_file(
                "evaluation",
                "Held-out evaluation images. Keep disjoint from development.",
            ),
            paths["evaluation_annotations"],
        )
    return paths


def load_annotation_file(path: str | Path) -> AnnotationFile:
    """Load and validate an annotations.json document."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Annotation file must be a JSON object")
    return validate_annotation_file(data)


def write_annotation_file(
    document: AnnotationFile,
    path: str | Path,
) -> None:
    """Write a validated annotation file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(document.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def list_image_files(directory: str | Path) -> list[Path]:
    """List supported images under a directory (non-recursive)."""
    folder = Path(directory)
    if not folder.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            files.append(path)
    return files


def resolve_annotation_image(
    annotation: ImageAnnotation,
    *,
    split_root: str | Path,
) -> Path:
    """Resolve an annotation image_path relative to the split root."""
    root = Path(split_root)
    candidate = Path(annotation.image_path)
    if candidate.is_file():
        return candidate
    relative = root / annotation.image_path
    if relative.is_file():
        return relative
    nested = root / "images" / Path(annotation.image_path).name
    if nested.is_file():
        return nested
    raise FileNotFoundError(
        f"Image for {annotation.image_id} not found: "
        f"{annotation.image_path} (split root: {root})"
    )


def load_split(
    split: Literal["development", "evaluation"],
    *,
    root: str | Path | None = None,
    annotations: str | Path | None = None,
    limit: int | None = None,
    require_images: bool = True,
) -> tuple[AnnotationFile, list[tuple[ImageAnnotation, Path]]]:
    """Load annotations and resolve existing image paths for a split."""
    base = dataset_root(root)
    split_root = split_dir(split, base)
    ann_path = Path(annotations) if annotations else annotations_path(split, base)
    document = load_annotation_file(ann_path)

    rows: list[tuple[ImageAnnotation, Path]] = []
    missing: list[str] = []
    for annotation in document.images:
        try:
            image_path = resolve_annotation_image(
                annotation,
                split_root=split_root,
            )
        except FileNotFoundError:
            missing.append(annotation.image_id)
            if require_images:
                continue
            image_path = split_root / annotation.image_path
        rows.append((annotation, image_path))
        if limit is not None and len(rows) >= limit:
            break

    if require_images and missing and not rows:
        raise FileNotFoundError(
            "No annotated images found on disk. Missing: "
            + ", ".join(missing[:10])
        )
    return document, rows


def discover_unannotated_images(
    split: Literal["development", "evaluation"],
    root: str | Path | None = None,
) -> list[Path]:
    """Images present on disk but absent from annotations.json."""
    document = load_annotation_file(annotations_path(split, root))
    annotated_names = {
        Path(row.image_path).name for row in document.images
    }
    annotated_names |= {f"{row.image_id}.jpg" for row in document.images}
    return [
        path
        for path in list_image_files(images_dir(split, root))
        if path.name not in annotated_names
    ]


def add_image_stub(
    split: Literal["development", "evaluation"],
    image_path: str | Path,
    *,
    root: str | Path | None = None,
    image_id: str | None = None,
    copy_file: bool = True,
    is_food: bool = True,
    cuisine: str | None = None,
    notes: str | None = None,
) -> ImageAnnotation:
    """Copy/link an image into a split and append a minimal annotation stub."""
    ensure_dataset_layout(root)
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"Image not found: {source}")
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image type: {source.suffix}")

    dest_dir = images_dir(split, root)
    dest = dest_dir / source.name
    if copy_file and source.resolve() != dest.resolve():
        shutil.copy2(source, dest)

    ann_path = annotations_path(split, root)
    document = load_annotation_file(ann_path)
    stub_id = image_id or source.stem
    if any(row.image_id == stub_id for row in document.images):
        raise ValueError(f"image_id already exists: {stub_id}")

    annotation = ImageAnnotation(
        image_id=stub_id,
        image_path=f"images/{dest.name}",
        is_food=is_food,
        cuisine=cuisine,
        notes=notes or "TODO: complete annotation",
        split=split,
    )
    document.images.append(annotation)
    write_annotation_file(document, ann_path)
    return annotation


def annotation_stats(document: AnnotationFile) -> dict[str, Any]:
    """Lightweight coverage statistics for an annotation file."""
    categories: dict[str, int] = {}
    food_count = 0
    non_food_count = 0
    annotated_main = 0
    annotated_items = 0
    annotated_ingredients = 0
    for row in document.images:
        if row.is_food:
            food_count += 1
        else:
            non_food_count += 1
        if row.category:
            categories[row.category] = categories.get(row.category, 0) + 1
        if row.expected_main_dish is not None or row.acceptable_main_dishes:
            annotated_main += 1
        if row.expected_items:
            annotated_items += 1
        if row.visible_ingredients:
            annotated_ingredients += 1
    return {
        "split": document.split,
        "image_count": len(document.images),
        "food_count": food_count,
        "non_food_count": non_food_count,
        "with_main_dish_labels": annotated_main,
        "with_item_labels": annotated_items,
        "with_ingredient_labels": annotated_ingredients,
        "categories": categories,
    }
