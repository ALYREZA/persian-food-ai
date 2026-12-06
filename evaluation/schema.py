"""Annotation schema for development and evaluation datasets."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

CATEGORY_COVERAGE = {
    "persian_stews": [
        "ghormeh_sabzi",
        "gheymeh",
        "fesenjan",
        "karafs",
        "bademjan",
    ],
    "rice_dishes": [
        "chelow",
        "saffron_rice",
        "chelow_saffron",
        "zereshk_polo",
        "baghali_polo",
        "adas_polo",
        "tahchin",
        "loobia_polo",
        "sabzi_polo",
        "albaloo_polo",
        "tahdig",
    ],
    "kebabs": [
        "koobideh",
        "joojeh_kabab",
        "barg",
        "chenjeh",
    ],
    "soups_and_ash": [
        "ash_reshteh",
        "abgoosht",
    ],
    "persian_appetizers_and_sides": [
        "kuku_sabzi",
        "mirza_ghasemi",
        "kashk_bademjan",
        "kotlet",
        "salad_shirazi",
        "mast_o_khiar",
        "sabzi_khordan",
        "dolmeh",
    ],
    "persian_breakfast": [
        "noon_panir_sabzi",
        "omelet_gojeh",
        "halim",
    ],
}


class FoodNameRef(BaseModel):
    """Bilingual food name reference used in annotations."""

    name_en: str = ""
    name_fa: str = ""
    canonical_id: str | None = None
    role: Literal[
        "main",
        "side",
        "garnish",
        "ingredient",
        "other",
    ] = "other"
    notes: str | None = None


class ImageAnnotation(BaseModel):
    """Ground-truth annotation for one evaluation/development image.

    Annotations are used only for offline scoring. They must never be
    injected into recognition prompts.
    """

    image_id: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    source: str | None = None
    license: str | None = None
    is_food: bool = True
    cuisine: str | None = None
    category: str | None = None
    expected_main_dish: FoodNameRef | None = None
    acceptable_main_dishes: list[FoodNameRef] = Field(default_factory=list)
    canonical_food_ids: list[str] = Field(default_factory=list)
    expected_items: list[FoodNameRef] = Field(default_factory=list)
    visible_ingredients: list[str] = Field(default_factory=list)
    ambiguous_ingredients: list[str] = Field(default_factory=list)
    relevant_uncertainties: list[str] = Field(default_factory=list)
    unexpected_item_names_en: list[str] = Field(default_factory=list)
    notes: str | None = None
    difficulty: Literal[
        "easy",
        "medium",
        "hard",
        "ambiguous",
        "non_food",
    ] | None = None
    split: Literal["development", "evaluation"] | None = None

    @field_validator("image_id")
    @classmethod
    def _strip_image_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("image_id must not be empty")
        return cleaned

    @field_validator("image_path")
    @classmethod
    def _validate_image_path(cls, value: str) -> str:
        cleaned = value.strip().replace("\\", "/")
        if not cleaned:
            raise ValueError("image_path must not be empty")
        suffix = ""
        if "." in cleaned.rsplit("/", 1)[-1]:
            suffix = "." + cleaned.rsplit(".", 1)[-1].lower()
        if suffix and suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension {suffix!r}. "
                f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        return cleaned

    @model_validator(mode="after")
    def _check_non_food_consistency(self) -> ImageAnnotation:
        if not self.is_food:
            if self.expected_main_dish is not None:
                raise ValueError(
                    "Non-food images must not declare expected_main_dish"
                )
            if self.expected_items:
                raise ValueError(
                    "Non-food images must not declare expected_items"
                )
        return self


class AnnotationFile(BaseModel):
    """Root annotation document for a dataset split."""

    schema_version: str = "1.0"
    split: Literal["development", "evaluation"]
    description: str = ""
    images: list[ImageAnnotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids_and_split(self) -> AnnotationFile:
        seen: set[str] = set()
        for annotation in self.images:
            if annotation.image_id in seen:
                raise ValueError(
                    f"Duplicate image_id: {annotation.image_id}"
                )
            seen.add(annotation.image_id)
            if (
                annotation.split is not None
                and annotation.split != self.split
            ):
                raise ValueError(
                    f"Annotation {annotation.image_id} split "
                    f"{annotation.split!r} does not match file split "
                    f"{self.split!r}"
                )
            if annotation.split is None:
                annotation.split = self.split
        return self


def validate_annotation_file(data: dict[str, Any]) -> AnnotationFile:
    """Validate and return a typed annotation file."""
    try:
        return AnnotationFile.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid annotation file: {exc}") from exc


def annotation_to_dict(annotation: ImageAnnotation) -> dict[str, Any]:
    """Serialize one annotation to a plain dict."""
    return annotation.model_dump(exclude_none=True)


def empty_annotation_file(
    split: Literal["development", "evaluation"],
    description: str = "",
) -> AnnotationFile:
    """Create an empty annotation container for a split."""
    return AnnotationFile(
        schema_version="1.0",
        split=split,
        description=description,
        images=[],
    )
