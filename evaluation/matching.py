"""Canonical alias matching helpers for evaluation scoring."""

from __future__ import annotations

from typing import Any

from food_normalizer import (
    lookup_canonical,
    lookup_canonical_fa,
    _normalize_key,
)


# Rice family: white rice topped with saffron rice counts as one item.
RICE_FAMILY_IDS = frozenset({
    "chelow",
    "saffron_rice",
    "chelow_saffron",
})

# Radish flower garnish is acceptable as radish when GT asks for radish.
RADISH_FAMILY_IDS = frozenset({"radish", "radish_flower"})


def normalize_text(text: str) -> str:
    """Normalize text for loose containment matching."""
    return _normalize_key(text)


def resolve_canonical_id(
    name_en: str = "",
    name_fa: str = "",
    canonical_id: str | None = None,
) -> str | None:
    """Resolve a predicted/annotated name to a knowledge ID when possible."""
    if canonical_id:
        return canonical_id.strip() or None

    if name_en:
        hit = lookup_canonical(name_en)
        if hit and hit.get("id"):
            return str(hit["id"])

    if name_fa:
        hit = lookup_canonical_fa(name_fa)
        if hit and hit.get("id"):
            return str(hit["id"])

    return None


def names_match(
    left_en: str = "",
    left_fa: str = "",
    right_en: str = "",
    right_fa: str = "",
    left_id: str | None = None,
    right_id: str | None = None,
    *,
    allow_family: bool = True,
) -> bool:
    """Alias-aware match between two bilingual food names."""
    left_resolved = resolve_canonical_id(left_en, left_fa, left_id)
    right_resolved = resolve_canonical_id(right_en, right_fa, right_id)

    if left_resolved and right_resolved:
        if left_resolved == right_resolved:
            return True
        if allow_family and _same_family(left_resolved, right_resolved):
            return True

    left_keys = {
        normalize_text(value)
        for value in (left_en, left_fa)
        if value and normalize_text(value)
    }
    right_keys = {
        normalize_text(value)
        for value in (right_en, right_fa)
        if value and normalize_text(value)
    }

    if left_keys & right_keys:
        return True

    for left in left_keys:
        for right in right_keys:
            if left in right or right in left:
                return True

    return False


def _same_family(left_id: str, right_id: str) -> bool:
    if left_id in RICE_FAMILY_IDS and right_id in RICE_FAMILY_IDS:
        return True
    if left_id in RADISH_FAMILY_IDS and right_id in RADISH_FAMILY_IDS:
        return True
    return False


def prediction_item_names(
    recognition: dict[str, Any],
) -> list[dict[str, str | None]]:
    """Extract bilingual names (and resolved IDs) from a recognition payload."""
    rows: list[dict[str, str | None]] = []
    for item in recognition.get("items") or []:
        name_en = str(item.get("name_en") or "")
        name_fa = str(item.get("name_fa") or "")
        aliases = [
            str(alias)
            for alias in (item.get("alternative_names") or [])
            if alias
        ]
        canonical_id = resolve_canonical_id(name_en, name_fa)
        rows.append({
            "name_en": name_en,
            "name_fa": name_fa,
            "canonical_id": canonical_id,
            "aliases": aliases,  # type: ignore[dict-item]
        })
    return rows


def main_dish_matches(
    recognition: dict[str, Any],
    expected_en: str = "",
    expected_fa: str = "",
    expected_id: str | None = None,
    acceptable: list[dict[str, Any]] | None = None,
) -> bool:
    """True if dish_name or any item matches expected/acceptable mains."""
    candidates: list[tuple[str, str, str | None]] = []
    if expected_en or expected_fa or expected_id:
        candidates.append((expected_en, expected_fa, expected_id))
    for option in acceptable or []:
        candidates.append((
            str(option.get("name_en") or ""),
            str(option.get("name_fa") or ""),
            option.get("canonical_id"),
        ))

    if not candidates:
        return False

    pred_en = str(recognition.get("dish_name_en") or "")
    pred_fa = str(recognition.get("dish_name_fa") or "")
    pred_id = resolve_canonical_id(pred_en, pred_fa)

    for exp_en, exp_fa, exp_id in candidates:
        if names_match(
            pred_en,
            pred_fa,
            exp_en,
            exp_fa,
            pred_id,
            exp_id,
        ):
            return True

        for item in recognition.get("items") or []:
            item_en = str(item.get("name_en") or "")
            item_fa = str(item.get("name_fa") or "")
            item_id = resolve_canonical_id(item_en, item_fa)
            if names_match(
                item_en,
                item_fa,
                exp_en,
                exp_fa,
                item_id,
                exp_id,
            ):
                return True
            for alias in item.get("alternative_names") or []:
                alias_id = resolve_canonical_id(str(alias), "")
                if names_match(
                    str(alias),
                    "",
                    exp_en,
                    exp_fa,
                    alias_id,
                    exp_id,
                ):
                    return True

    return False


def ingredient_mentioned(
    recognition: dict[str, Any],
    ingredient: str,
) -> bool:
    """True if ingredient text appears in items or dish names."""
    needle = normalize_text(ingredient)
    if not needle:
        return False

    blobs: list[str] = [
        str(recognition.get("dish_name_en") or ""),
        str(recognition.get("dish_name_fa") or ""),
    ]
    for item in recognition.get("items") or []:
        blobs.append(str(item.get("name_en") or ""))
        blobs.append(str(item.get("name_fa") or ""))
        for field in (
            "visible_ingredients",
            "inferred_ingredients",
            "alternative_names",
        ):
            for value in item.get(field) or []:
                blobs.append(str(value))

    haystack = normalize_text(" ".join(blobs))
    return needle in haystack
