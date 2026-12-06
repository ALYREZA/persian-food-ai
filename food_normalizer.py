"""Deterministic post-processing for structured food recognition."""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


MODULE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_PATH = MODULE_DIR / "knowledge" / "persian_foods.json"

INFERENCE_MARKERS = (
    "inferred from context",
    "suggested by recipe",
    "not visible",
    "not directly visible",
    "inferred",
    "assumed",
    "probably",
    "possibly",
    "likely",
)

ABSENCE_PATTERNS = (
    r"\bno\b",
    r"\bwithout\b",
    r"\babsent\b",
    r"\bmissing\b",
    r"\bnone\b",
    r"\bnot present\b",
    r"\bnot detected\b",
)

WEAK_COOKING_METHODS = {
    "garnished after serving",
    "cooked and served separately",
    "prepared traditionally",
    "served",
    "plated",
    "presented",
    "traditional preparation",
    "fresh herb",
    "fresh garnish",
    "raw garnish",
    "decorative carving",
    "unknown",
    "",
}

MEAT_SPECIES = (
    "beef",
    "lamb",
    "chicken",
    "veal",
    "goat",
    "mutton",
    "poultry",
    "turkey",
    "duck",
    "fish",
    "shrimp",
)


@dataclass
class NormalizationDiagnostics:
    """Change log for deterministic normalization (not part of schema)."""

    canonical_name_corrections: list[dict[str, str]] = field(
        default_factory=list
    )
    ingredients_moved: list[dict[str, str]] = field(default_factory=list)
    duplicates_removed: list[dict[str, str]] = field(default_factory=list)
    uncertainties_generated: list[str] = field(default_factory=list)
    cooking_method_changes: list[dict[str, str]] = field(
        default_factory=list
    )
    name_disagreement_warnings: list[str] = field(default_factory=list)
    rejected_alternative_names: list[dict[str, str]] = field(
        default_factory=list
    )
    ingredient_warnings: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


_ALIAS_INDEX: dict[str, dict[str, Any]] | None = None
_FA_INDEX: dict[str, dict[str, Any]] | None = None
_ENTRIES_BY_ID: dict[str, dict[str, Any]] | None = None


def _normalize_key(text: str) -> str:
    value = text.strip().lower()
    value = value.replace("‌", "")  # remove ZWNJ for matching
    value = re.sub(r"[\"'`]", "", value)
    value = re.sub(r"[^\w\s\u0600-\u06ff-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def load_canonical_foods(
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load culinary knowledge used for canonical naming."""
    knowledge_path = path or KNOWLEDGE_PATH
    data = json.loads(knowledge_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("persian_foods.json must contain a JSON array")
    return data


def build_canonical_indexes(
    foods: list[dict[str, Any]] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Build exact alias maps for English/Persian canonical lookup."""
    entries = foods if foods is not None else load_canonical_foods()
    alias_index: dict[str, dict[str, Any]] = {}
    fa_index: dict[str, dict[str, Any]] = {}
    entries_by_id: dict[str, dict[str, Any]] = {}

    for entry in entries:
        entry_id = str(entry.get("id") or "")
        if entry_id:
            entries_by_id[entry_id] = entry
        record = {
            "id": entry_id,
            "name_en": entry.get("name_en", ""),
            "name_fa": entry.get("name_fa", ""),
            "kind": entry.get("kind", "dish"),
        }
        aliases = [entry.get("name_en", "")]
        aliases.extend(entry.get("alternative_names") or [])
        for alias in aliases:
            if not alias:
                continue
            key = _normalize_key(str(alias))
            if not key:
                continue
            # Prefer first registered exact alias; skip collisions.
            alias_index.setdefault(key, record)

        name_fa = entry.get("name_fa", "")
        if name_fa:
            fa_index.setdefault(_normalize_key(str(name_fa)), record)
            for alias in entry.get("alternative_names") or []:
                alias_text = str(alias)
                if re.search(r"[\u0600-\u06ff]", alias_text):
                    fa_index.setdefault(
                        _normalize_key(alias_text),
                        record,
                    )

    return alias_index, fa_index, entries_by_id


def _get_indexes() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    global _ALIAS_INDEX, _FA_INDEX, _ENTRIES_BY_ID
    if (
        _ALIAS_INDEX is None
        or _FA_INDEX is None
        or _ENTRIES_BY_ID is None
    ):
        _ALIAS_INDEX, _FA_INDEX, _ENTRIES_BY_ID = build_canonical_indexes()
    return _ALIAS_INDEX, _FA_INDEX, _ENTRIES_BY_ID


def reset_canonical_cache() -> None:
    """Clear cached indexes (useful in tests)."""
    global _ALIAS_INDEX, _FA_INDEX, _ENTRIES_BY_ID
    _ALIAS_INDEX = None
    _FA_INDEX = None
    _ENTRIES_BY_ID = None


def lookup_canonical(name_en: str) -> dict[str, Any] | None:
    """Exact case-insensitive alias lookup for an English food name."""
    alias_index, _fa_index, _entries = _get_indexes()
    return alias_index.get(_normalize_key(name_en))


def lookup_canonical_fa(name_fa: str) -> dict[str, Any] | None:
    """Exact case-insensitive lookup for a Persian food name."""
    _alias_index, fa_index, _entries = _get_indexes()
    return fa_index.get(_normalize_key(name_fa))


def verified_aliases_for(entry_id: str) -> list[str]:
    """Return deduplicated verified aliases for a knowledge entry."""
    _alias_index, _fa_index, entries_by_id = _get_indexes()
    entry = entries_by_id.get(entry_id)
    if not entry:
        return []

    canonical_en = _normalize_key(str(entry.get("name_en") or ""))
    canonical_fa = _normalize_key(str(entry.get("name_fa") or ""))
    aliases: list[str] = []
    seen: set[str] = set()

    for alias in entry.get("alternative_names") or []:
        text = _collapse_spaces(str(alias))
        if not text:
            continue
        key = _normalize_key(text)
        if not key or key in seen:
            continue
        if key in {canonical_en, canonical_fa}:
            continue
        seen.add(key)
        aliases.append(text)
    return aliases


def sanitize_alternative_names(
    *,
    item_name: str,
    candidates: list[str],
    entry_id: str | None,
    diagnostics: NormalizationDiagnostics | None = None,
) -> list[str]:
    """
    Keep only verified knowledge aliases for canonical foods.

    Reject model-invented aliases (diagnostics only). Unknown foods get [].
    """
    if not entry_id:
        for alias in candidates:
            text = _collapse_spaces(str(alias))
            if not text:
                continue
            if diagnostics is not None:
                diagnostics.rejected_alternative_names.append({
                    "item": item_name,
                    "alias": text,
                    "reason": "unknown_food_unvalidated_alias",
                })
        return []

    verified = verified_aliases_for(entry_id)
    verified_keys = {_normalize_key(alias) for alias in verified}
    _alias_index, _fa_index, entries_by_id = _get_indexes()
    entry = entries_by_id.get(entry_id) or {}
    canonical_keys = {
        _normalize_key(str(entry.get("name_en") or "")),
        _normalize_key(str(entry.get("name_fa") or "")),
    }

    for alias in candidates:
        text = _collapse_spaces(str(alias))
        if not text:
            continue
        key = _normalize_key(text)
        if key in canonical_keys:
            if diagnostics is not None:
                diagnostics.rejected_alternative_names.append({
                    "item": item_name,
                    "alias": text,
                    "reason": "identical_to_canonical_name",
                })
            continue
        if key in verified_keys:
            continue

        # Alias for a different food identity, or unverified invention.
        other = lookup_canonical(text) or lookup_canonical_fa(text)
        reason = "unverified_model_alias"
        if other and other.get("id") != entry_id:
            reason = "different_food_identity"
        if diagnostics is not None:
            diagnostics.rejected_alternative_names.append({
                "item": item_name,
                "alias": text,
                "reason": reason,
            })

    return verified


def _contains_inference_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in INFERENCE_MARKERS)


def _is_absence_claim(text: str) -> bool:
    """
    Detect claims that an ingredient is absent.

    Phrases like "not visible" are inference markers, not absence claims.
    """
    stripped = text.lower()
    for marker in sorted(INFERENCE_MARKERS, key=len, reverse=True):
        stripped = stripped.replace(marker, " ")
    stripped = _collapse_spaces(stripped)
    return any(
        re.search(pattern, stripped) for pattern in ABSENCE_PATTERNS
    )


def _strip_marker_phrases(text: str) -> str:
    cleaned = text
    # Remove parenthetical notes first.
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    for marker in sorted(INFERENCE_MARKERS, key=len, reverse=True):
        cleaned = re.sub(
            re.escape(marker),
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"[,:;]+$", "", cleaned)
    return _collapse_spaces(cleaned)


def _core_ingredient_key(text: str) -> str:
    cleaned = _strip_marker_phrases(text).lower()
    cleaned = re.sub(
        r"\b(fresh|finely|diced|chopped|sliced|cooked|"
        r"light|dark|green|red|brown|white|yellow|orange|"
        r"long.grain|sprigs?|chunks?|pieces?|leaves?)\b",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"[^a-z0-9\u0600-\u06ff\s-]", " ", cleaned)
    return _collapse_spaces(cleaned)


def _dedupe_list(
    values: list[str],
    *,
    on_remove: Callable[[str], None] | None = None,
) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = _core_ingredient_key(value) or _normalize_key(value)
        if not key:
            key = _normalize_key(value)
        if key in seen:
            if on_remove is not None:
                on_remove(value)
            continue
        seen.add(key)
        result.append(value)
    return result


def normalize_ingredient_lists(
    visible: list[str],
    inferred: list[str],
    *,
    diagnostics: NormalizationDiagnostics | None = None,
    item_name: str = "",
) -> tuple[list[str], list[str]]:
    """Move explicitly inferred/uncertain visible entries and dedupe."""
    new_visible: list[str] = []
    new_inferred = list(inferred)

    for value in visible:
        text = _collapse_spaces(str(value))
        if not text:
            continue

        if _is_absence_claim(text):
            # Preserve absence statements; do not invent presence.
            new_visible.append(text)
            continue

        if _contains_inference_marker(text):
            cleaned = _strip_marker_phrases(text)
            if not cleaned:
                continue
            if _is_absence_claim(cleaned):
                new_visible.append(text)
                continue
            new_inferred.append(cleaned)
            if diagnostics is not None:
                diagnostics.ingredients_moved.append({
                    "item": item_name,
                    "from": "visible_ingredients",
                    "to": "inferred_ingredients",
                    "original": text,
                    "normalized": cleaned,
                })
            continue

        new_visible.append(text)

    def _track_duplicate(bucket: str) -> Callable[[str], None]:
        def _on_remove(value: str) -> None:
            if diagnostics is not None:
                diagnostics.duplicates_removed.append({
                    "item": item_name,
                    "list": bucket,
                    "value": value,
                })

        return _on_remove

    new_visible = _dedupe_list(
        new_visible,
        on_remove=_track_duplicate("visible_ingredients"),
    )
    new_inferred = _dedupe_list(
        new_inferred,
        on_remove=_track_duplicate("inferred_ingredients"),
    )

    # Drop inferred entries already covered by a visible core match.
    visible_keys = {
        _core_ingredient_key(value) for value in new_visible
    }
    filtered_inferred: list[str] = []
    for value in new_inferred:
        key = _core_ingredient_key(value)
        if key and key in visible_keys:
            if diagnostics is not None:
                diagnostics.duplicates_removed.append({
                    "item": item_name,
                    "list": "inferred_ingredients",
                    "value": value,
                    "reason": "already_visible",
                })
            continue
        filtered_inferred.append(value)

    return new_visible, filtered_inferred


def normalize_cooking_method(method: str) -> str:
    """Map weak presentation phrases to unknown; keep real methods."""
    text = _collapse_spaces(str(method))
    lowered = text.lower()

    if lowered in WEAK_COOKING_METHODS:
        return "unknown"

    weak_fragments = (
        "after serving",
        "served separately",
        "garnished",
        "presentation",
        "traditionally",
        "decorative",
        "fresh garnish",
    )
    if any(fragment in lowered for fragment in weak_fragments):
        return "unknown"

    if not text:
        return "unknown"

    return text


def generate_uncertainties(
    recognition: dict[str, Any],
) -> list[str]:
    """Build evidence-based uncertainties from normalized content."""
    statements: list[str] = []
    existing = [
        _collapse_spaces(str(value))
        for value in (recognition.get("uncertainties") or [])
        if str(value).strip()
    ]
    statements.extend(existing)

    for item in recognition.get("items") or []:
        name = str(item.get("name_en") or "item")
        visible = [
            str(value) for value in (item.get("visible_ingredients") or [])
        ]
        inferred = [
            str(value)
            for value in (item.get("inferred_ingredients") or [])
        ]
        cooking = str(item.get("cooking_method") or "").strip().lower()

        for value in inferred:
            cleaned = _collapse_spaces(value)
            if not cleaned:
                continue
            statements.append(
                f"{cleaned} in {name} is visually unverified"
            )

        visible_blob = " ".join(visible).lower()
        inferred_blob = " ".join(inferred).lower()
        combined = f"{visible_blob} {inferred_blob} {name.lower()}"
        existing_blob = " ".join(statements).lower()

        if (
            "meat" in combined
            and not any(species in combined for species in MEAT_SPECIES)
            and "meat species" not in existing_blob
        ):
            statements.append(
                f"meat species for {name} is unknown"
            )

        if (
            "stew" in name.lower()
            or "herb stew" in visible_blob
        ) and "herb composition" not in existing_blob and "exact herb" not in existing_blob:
            statements.append(
                f"exact herb composition for {name} is unknown"
            )

        if any(
            token in visible_blob
            for token in ("dried lime", "persian lime", "dried persian lime")
        ) and "lime identity" not in existing_blob:
            statements.append(
                f"dried Persian lime identity in {name} is visually "
                "unverified"
            )

        yellow_rice = any(
            token in visible_blob
            for token in (
                "yellow",
                "orange-colored",
                "orange coloured",
                "saffron-colored",
                "saffron coloured",
            )
        )
        claims_saffron = (
            "saffron" in name.lower()
            or "زعفرانی" in str(item.get("name_fa") or "")
            or "saffron" in inferred_blob
        )
        if (
            yellow_rice
            and claims_saffron
            and "coloring" not in existing_blob
            and "color alone" not in existing_blob
        ):
            statements.append(
                f"yellow/orange rice coloring for {name} is unverified; "
                "saffron is not confirmed by color alone"
            )

        canonical = lookup_canonical(name)
        kind = (canonical or {}).get("kind", "dish")
        skip_cooking_uncertainty = (
            "garnish" in name.lower()
            or kind in {"garnish", "herb", "ingredient"}
        )
        if cooking in {"", "unknown"} and not skip_cooking_uncertainty:
            statements.append(
                f"cooking method for {name} is unknown"
            )

        for value in visible + inferred:
            lowered = value.lower()
            if any(
                marker in lowered
                for marker in ("probably", "possibly", "likely")
            ):
                statements.append(
                    f"uncertain ingredient description in {name}: "
                    f"{_collapse_spaces(value)}"
                )

    # Deduplicate while preserving order / near-duplicates.
    deduped: list[str] = []
    seen: set[str] = set()
    for statement in statements:
        key = _normalize_key(statement)
        if key in seen:
            continue
        # Skip near-duplicate meat-species lines.
        if "meat species" in key and any(
            "meat species" in prior for prior in seen
        ):
            continue
        seen.add(key)
        deduped.append(statement)
    return deduped


def normalize_food_names(
    item: dict[str, Any],
    *,
    diagnostics: NormalizationDiagnostics | None = None,
) -> dict[str, Any]:
    """Apply unambiguous canonical bilingual naming and verified aliases."""
    updated = dict(item)
    name_en = str(updated.get("name_en") or "").strip()
    name_fa = str(updated.get("name_fa") or "").strip()
    original_alternatives = [
        _collapse_spaces(str(value))
        for value in (updated.get("alternative_names") or [])
        if str(value).strip()
    ]
    # Candidate aliases include prior alternatives plus pre-correction names.
    candidate_aliases = list(original_alternatives)

    en_match = lookup_canonical(name_en) if name_en else None
    fa_match = lookup_canonical_fa(name_fa) if name_fa else None

    if en_match and fa_match and en_match["id"] != fa_match["id"]:
        warning = (
            f"English/Persian name disagreement for "
            f"{name_en!r} / {name_fa!r}"
        )
        if diagnostics is not None:
            diagnostics.name_disagreement_warnings.append(warning)

    if en_match:
        canonical_en = en_match["name_en"]
        canonical_fa = en_match["name_fa"]
        if name_en != canonical_en or name_fa != canonical_fa:
            if diagnostics is not None:
                diagnostics.canonical_name_corrections.append({
                    "from_en": name_en,
                    "to_en": canonical_en,
                    "from_fa": name_fa,
                    "to_fa": canonical_fa,
                    "id": en_match["id"],
                })
            # Keep rejected originals for diagnostics via sanitize, not aliases.
            if (
                name_en
                and name_en not in candidate_aliases
                and _normalize_key(name_en) != _normalize_key(canonical_en)
            ):
                candidate_aliases.append(name_en)
            if (
                name_fa
                and name_fa not in candidate_aliases
                and _normalize_key(name_fa) != _normalize_key(canonical_fa)
            ):
                candidate_aliases.append(name_fa)
            updated["name_en"] = canonical_en
            updated["name_fa"] = canonical_fa

        updated["alternative_names"] = sanitize_alternative_names(
            item_name=str(updated.get("name_en") or name_en),
            candidates=candidate_aliases,
            entry_id=str(en_match["id"]),
            diagnostics=diagnostics,
        )
        return updated

    # Unknown / international food: preserve identity, clear unvalidated aliases.
    updated["alternative_names"] = sanitize_alternative_names(
        item_name=name_en or name_fa or "unknown",
        candidates=candidate_aliases,
        entry_id=None,
        diagnostics=diagnostics,
    )
    return updated


def normalize_recognition(
    recognition: dict[str, Any],
    *,
    diagnostics: NormalizationDiagnostics | None = None,
) -> dict[str, Any]:
    """
    Deterministically normalize a recognition payload.

    Does not mutate the input. Idempotent for canonical knowledge.
    """
    started = time.perf_counter()
    diag = diagnostics if diagnostics is not None else NormalizationDiagnostics()
    raw = copy.deepcopy(recognition)
    result = copy.deepcopy(recognition)

    if not isinstance(result, dict):
        raise TypeError("recognition must be a dict")

    dish_en = str(result.get("dish_name_en") or "").strip()
    dish_fa = str(result.get("dish_name_fa") or "").strip()
    dish_item = {
        "name_en": dish_en,
        "name_fa": dish_fa,
        "alternative_names": [],
    }
    normalized_dish = normalize_food_names(
        dish_item,
        diagnostics=diag,
    )
    result["dish_name_en"] = normalized_dish["name_en"]
    result["dish_name_fa"] = normalized_dish["name_fa"]

    items = result.get("items") or []
    normalized_items: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        current = dict(item)
        current = normalize_food_names(current, diagnostics=diag)

        visible = [
            str(value)
            for value in (current.get("visible_ingredients") or [])
        ]
        inferred = [
            str(value)
            for value in (current.get("inferred_ingredients") or [])
        ]
        visible, inferred = normalize_ingredient_lists(
            visible,
            inferred,
            diagnostics=diag,
            item_name=str(current.get("name_en") or ""),
        )
        current["visible_ingredients"] = visible
        current["inferred_ingredients"] = inferred

        original_method = str(current.get("cooking_method") or "")
        new_method = normalize_cooking_method(original_method)
        if new_method != original_method:
            diag.cooking_method_changes.append({
                "item": str(current.get("name_en") or ""),
                "from": original_method,
                "to": new_method,
            })
        current["cooking_method"] = new_method
        current["alternative_names"] = list(
            current.get("alternative_names") or []
        )
        normalized_items.append(current)

    result["items"] = normalized_items

    before_uncertainties = [
        str(value) for value in (result.get("uncertainties") or [])
    ]
    generated = generate_uncertainties(result)
    result["uncertainties"] = generated
    for statement in generated:
        if statement not in before_uncertainties:
            diag.uncertainties_generated.append(statement)

    diag.duration_seconds = round(time.perf_counter() - started, 4)

    # raw is an untouched deep copy of the input for the non-mutation contract.
    _ = raw
    return result


def normalize_recognition_with_diagnostics(
    recognition: dict[str, Any],
) -> tuple[dict[str, Any], NormalizationDiagnostics]:
    """Normalize and return diagnostics for debugging/benchmarks."""
    diagnostics = NormalizationDiagnostics()
    normalized = normalize_recognition(
        recognition,
        diagnostics=diagnostics,
    )
    return normalized, diagnostics
