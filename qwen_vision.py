"""Local food recognition via Qwen3-VL through Ollama."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import ollama
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ValidationError

from food_normalizer import (
    NormalizationDiagnostics,
    normalize_recognition_with_diagnostics,
)


MODULE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = MODULE_DIR / "prompts" / "recognition.txt"
KNOWLEDGE_PATH = MODULE_DIR / "knowledge" / "persian_foods.json"

USER_PROMPT = (
    "Identify this meal and its distinct visible food items. "
    "Use only visual evidence. Separate garnishes from main dishes. "
    "Treat white rice topped with saffron-colored rice as one rice item "
    "unless they are clearly separate servings."
)

CORRECTION_PROMPT = (
    "Your previous JSON response had problems. "
    "Return corrected JSON only, matching the schema. "
    "Fix these issues:\n{issues}"
)


# ==========================================
# Output schemas
# ==========================================

class FoodItem(BaseModel):
    name_fa: str
    name_en: str
    visible_ingredients: list[str]
    inferred_ingredients: list[str]
    cooking_method: str
    alternative_names: list[str]


class FoodRecognition(BaseModel):
    is_food: bool
    cuisine: str
    dish_name_fa: str
    dish_name_en: str
    items: list[FoodItem]
    uncertainties: list[str]


# ==========================================
# Configuration
# ==========================================

class ConfigError(ValueError):
    """Raised when a vision configuration value is invalid."""


@dataclass(frozen=True)
class VisionConfig:
    model: str = "qwen3-vl:4b-instruct"
    image_size: int = 1024
    num_ctx: int = 8192
    num_predict: int = 2048
    temperature: float = 0.0
    keep_alive: str = "5m"
    timeout: float = 180.0
    stream: bool = True


@dataclass
class InferenceMetrics:
    total_seconds: float = 0.0
    load_seconds: float | None = None
    prompt_eval_seconds: float | None = None
    eval_seconds: float | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    tokens_per_second: float | None = None
    cold_start: bool | None = None
    used_correction: bool = False
    semantic_warnings: list[str] = field(default_factory=list)
    json_valid: bool = False
    item_count: int = 0
    normalization_seconds: float | None = None
    vision_seconds: float | None = None


_LAST_METRICS: InferenceMetrics | None = None
_LAST_DIAGNOSTICS: dict[str, Any] | None = None


def get_last_metrics() -> InferenceMetrics | None:
    """Return metrics from the most recent recognition call."""
    return _LAST_METRICS


def get_last_diagnostics() -> dict[str, Any] | None:
    """Return raw/normalized diagnostics from the latest run, if enabled."""
    return _LAST_DIAGNOSTICS


def diagnostics_enabled(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    value = env.get("VISION_DIAGNOSTICS", "false")
    try:
        return _parse_bool(value, "VISION_DIAGNOSTICS")
    except ConfigError:
        return False


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(
        f"Invalid boolean for {name}: {value!r}. "
        "Use true/false."
    )


def _parse_positive_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ConfigError(
            f"Invalid integer for {name}: {value!r}"
        ) from exc
    if parsed <= 0:
        raise ConfigError(f"{name} must be > 0, got {parsed}")
    return parsed


def _parse_non_negative_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ConfigError(
            f"Invalid number for {name}: {value!r}"
        ) from exc
    if parsed < 0:
        raise ConfigError(f"{name} must be >= 0, got {parsed}")
    return parsed


def load_config(
    environ: dict[str, str] | None = None,
) -> VisionConfig:
    """Load vision settings from environment variables."""
    env = os.environ if environ is None else environ

    model = env.get("VISION_MODEL", "qwen3-vl:4b-instruct").strip()
    if not model:
        raise ConfigError("VISION_MODEL must not be empty")

    image_size = _parse_positive_int(
        env.get("VISION_IMAGE_SIZE", "1024"),
        "VISION_IMAGE_SIZE",
    )
    num_ctx = _parse_positive_int(
        env.get("VISION_NUM_CTX", "8192"),
        "VISION_NUM_CTX",
    )
    num_predict = _parse_positive_int(
        env.get("VISION_NUM_PREDICT", "2048"),
        "VISION_NUM_PREDICT",
    )
    temperature = _parse_non_negative_float(
        env.get("VISION_TEMPERATURE", "0"),
        "VISION_TEMPERATURE",
    )
    keep_alive = env.get("VISION_KEEP_ALIVE", "5m").strip()
    if not keep_alive:
        raise ConfigError("VISION_KEEP_ALIVE must not be empty")

    timeout = _parse_non_negative_float(
        env.get("VISION_TIMEOUT", "180"),
        "VISION_TIMEOUT",
    )
    stream = _parse_bool(
        env.get("VISION_STREAM", "true"),
        "VISION_STREAM",
    )

    return VisionConfig(
        model=model,
        image_size=image_size,
        num_ctx=num_ctx,
        num_predict=num_predict,
        temperature=temperature,
        keep_alive=keep_alive,
        timeout=timeout,
        stream=stream,
    )


# Backwards-compatible module constant used by main.py metadata.
MODEL_NAME = os.getenv("VISION_MODEL", "qwen3-vl:4b-instruct")


# ==========================================
# Prompt and knowledge loading
# ==========================================

def load_persian_foods(
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load the curated Persian food knowledge database."""
    knowledge_path = path or KNOWLEDGE_PATH
    if not knowledge_path.is_file():
        raise FileNotFoundError(
            f"Knowledge file not found: {knowledge_path}"
        )

    data = json.loads(
        knowledge_path.read_text(encoding="utf-8")
    )
    if not isinstance(data, list):
        raise ValueError(
            "persian_foods.json must contain a JSON array"
        )
    return data


def format_persian_knowledge(
    foods: list[dict[str, Any]] | None = None,
) -> str:
    """Format knowledge entries into concise prompt bullets."""
    entries = foods if foods is not None else load_persian_foods()
    # Keep the vision prompt focused on dishes; garnishes/herbs are used
    # by the deterministic normalizer, not injected into the 4B prompt.
    entries = [
        food for food in entries
        if food.get("kind", "dish") == "dish"
    ]
    lines: list[str] = []

    for food in entries:
        name_en = food.get("name_en", "Unknown")
        name_fa = food.get("name_fa", "")
        visuals = food.get("visual_characteristics") or []
        distinguishing = (
            food.get("distinguishing_characteristics") or []
        )
        cue = "; ".join(visuals[:4])
        note = distinguishing[0] if distinguishing else ""
        line = f"- {name_en} ({name_fa}): {cue}"
        if note:
            line += f". Note: {note}"
        lines.append(line)

    return "\n".join(lines)


def load_system_prompt(
    prompt_path: Path | None = None,
    knowledge_path: Path | None = None,
) -> str:
    """Load and assemble the recognition system prompt."""
    path = prompt_path or PROMPT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    template = path.read_text(encoding="utf-8")
    foods = load_persian_foods(knowledge_path)
    knowledge_block = format_persian_knowledge(foods)
    return template.replace(
        "{persian_knowledge}",
        knowledge_block,
    ).strip()


# ==========================================
# Image preprocessing
# ==========================================

class ImageProcessingError(ValueError):
    """Raised when an image cannot be prepared for inference."""


def prepare_image(
    image_path: str | Path,
    max_size: int = 1024,
) -> bytes:
    """Correct orientation, convert to RGB, and resize JPEG bytes."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if max_size <= 0:
        raise ConfigError(
            f"Image size must be > 0, got {max_size}"
        )

    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image = image.convert("RGB")
            image.thumbnail(
                (max_size, max_size),
                Image.Resampling.LANCZOS,
            )
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            return buffer.getvalue()
    except UnidentifiedImageError as exc:
        raise ImageProcessingError(
            f"Corrupted or unsupported image: {path}"
        ) from exc
    except OSError as exc:
        raise ImageProcessingError(
            f"Failed to read image: {path} ({exc})"
        ) from exc


# ==========================================
# Parsing and structural validation
# ==========================================

class RecognitionError(RuntimeError):
    """Raised when recognition fails structurally."""


def extract_json_text(raw: str) -> str:
    """Extract a JSON object from a model response."""
    text = raw.strip()
    if not text:
        raise RecognitionError("Empty model response")

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise RecognitionError(
            "Truncated or invalid JSON in model response"
        )

    candidate = text[start:end + 1]
    try:
        json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise RecognitionError(
            "Truncated or invalid JSON in model response"
        ) from exc
    return candidate


def parse_recognition(raw: str) -> FoodRecognition:
    """Parse and validate structured recognition JSON."""
    payload = extract_json_text(raw)
    try:
        result = FoodRecognition.model_validate_json(payload)
    except ValidationError as exc:
        raise RecognitionError(
            f"Response missing required fields: {exc}"
        ) from exc

    if result.is_food and not result.items:
        raise RecognitionError(
            "Food recognition returned no food items"
        )

    return result


def find_duplicate_items(
    items: list[FoodItem],
) -> list[str]:
    """Detect duplicate food items by normalized English name."""
    seen: dict[str, int] = {}
    duplicates: list[str] = []

    for item in items:
        key = item.name_en.strip().lower()
        if not key:
            continue
        seen[key] = seen.get(key, 0) + 1

    for name, count in seen.items():
        if count > 1:
            duplicates.append(name)

    return duplicates


# ==========================================
# Semantic validation (warnings only)
# ==========================================

_RICE_KEYWORDS = (
    "rice",
    "chelow",
    "polo",
    "polow",
    "berenj",
    "برنج",
    "چلو",
    "پلو",
)

_BARBERRY_KEYWORDS = (
    "barberry",
    "barberries",
    "zereshk",
    "زرشک",
)

_ZERESHK_KEYWORDS = (
    "zereshk",
    "barberry",
    "زرشک",
)


def _text_blob(item: FoodItem) -> str:
    parts = [
        item.name_en,
        item.name_fa,
        " ".join(item.visible_ingredients),
        " ".join(item.inferred_ingredients),
        " ".join(item.alternative_names),
        item.cooking_method,
    ]
    return " ".join(parts).lower()


def _is_rice_item(item: FoodItem) -> bool:
    blob = _text_blob(item)
    return any(token in blob for token in _RICE_KEYWORDS)


def _claims_zereshk(item: FoodItem) -> bool:
    name_blob = f"{item.name_en} {item.name_fa}".lower()
    return any(token in name_blob for token in _ZERESHK_KEYWORDS)


def _has_barberry_evidence(item: FoodItem) -> bool:
    visible = " ".join(item.visible_ingredients).lower()
    return any(token in visible for token in _BARBERRY_KEYWORDS)


def semantic_validate(
    result: FoodRecognition,
) -> list[str]:
    """Flag likely contradictions without rewriting predictions."""
    warnings: list[str] = []

    if not result.is_food:
        return warnings

    duplicates = find_duplicate_items(result.items)
    for name in duplicates:
        warnings.append(f"Duplicate food item detected: {name}")

    rice_items = [
        item for item in result.items if _is_rice_item(item)
    ]
    if len(rice_items) >= 2:
        names = ", ".join(item.name_en for item in rice_items)
        warnings.append(
            "Multiple rice dishes reported; white rice topped "
            f"with saffron rice is usually one item ({names})"
        )

    for item in result.items:
        if _claims_zereshk(item) and not _has_barberry_evidence(item):
            warnings.append(
                f"{item.name_en} claimed without visible "
                "barberry evidence"
            )

        visible_lower = [
            value.lower() for value in item.visible_ingredients
        ]
        for value in item.visible_ingredients:
            lowered = value.lower()
            if (
                "inferred" in lowered
                or "not visible" in lowered
                or "not directly" in lowered
            ):
                warnings.append(
                    f"Visible ingredient entry looks inferred "
                    f"for {item.name_en}: {value}"
                )
        for inferred in item.inferred_ingredients:
            if inferred.lower() in visible_lower:
                warnings.append(
                    f"Ingredient listed as both visible and "
                    f"inferred: {inferred}"
                )

        name_en = item.name_en.lower()
        visible_blob = " ".join(item.visible_ingredients).lower()

        if "fesenjan" in name_en or "فسنجان" in item.name_fa:
            if "walnut" not in visible_blob and "pomegranate" not in visible_blob:
                warnings.append(
                    "Fesenjan claimed without walnut/pomegranate "
                    "visual evidence"
                )

        if "zereshk" in name_en or "زرشک" in item.name_fa:
            if "barberr" not in visible_blob and "زرشک" not in visible_blob:
                # Already covered above; keep single clear warning.
                pass

        cooking = item.cooking_method.strip().lower()
        if cooking in {"", "unknown"}:
            continue
        weak_methods = {"fried", "grilled", "baked", "steamed"}
        if cooking in weak_methods and not visible_blob:
            warnings.append(
                f"Cooking method '{item.cooking_method}' assigned "
                f"for {item.name_en} without ingredient evidence"
            )

    if result.is_food and not result.uncertainties:
        ambiguous_signals = any(
            "unknown" in _text_blob(item)
            or "possible" in _text_blob(item)
            or "likely" in _text_blob(item)
            or "inferred" in " ".join(
                item.visible_ingredients
            ).lower()
            for item in result.items
        )
        meat_without_species = any(
            "meat" in " ".join(item.visible_ingredients).lower()
            and not any(
                species in " ".join(item.visible_ingredients).lower()
                for species in (
                    "beef",
                    "lamb",
                    "chicken",
                    "veal",
                    "goat",
                    "mutton",
                )
            )
            for item in result.items
        )
        if ambiguous_signals or meat_without_species:
            warnings.append(
                "Ambiguous details present but uncertainties "
                "array is empty"
            )

    # Overconfident classification: named specialty dish with no
    # supporting visible ingredients.
    for item in result.items:
        specialty = item.name_en.strip().lower()
        if specialty in {"unknown", "food", "dish", ""}:
            continue
        if not item.visible_ingredients:
            warnings.append(
                f"Overconfident classification for {item.name_en}: "
                "no visible ingredients listed"
            )

    return warnings


def needs_corrective_inference(
    structural_error: str | None,
    warnings: list[str],
) -> bool:
    """Decide whether one corrective inference is warranted."""
    if structural_error:
        return True

    # Ingredient visible/inferred bleed is handled by food_normalizer.
    significant = (
        "without visible barberry evidence",
        "Multiple rice dishes reported",
        "Duplicate food item detected",
        "Overconfident classification",
    )
    return any(
        any(marker in warning for marker in significant)
        for warning in warnings
    )


# ==========================================
# Ollama inference
# ==========================================

def _ns_to_seconds(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value) / 1_000_000_000
    except (TypeError, ValueError):
        return None


def _metrics_from_response(
    response: dict[str, Any] | Any,
    total_seconds: float,
) -> InferenceMetrics:
    data = response
    if hasattr(response, "model_dump"):
        data = response.model_dump()
    elif not isinstance(response, dict):
        data = dict(getattr(response, "__dict__", {}) or {})

    load_seconds = _ns_to_seconds(data.get("load_duration"))
    prompt_eval_seconds = _ns_to_seconds(
        data.get("prompt_eval_duration")
    )
    eval_seconds = _ns_to_seconds(data.get("eval_duration"))
    prompt_eval_count = data.get("prompt_eval_count")
    eval_count = data.get("eval_count")

    tokens_per_second = None
    if eval_count and eval_seconds and eval_seconds > 0:
        tokens_per_second = round(eval_count / eval_seconds, 2)

    cold_start = None
    if load_seconds is not None:
        cold_start = load_seconds >= 1.0

    return InferenceMetrics(
        total_seconds=round(total_seconds, 2),
        load_seconds=(
            round(load_seconds, 2)
            if load_seconds is not None else None
        ),
        prompt_eval_seconds=(
            round(prompt_eval_seconds, 2)
            if prompt_eval_seconds is not None else None
        ),
        eval_seconds=(
            round(eval_seconds, 2)
            if eval_seconds is not None else None
        ),
        prompt_eval_count=prompt_eval_count,
        eval_count=eval_count,
        tokens_per_second=tokens_per_second,
        cold_start=cold_start,
    )


def _print_metrics(metrics: InferenceMetrics) -> None:
    print(
        f"\nInference completed in {metrics.total_seconds:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    details: list[str] = []
    if metrics.load_seconds is not None:
        details.append(f"load={metrics.load_seconds:.2f}s")
    if metrics.prompt_eval_seconds is not None:
        details.append(
            f"prompt_eval={metrics.prompt_eval_seconds:.2f}s"
        )
    if metrics.eval_seconds is not None:
        details.append(f"generation={metrics.eval_seconds:.2f}s")
    if metrics.eval_count is not None:
        details.append(f"tokens={metrics.eval_count}")
    if metrics.tokens_per_second is not None:
        details.append(f"tok/s={metrics.tokens_per_second}")
    if metrics.cold_start is not None:
        details.append(
            "cold_start" if metrics.cold_start else "warm"
        )
    if details:
        print(
            "Timing: " + ", ".join(details),
            file=sys.stderr,
            flush=True,
        )


def _create_client(config: VisionConfig) -> ollama.Client:
    return ollama.Client(timeout=config.timeout)


def _chat_once(
    client: ollama.Client,
    *,
    config: VisionConfig,
    system_prompt: str,
    user_content: str,
    image: bytes,
    stream_to_stderr: bool,
) -> tuple[str, dict[str, Any]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_content,
            "images": [image],
        },
    ]
    options = {
        "temperature": config.temperature,
        "num_ctx": config.num_ctx,
        "num_predict": config.num_predict,
        "repeat_penalty": 1.1,
        "seed": 42,
    }

    try:
        if config.stream:
            stream = client.chat(
                model=config.model,
                messages=messages,
                format=FoodRecognition.model_json_schema(),
                options=options,
                stream=True,
                keep_alive=config.keep_alive,
            )
            chunks: list[str] = []
            final_meta: dict[str, Any] = {}
            for chunk in stream:
                content = chunk.message.content or ""
                if stream_to_stderr:
                    print(
                        content,
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )
                chunks.append(content)
                if getattr(chunk, "done", False):
                    if hasattr(chunk, "model_dump"):
                        final_meta = chunk.model_dump()
                    else:
                        final_meta = {
                            "load_duration": getattr(
                                chunk, "load_duration", None
                            ),
                            "prompt_eval_duration": getattr(
                                chunk, "prompt_eval_duration", None
                            ),
                            "eval_duration": getattr(
                                chunk, "eval_duration", None
                            ),
                            "prompt_eval_count": getattr(
                                chunk, "prompt_eval_count", None
                            ),
                            "eval_count": getattr(
                                chunk, "eval_count", None
                            ),
                        }
            return "".join(chunks), final_meta

        response = client.chat(
            model=config.model,
            messages=messages,
            format=FoodRecognition.model_json_schema(),
            options=options,
            stream=False,
            keep_alive=config.keep_alive,
        )
        content = response.message.content or ""
        if stream_to_stderr:
            print(content, file=sys.stderr, flush=True)
        if hasattr(response, "model_dump"):
            meta = response.model_dump()
        else:
            meta = {}
        return content, meta

    except ollama.ResponseError as exc:
        message = str(exc)
        lower = message.lower()
        if "not found" in lower or "pull" in lower:
            raise RecognitionError(
                f"Model not found: {config.model}. "
                f"Run: ollama pull {config.model}"
            ) from exc
        raise RecognitionError(
            f"Ollama response error: {message}"
        ) from exc
    except Exception as exc:
        text = str(exc).lower()
        if "connect" in text or "connection" in text:
            raise RecognitionError(
                "Cannot connect to Ollama. "
                "Is the Ollama server running?"
            ) from exc
        if "timeout" in text or "timed out" in text:
            raise RecognitionError(
                f"Ollama request timed out after "
                f"{config.timeout}s"
            ) from exc
        raise


def _apply_normalization(
    result: FoodRecognition,
) -> tuple[FoodRecognition, dict[str, Any], NormalizationDiagnostics]:
    """Normalize, revalidate with Pydantic, and return diagnostics."""
    raw_payload = result.model_dump()
    normalized_payload, diagnostics = (
        normalize_recognition_with_diagnostics(raw_payload)
    )
    try:
        normalized = FoodRecognition.model_validate(normalized_payload)
    except ValidationError as exc:
        raise RecognitionError(
            f"Normalized recognition failed validation: {exc}"
        ) from exc
    return normalized, raw_payload, diagnostics


def _emit_diagnostics(
    *,
    raw_ollama_response: str | None,
    raw_payload: dict[str, Any],
    normalized_payload: dict[str, Any],
    diagnostics: NormalizationDiagnostics,
    semantic_warnings: list[str],
    metrics: InferenceMetrics,
    stream_to_stderr: bool,
) -> dict[str, Any]:
    payload = {
        "raw_ollama_response": raw_ollama_response,
        "parsed_before_normalization": raw_payload,
        "normalized_recognition": normalized_payload,
        "canonical_name_corrections": (
            diagnostics.canonical_name_corrections
        ),
        "rejected_alternative_names": (
            diagnostics.rejected_alternative_names
        ),
        "ingredients_moved": diagnostics.ingredients_moved,
        "duplicates_removed": diagnostics.duplicates_removed,
        "ingredient_warnings": diagnostics.ingredient_warnings,
        "uncertainties_generated": diagnostics.uncertainties_generated,
        "cooking_method_changes": diagnostics.cooking_method_changes,
        "name_disagreement_warnings": (
            diagnostics.name_disagreement_warnings
        ),
        "semantic_validation_warnings": semantic_warnings,
        "normalization_seconds": diagnostics.duration_seconds,
        "vision_inference_seconds": metrics.vision_seconds,
        "post_processing_seconds": diagnostics.duration_seconds,
        "total_seconds": metrics.total_seconds,
    }

    if stream_to_stderr:
        print(
            "\nDiagnostics summary:",
            file=sys.stderr,
            flush=True,
        )
        print(
            json.dumps(
                {
                    "canonical_name_corrections": len(
                        diagnostics.canonical_name_corrections
                    ),
                    "rejected_alternative_names": len(
                        diagnostics.rejected_alternative_names
                    ),
                    "ingredients_moved": len(
                        diagnostics.ingredients_moved
                    ),
                    "duplicates_removed": len(
                        diagnostics.duplicates_removed
                    ),
                    "uncertainties_generated": len(
                        diagnostics.uncertainties_generated
                    ),
                    "semantic_validation_warnings": len(
                        semantic_warnings
                    ),
                    "normalization_seconds": (
                        diagnostics.duration_seconds
                    ),
                    "vision_inference_seconds": metrics.vision_seconds,
                },
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )

    diagnostics_path = os.getenv("VISION_DIAGNOSTICS_PATH", "").strip()
    if diagnostics_path:
        path = Path(diagnostics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if stream_to_stderr:
            print(
                f"Diagnostics written to {path}",
                file=sys.stderr,
                flush=True,
            )

    return payload


def recognize_food_with_metrics(
    image_path: str | Path,
    *,
    config: VisionConfig | None = None,
    stream_to_stderr: bool = True,
    allow_correction: bool = True,
    enable_diagnostics: bool | None = None,
) -> tuple[dict[str, Any], InferenceMetrics]:
    """Recognize food and return structured data plus metrics."""
    global _LAST_METRICS, _LAST_DIAGNOSTICS

    cfg = config or load_config()
    start = time.perf_counter()
    show_diagnostics = (
        diagnostics_enabled()
        if enable_diagnostics is None
        else enable_diagnostics
    )

    if stream_to_stderr:
        print(f"Model: {cfg.model}", file=sys.stderr, flush=True)
        print(
            f"Config: image_size={cfg.image_size}, "
            f"num_ctx={cfg.num_ctx}, "
            f"num_predict={cfg.num_predict}, "
            f"temperature={cfg.temperature}",
            file=sys.stderr,
            flush=True,
        )
        print("Preparing image...", file=sys.stderr, flush=True)

    image = prepare_image(image_path, max_size=cfg.image_size)
    system_prompt = load_system_prompt()
    client = _create_client(cfg)

    if stream_to_stderr:
        print(
            "Sending request to Ollama...",
            file=sys.stderr,
            flush=True,
        )

    vision_started = time.perf_counter()
    raw_response, meta = _chat_once(
        client,
        config=cfg,
        system_prompt=system_prompt,
        user_content=USER_PROMPT,
        image=image,
        stream_to_stderr=stream_to_stderr,
    )
    vision_seconds = time.perf_counter() - vision_started

    structural_error: str | None = None
    result: FoodRecognition | None = None
    raw_payload: dict[str, Any] | None = None
    norm_diagnostics = NormalizationDiagnostics()
    warnings: list[str] = []

    try:
        parsed = parse_recognition(raw_response)
        result, raw_payload, norm_diagnostics = _apply_normalization(
            parsed
        )
        duplicates = find_duplicate_items(result.items)
        if duplicates:
            structural_error = (
                "Duplicate food items: " + ", ".join(duplicates)
            )
        warnings = semantic_validate(result)
    except RecognitionError as exc:
        structural_error = str(exc)
        warnings = [structural_error]

    used_correction = False
    if allow_correction and needs_corrective_inference(
        structural_error,
        warnings,
    ):
        used_correction = True
        if stream_to_stderr:
            print(
                "\n\nRunning one corrective inference...",
                file=sys.stderr,
                flush=True,
            )

        issue_lines = []
        if structural_error:
            issue_lines.append(f"- {structural_error}")
        for warning in warnings:
            issue_lines.append(f"- {warning}")

        correction_user = CORRECTION_PROMPT.format(
            issues="\n".join(issue_lines[:8])
        )
        correction_user += (
            "\n\nPrevious JSON:\n"
            + (raw_response.strip() or "{}")
        )

        correction_started = time.perf_counter()
        raw_response, meta = _chat_once(
            client,
            config=cfg,
            system_prompt=system_prompt,
            user_content=correction_user,
            image=image,
            stream_to_stderr=stream_to_stderr,
        )
        vision_seconds += time.perf_counter() - correction_started

        try:
            parsed = parse_recognition(raw_response)
            result, raw_payload, norm_diagnostics = (
                _apply_normalization(parsed)
            )
            warnings = semantic_validate(result)
            structural_error = None
        except RecognitionError as exc:
            structural_error = str(exc)
            warnings = [structural_error]

    elapsed = time.perf_counter() - start
    metrics = _metrics_from_response(meta, elapsed)
    metrics.used_correction = used_correction
    metrics.semantic_warnings = warnings
    metrics.vision_seconds = round(vision_seconds, 2)
    metrics.normalization_seconds = (
        round(norm_diagnostics.duration_seconds, 4)
    )

    if result is None:
        metrics.json_valid = False
        _LAST_METRICS = metrics
        _LAST_DIAGNOSTICS = None
        _print_metrics(metrics)
        raise RecognitionError(
            structural_error
            or "Food recognition failed after correction"
        )

    metrics.json_valid = True
    metrics.item_count = len(result.items)
    normalized_payload = result.model_dump()
    _LAST_METRICS = metrics

    if show_diagnostics and raw_payload is not None:
        _LAST_DIAGNOSTICS = _emit_diagnostics(
            raw_ollama_response=raw_response,
            raw_payload=raw_payload,
            normalized_payload=normalized_payload,
            diagnostics=norm_diagnostics,
            semantic_warnings=warnings,
            metrics=metrics,
            stream_to_stderr=stream_to_stderr,
        )
    else:
        _LAST_DIAGNOSTICS = None

    if stream_to_stderr:
        _print_metrics(metrics)
        if metrics.normalization_seconds is not None:
            print(
                f"Normalization: {metrics.normalization_seconds:.4f}s",
                file=sys.stderr,
                flush=True,
            )
        for warning in warnings:
            print(
                f"Semantic warning: {warning}",
                file=sys.stderr,
                flush=True,
            )
        for warning in norm_diagnostics.name_disagreement_warnings:
            print(
                f"Normalization warning: {warning}",
                file=sys.stderr,
                flush=True,
            )

    return normalized_payload, metrics


def recognize_food(image_path: str | Path) -> dict[str, Any]:
    """Public API: recognize food and return schema-compatible JSON."""
    result, _metrics = recognize_food_with_metrics(image_path)
    return result


# ==========================================
# CLI entry point
# ==========================================

def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    enable_diagnostics = False
    if "--diagnostics" in args:
        enable_diagnostics = True
        args = [arg for arg in args if arg != "--diagnostics"]

    if len(args) != 1:
        print(
            "Usage: python qwen_vision.py <image_path> [--diagnostics]",
            file=sys.stderr,
        )
        return 1

    image_path = args[0]

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    # Keep module-level MODEL_NAME aligned with runtime config.
    global MODEL_NAME
    MODEL_NAME = config.model

    if not Path(image_path).is_file():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return 1

    try:
        print(
            "Starting food recognition...",
            file=sys.stderr,
            flush=True,
        )
        result, _metrics = recognize_food_with_metrics(
            image_path,
            config=config,
            enable_diagnostics=enable_diagnostics or None,
        )
        print(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        return 0
    except (
        FileNotFoundError,
        ConfigError,
        ImageProcessingError,
        RecognitionError,
    ) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    sys.exit(main())
