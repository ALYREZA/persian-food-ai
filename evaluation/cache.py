"""Prediction caching keyed by image content and run configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Content hash of an image file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_text_sha256(path: str | Path) -> str:
    return text_sha256(Path(path).read_text(encoding="utf-8"))


def config_fingerprint(config: dict[str, Any]) -> str:
    """Stable fingerprint for model/prompt/runtime configuration."""
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return text_sha256(payload)[:16]


def prediction_cache_key(
    *,
    image_hash: str,
    config_hash: str,
    prompt_hash: str,
    knowledge_hash: str,
    run_index: int = 1,
) -> str:
    raw = "|".join([
        image_hash,
        config_hash,
        prompt_hash,
        knowledge_hash,
        str(run_index),
    ])
    return text_sha256(raw)[:32]


def cache_path(cache_dir: str | Path, key: str) -> Path:
    return Path(cache_dir) / f"{key}.json"


def load_cached_prediction(
    cache_dir: str | Path,
    key: str,
) -> dict[str, Any] | None:
    path = cache_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def save_cached_prediction(
    cache_dir: str | Path,
    key: str,
    payload: dict[str, Any],
) -> Path:
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = cache_path(directory, key)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def build_run_fingerprint(
    *,
    model: str,
    image_size: int,
    num_ctx: int,
    num_predict: int,
    temperature: float,
    prompt_path: str | Path,
    knowledge_path: str | Path,
) -> dict[str, Any]:
    """Collect hashes used for cache keys and report metadata."""
    prompt_hash = file_text_sha256(prompt_path)
    knowledge_hash = file_text_sha256(knowledge_path)
    config = {
        "model": model,
        "image_size": image_size,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "temperature": temperature,
        "prompt_hash": prompt_hash,
        "knowledge_hash": knowledge_hash,
    }
    return {
        "prompt_hash": prompt_hash,
        "knowledge_hash": knowledge_hash,
        "config_hash": config_fingerprint(config),
        "config": config,
    }
