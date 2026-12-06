"""Duplicate image detection for dataset intake."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from evaluation.cache import file_sha256
from evaluation.schema import SUPPORTED_IMAGE_EXTENSIONS


def average_hash(image_path: str | Path, hash_size: int = 8) -> str:
    """Compute a simple average perceptual hash (hex string)."""
    path = Path(image_path)
    with Image.open(path) as source:
        image = source.convert("L").resize(
            (hash_size, hash_size),
            Image.Resampling.LANCZOS,
        )
        pixels = list(image.get_flattened_data())
    mean = sum(pixels) / max(len(pixels), 1)
    bits = "".join("1" if pixel >= mean else "0" for pixel in pixels)
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Hamming distance between two equal-length hex hashes."""
    if len(hash_a) != len(hash_b):
        raise ValueError("Hash lengths must match")
    value = int(hash_a, 16) ^ int(hash_b, 16)
    return value.bit_count()


def scan_image_hashes(
    directory: str | Path,
) -> list[dict[str, str]]:
    """Return content and perceptual hashes for images in a directory."""
    folder = Path(directory)
    rows: list[dict[str, str]] = []
    if not folder.is_dir():
        return rows
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        rows.append({
            "path": str(path),
            "name": path.name,
            "sha256": file_sha256(path),
            "phash": average_hash(path),
        })
    return rows


def find_duplicates(
    directory: str | Path,
    *,
    phash_threshold: int = 5,
) -> dict[str, list[dict[str, str]]]:
    """Find exact content duplicates and near-duplicate perceptual pairs."""
    rows = scan_image_hashes(directory)
    exact: dict[str, list[str]] = {}
    for row in rows:
        exact.setdefault(row["sha256"], []).append(row["name"])
    exact_groups = [
        {"sha256": digest, "files": names}
        for digest, names in exact.items()
        if len(names) > 1
    ]

    near: list[dict[str, str | int]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1:]:
            distance = hamming_distance(left["phash"], right["phash"])
            if distance <= phash_threshold:
                near.append({
                    "file_a": left["name"],
                    "file_b": right["name"],
                    "phash_distance": distance,
                })

    return {
        "exact_content_duplicates": exact_groups,
        "near_duplicates": near,
        "image_count": len(rows),
    }


def is_duplicate_of_existing(
    candidate: str | Path,
    directory: str | Path,
    *,
    phash_threshold: int = 5,
) -> dict[str, object]:
    """Check whether a candidate image collides with files already in directory."""
    candidate_path = Path(candidate)
    candidate_sha = file_sha256(candidate_path)
    candidate_phash = average_hash(candidate_path)
    collisions: list[dict[str, object]] = []
    for row in scan_image_hashes(directory):
        if row["sha256"] == candidate_sha:
            collisions.append({
                "type": "exact",
                "existing": row["name"],
                "sha256": row["sha256"],
            })
            continue
        distance = hamming_distance(candidate_phash, row["phash"])
        if distance <= phash_threshold:
            collisions.append({
                "type": "near",
                "existing": row["name"],
                "phash_distance": distance,
            })
    return {
        "is_duplicate": bool(collisions),
        "candidate": candidate_path.name,
        "collisions": collisions,
    }


def dataset_fingerprint(directory: str | Path) -> str:
    """Stable fingerprint of image contents in a directory."""
    digests = sorted(row["sha256"] for row in scan_image_hashes(directory))
    joined = "\n".join(digests).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()
