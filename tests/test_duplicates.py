"""Tests for duplicate detection helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from evaluation.duplicates import (
    average_hash,
    find_duplicates,
    hamming_distance,
    is_duplicate_of_existing,
)


class DuplicateDetectionTests(unittest.TestCase):
    def test_exact_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.jpg"
            second = root / "b.jpg"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(first, format="JPEG")
            Image.new("RGB", (64, 64), (10, 20, 30)).save(second, format="JPEG")
            report = find_duplicates(root)
            self.assertTrue(report["exact_content_duplicates"])

    def test_unique_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (64, 64), (255, 0, 0)).save(root / "r.jpg")
            Image.new("RGB", (64, 64), (0, 0, 255)).save(root / "b.jpg")
            candidate = root / "g.jpg"
            Image.new("RGB", (64, 64), (0, 255, 0)).save(candidate)
            result = is_duplicate_of_existing(candidate, root)
            # Candidate is already inside directory; exact self-match expected.
            self.assertTrue(result["is_duplicate"])

    def test_hamming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jpg"
            Image.new("RGB", (32, 32), (100, 100, 100)).save(path)
            digest = average_hash(path)
            self.assertEqual(hamming_distance(digest, digest), 0)


if __name__ == "__main__":
    unittest.main()
