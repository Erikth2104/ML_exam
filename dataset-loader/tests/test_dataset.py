"""Offline checks for dataset loading and annotations."""

import csv
import subprocess
import sys
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from dataset import MagicBrush, prepare


class DatasetTests(unittest.TestCase):
    @staticmethod
    def test_dataset_import_is_independent():
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from dataset import CocoGlide, MagicBrush; "
                    "assert 'detective_sam' not in sys.modules and 'torch' not in sys.modules"
                ),
            ],
            check=True,
        )

    def test_magicbrush_rejects_other_splits(self):
        with self.assertRaises(ValueError):
            MagicBrush(split="train")

    def test_manifest_matches_original_experiment(self):
        with (files("dataset") / "cocoglide_metadata.csv").open() as f:
            names = [row["name"] for row in csv.DictReader(f)]
        self.assertEqual(len(set(names)), 512)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare._write_manifest(root, sorted(names))
            with (root / "manifest.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1024)
            self.assertEqual([row["name"] for row in rows if row["kind"] == "edited"], names)
            original = prepare.DATA / "cocoglide/manifest.csv"
            if original.exists():
                self.assertEqual((root / "manifest.csv").read_bytes(), original.read_bytes())
