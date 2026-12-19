"""Offline checks for dataset loading and annotations."""

import csv
import subprocess
import sys
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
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

    def test_cocoglide_pairs_by_mask_name_and_reuses_cache(self):
        rows = [
            {
                "label": 1,
                "image": {"path": "glide_inpainting_val2017_114871_up.png", "bytes": b"edited"},
                "mask": {"path": "dining table_114871_mask.png", "bytes": b"mask"},
            },
            {
                "label": 0,
                "image": {"path": "dining table_114871.png", "bytes": b"original"},
                "mask": None,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "glide.parquet"
            pq.write_table(pa.Table.from_pylist(rows), shard)
            root = Path(tmp) / "cocoglide"
            with patch.object(prepare, "hf_hub_download", return_value=shard) as download:
                for _ in range(2):
                    names = prepare._prepare(root, 1, prepare._download_cocoglide)
                    self.assertEqual(names, ["dining_table_114871"])
                download.assert_called_once_with(
                    "nebula/CocoGlide",
                    "data/glide-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=prepare.COCOGLIDE_REVISION,
                )
            for role, expected in [
                ("source", b"original"),
                ("target", b"edited"),
                ("mask", b"mask"),
            ]:
                self.assertEqual((root / role / "dining_table_114871.png").read_bytes(), expected)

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
