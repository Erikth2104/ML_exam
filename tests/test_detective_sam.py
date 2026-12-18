"""Offline checks for the public API, without requiring model weights or datasets."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import detective_sam
from dataset import CocoGlide, MagicBrush, prepare
from detective_sam import api


class ApiTests(unittest.TestCase):
    def test_dataset_import_is_independent(self):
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

    def test_auto_device(self):
        for mps, cuda, expected in [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")]:
            with (
                patch.object(torch.backends.mps, "is_available", return_value=mps),
                patch.object(torch.cuda, "is_available", return_value=cuda),
            ):
                self.assertEqual(detective_sam.auto_device(), expected)

    def test_magicbrush_rejects_other_splits(self):
        with self.assertRaises(ValueError):
            MagicBrush(split="train")

    def test_detection_and_evaluation_share_runner(self):
        api._runner.cache_clear()
        self.addCleanup(api._runner.cache_clear)
        config = SimpleNamespace(img_size=16, perturbation_type="none", perturbation_intensity=0.0)
        probability = np.full((16, 16), 0.5, dtype=np.float32)

        def predict(sample, threshold):
            return SimpleNamespace(
                probability=probability, pred_mask=(probability > threshold).astype("uint8")
            )

        runner = SimpleNamespace(config=config, device="cpu", predict_sample=predict)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(api, "load_detector", return_value=runner) as load,
        ):
            root = Path(tmp)
            for role in ("source", "target", "mask"):
                (root / role).mkdir()
                Image.new("RGB", (16, 16)).save(root / role / "test.png")
            with patch("dataset.load_cocoglide", return_value=(root, ["test"])):
                dataset = CocoGlide()
            load.assert_not_called()
            image = root / "target/test.png"
            result = detective_sam.detect(image)
            np.testing.assert_array_equal(result.probability, probability)
            self.assertFalse(result.mask.any())
            self.assertTrue(detective_sam.detect(image, threshold=0.4).mask.all())
            scores = detective_sam.evaluate(dataset, threshold=0.5)
            self.assertEqual(scores.per_image, [{"name": "test", "iou": 1.0, "f1": 1.0}])
            self.assertEqual(scores.summary()["num_samples"], 1)
            self.assertEqual(scores.summary()["mean_iou"], 1.0)
            self.assertEqual(scores.summary()["mean_f1"], 1.0)
            load.assert_called_once_with("detective_sam")

    def test_manifest_matches_original_experiment(self):
        with Path(prepare.__file__).with_name("cocoglide_metadata.csv").open() as f:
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
