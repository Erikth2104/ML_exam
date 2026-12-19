"""Reproducibility checks that do not require model weights or datasets."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from detective_sam import experiments
from detective_sam.predict import Photo


class ExperimentSeedTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_config(self):
        path = self.root / "experiments.toml"
        path.write_text("seed = 73")
        self.assertEqual(experiments.read_seed(path), 73)
        for invalid in ("-1", "true", "0.5", "4294967296"):
            path.write_text(f"seed = {invalid}")
            with self.assertRaises(ValueError):
                experiments.read_seed(path)

    def test_order_independent_draws(self):
        expected = experiments.generator().integers(1000, size=20)
        experiments.generator(1).random(50)
        np.testing.assert_array_equal(experiments.generator().integers(1000, size=20), expected)
        with patch.object(experiments, "SEED", experiments.SEED + 1):
            self.assertFalse(
                np.array_equal(experiments.generator().integers(1000, size=20), expected)
            )

    def test_part_d_manifest(self):
        pools = {d: [str(i) for i in range(50)] for d in ("MagicBrush", "CocoGlide")}
        with patch("detective_sam.experiments.ROOT", self.root):
            sample = experiments.robustness_sample(pools, 10)
            for names in pools.values():
                names.reverse()
                names.append("new")
            self.assertEqual(sample, experiments.robustness_sample(pools, 10))
            with patch.object(experiments, "SEED", experiments.SEED + 1):
                self.assertNotEqual(sample, experiments.robustness_sample(pools, 10))
            pools["CocoGlide"].remove(sample["CocoGlide"][0])
            with self.assertRaises(ValueError):
                experiments.robustness_sample(pools, 10)

    def test_noise_cache_depends_on_seed(self):
        photo = Photo("CocoGlide", "example", "test")
        clean, noise = (photo.cache(setting, "target") for setting in ("clean", "noise"))
        with patch("detective_sam.predict.SEED", experiments.SEED + 1):
            self.assertEqual(clean, photo.cache("clean", "target"))
            self.assertNotEqual(noise, photo.cache("noise", "target"))
