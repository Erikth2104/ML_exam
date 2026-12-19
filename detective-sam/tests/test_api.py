"""Offline checks for the public API, without requiring model weights or datasets."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import detective_sam
import numpy as np
from dataset import CocoGlide
from detective_sam import api
from PIL import Image


class ApiTests(unittest.TestCase):
    def test_detection_and_evaluation_share_runner(self):
        api._runner.cache_clear()
        self.addCleanup(api._runner.cache_clear)
        config = SimpleNamespace(img_size=16, perturbation_type="none", perturbation_intensity=0.0)
        probability = np.full((16, 16), 0.5, dtype=np.float32)

        def predict(_sample, threshold):
            return SimpleNamespace(
                probability=probability,
                pred_mask=(probability > threshold).astype("uint8"),
            )

        runner = SimpleNamespace(config=config, device="cpu", predict_sample=predict)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("detective_sam.api.load_detector", return_value=runner) as load,
        ):
            root = Path(tmp)
            for role in ("source", "target", "mask"):
                (root / role).mkdir()
                Image.new("RGB", (16, 16)).save(root / role / "test.png")
            with patch("dataset.load_cocoglide", return_value=(root, ["test"])):
                dataset = CocoGlide()
            load.assert_not_called()
            image = root / "target/test.png"
            # Python 3.14+ does not support scripting the SAM2 input transforms.
            with patch(
                "torch.jit.script", side_effect=AssertionError("Unexpected TorchScript call")
            ):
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
