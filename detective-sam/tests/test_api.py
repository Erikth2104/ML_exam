"""Offline checks for the public API, without requiring model weights or datasets."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import detective_sam
import numpy as np
from dataset import CocoGlide
from detective_sam import api
from detective_sam.evaluation import RobustnessStudy, read_scores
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
            # Guard against TorchScript calls even on PyTorch 2.16+, where script is absent.
            with patch(
                "torch.jit.script",
                create=True,
                side_effect=AssertionError("Unexpected TorchScript call"),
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
            self.assertEqual(scores.by_name, {"test": {"iou": 1.0, "f1": 1.0}})
            self.assertFalse((root / "summary.json").exists())
            runner.checkpoint_path = root / "example.pth"
            out = root / "results"
            with (
                patch("subprocess.run", side_effect=AssertionError("Unexpected subprocess")),
                patch.object(Path, "read_text", side_effect=AssertionError("Unexpected readback")),
            ):
                study = RobustnessStudy({"test": root}, {"test": ["test"]}, ["detective_sam"], out)
                clean = study.scores_after("clean")
                changed = study.scores_after("low", threshold=0.4)
            self.assertEqual(clean["detective_sam"]["test"], scores.by_name)
            self.assertEqual(changed["detective_sam"]["test"]["test"]["iou"], 0.0)
            saved = out / "detective_sam" / "clean" / root.name
            self.assertEqual(read_scores(saved), scores.by_name)
            payload = json.loads((saved / "summary.json").read_text())
            self.assertEqual(payload["summary"], scores.summary())
            self.assertEqual(payload["samples"], scores.per_image)
            self.assertEqual(payload["threshold"], 0.5)
            load.assert_called_once_with("detective_sam", device=detective_sam.auto_device())

    def test_explicit_model_skips_download_and_cache_can_be_cleared(self):
        from detectivesam_inference import parse_inference_config

        spec = detective_sam.ModelSpec(
            Path("detector.pth"),
            parse_inference_config({"img_size": 16}),
            Path("model.yaml"),
            Path("encoder.pt"),
        )
        pair = detective_sam.ImagePair(
            "example", target=Image.new("RGB", (16, 16)), mask=Image.new("L", (16, 16))
        )
        detective_sam.clear_model_cache()
        self.addCleanup(detective_sam.clear_model_cache)
        with (
            patch(
                "detective_sam.setup.ensure_weights",
                side_effect=AssertionError("Unexpected download"),
            ),
            patch("detective_sam.setup.DetectiveSAMRunner") as factory,
        ):
            runner = factory.return_value
            runner.config = spec.config
            runner.device = "cpu"
            runner.predict_sample.return_value = SimpleNamespace(
                probability=np.zeros((16, 16)), pred_mask=np.zeros((16, 16), dtype=np.uint8)
            )
            detective_sam.detect(pair, checkpoint=spec, device="cpu")
            result = detective_sam.evaluate(iter([pair]), checkpoint=spec, device="cpu")
            self.assertEqual(result.summary()["mean_iou"], 1.0)
            factory.assert_called_once_with(checkpoint_path=spec, device="cpu")
            detective_sam.clear_model_cache()
            detective_sam.detect(pair, checkpoint=spec, device="cpu")
            self.assertEqual(factory.call_count, 2)
