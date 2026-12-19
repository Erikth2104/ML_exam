"""Numerical conventions shared by the coursework notebooks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from dataset.pairs import edited_items
from detective_sam.evaluation import RobustnessStudy
from detective_sam.heatmaps import HeatmapStudy
from detective_sam.statistics import (
    auroc,
    bootstrap_interval,
    calibration,
    precision_recall,
    resample_weights,
    weighted_mean,
)
from detective_sam.transforms import residual_features


class StudyTests(unittest.TestCase):
    def test_bootstrap_uses_the_same_draws_for_paired_images(self):
        values = np.array([1.0, 3.0, 7.0, 2.0])
        indices = np.random.default_rng(42).integers(0, 4, size=(200, 4))
        means = values[indices].mean(axis=1)
        weights = resample_weights(4, seed=42, draws=200)
        np.testing.assert_array_equal(weighted_mean(values, weights), means)
        np.testing.assert_allclose(
            bootstrap_interval(values, draws=200, seed=42), np.percentile(means, [2.5, 97.5])
        )
        self.assertEqual(float(auroc(np.array([0.5, 1]), np.array([0.5]))), 0.75)

    def test_histograms_use_the_exact_threshold_and_include_probability_one(self):
        study = HeatmapStudy(Path("."), 4, 2, 0.5)
        stats = study.summarise_heatmap(
            np.array([[0.0, 0.25], [0.5, 1.0]]), np.array([[0, 0], [1, 1]])
        )
        self.assertEqual(stats["iou"], 0.5)
        self.assertEqual(stats["flagged"], 0.25)
        edited = np.asarray(stats["edited_hist"])
        authentic = np.asarray(stats["authentic_hist"])
        precision, recall, ap = precision_recall(edited, authentic)
        self.assertEqual((precision[2], recall[2], ap), (1.0, 1.0, 1.0))
        counts, confidence, actual, error = calibration(
            edited, authentic, np.asarray(stats["probability_sum"])
        )
        np.testing.assert_array_equal(counts, [2, 2])
        np.testing.assert_allclose(confidence, [0.125, 0.75])
        np.testing.assert_array_equal(actual, [0, 1])
        self.assertEqual(error, 0.1875)

    def test_cached_heatmaps_keep_the_selected_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "runs/example/model"
            folder.mkdir(parents=True)
            np.savez(folder / "clean_edited.npz", names=["a", "b"], iou=[0.2, 0.4])
            study = HeatmapStudy(root, 1000, 10, 0.5)
            items = edited_items(root, ["a", "b"])
            cached = study.run("example", "model", "edited", items)
            np.testing.assert_array_equal(cached["iou"], [0.2, 0.4])
            with self.assertRaises(ValueError):
                study.run("example", "model", "edited", items[::-1])

    @staticmethod
    def test_ordered_metrics_and_flat_image_features():
        study = RobustnessStudy({}, {"sample": ["b", "a"]}, [], Path("."))
        scores = {"a": {"iou": 0.3}, "b": {"iou": 0.8}}
        np.testing.assert_array_equal(study.per_image(scores, "sample"), [0.8, 0.3])
        image = np.zeros((4, 5, 3), dtype=np.float32)
        np.testing.assert_array_equal(residual_features(image, 1.0, (5, 15, 45)), np.zeros((20, 3)))
