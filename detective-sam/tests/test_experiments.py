"""Fast checks for the experimental design and the numerical conventions."""

import unittest

import numpy as np
from detective_sam.analysis import bootstrap, holm, paired_data, paired_tests
from detective_sam.predict import (
    DATASETS,
    ROOT,
    SETTINGS,
    SIZE,
    align,
    jobs,
    postprocess,
    splits,
    transform,
)
from detective_sam.score import (
    GRID,
    METHODS,
    average_maps,
    edit_types,
    histogram,
    masks,
    overlap,
    precision_recall,
    size_group,
    tune,
)
from detectivesam_inference.metrics import compute_f1, compute_iou
from PIL import Image


class ImageTests(unittest.TestCase):
    def test_alignment(self):
        pixels = np.zeros((SIZE, SIZE), dtype=np.uint8)
        pixels[50:350, 10:100] = 255
        image = Image.fromarray(pixels).convert("RGB")
        for view in ("identity", "flip", "scale"):
            with self.subTest(view=view):
                prob = np.asarray(transform(image, view), dtype=np.float32)[:, :, 0] / 255
                recovered = align(prob, view)
                self.assertEqual(recovered.shape, pixels.shape)
                self.assertGreater(overlap(recovered > 0.5, pixels > 0)[0], 0.99)

    def test_postprocessing(self):
        image = Image.new("RGB", (23, 33), (100, 100, 100))
        for setting in SETTINGS:
            processed = postprocess(image, setting, "first")
            self.assertEqual(processed.size, image.size)
            np.testing.assert_array_equal(processed, postprocess(image, setting, "first"))
        self.assertNotEqual(
            postprocess(image, "noise", "first").tobytes(),
            postprocess(image, "noise", "second").tobytes(),
        )

    def test_average_before_thresholding(self):
        maps = np.array([[0.2, 0.6, 0.6], [0.8, 0.9, 0.9]])[:, :, None, None]
        avg = average_maps(maps)
        self.assertAlmostEqual(avg["tta+ensemble"].item(), 4 / 6)
        self.assertAlmostEqual(avg["tta"].item(), 1.4 / 3)
        predictions = dict(masks(maps, dict.fromkeys(avg, 0.35)))
        self.assertEqual(set(predictions), set(METHODS))
        self.assertFalse(predictions["ensemble"].item())  # Exactly 0.5
        self.assertFalse(predictions["tta"].item())
        self.assertTrue(predictions["full"].item())
        self.assertTrue(predictions["sota"].item())

    def test_histogram_matches_direct_thresholds(self):
        probs = np.array([0, 0.001, 0.1225, 0.5, 0.999, 1], dtype=np.float32)
        truth = np.array([0, 1, 1, 1, 0, 1], dtype=bool)
        precision, recall, f1 = precision_recall(histogram(probs, truth))
        for i, threshold in enumerate(GRID.astype(np.float32)):
            pred = probs > threshold
            hits = (pred & truth).sum()
            self.assertAlmostEqual(precision[i], hits / pred.sum())
            self.assertAlmostEqual(recall[i], hits / truth.sum())
            self.assertAlmostEqual(f1[i], compute_f1(pred, truth))
            np.testing.assert_allclose(
                overlap(pred, truth),
                (compute_iou(pred, truth), compute_f1(pred, truth)),
            )
        self.assertEqual(overlap(truth & False, truth & False), (1.0, 1.0))

    def test_size_boundaries(self):
        self.assertEqual(
            [size_group(x) for x in (0.05, 0.051, 0.25, 0.251)],
            ["small", "medium", "medium", "large"],
        )


class StatisticsTests(unittest.TestCase):
    def test_pair_by_name_before_averaging(self):
        rows = [
            {"setting": s, "method": m, "name": n, "iou": i, "f1": 0, "flagged": 0}
            for i, s in enumerate(SETTINGS)
            for n in ("b", "a")
            for m in METHODS
        ]
        names, data = paired_data(rows[::-1])
        self.assertEqual(names, ["a", "b"])
        np.testing.assert_array_equal(data["postprocessed"][:, :, 0], 3)
        with self.assertRaises(ValueError):
            paired_data(rows[1:])
        with self.assertRaises(ValueError):
            paired_data(rows + rows[:1])

    def test_paired_statistics(self):
        diff = np.column_stack([np.ones(20), np.zeros(20)])
        np.testing.assert_array_equal(bootstrap(diff, draws=100), [[1, 0], [1, 0]])
        tests = paired_tests(diff, draws=1000)
        self.assertEqual(tests[1], 1)
        self.assertLess(tests[0], 0.01)
        np.testing.assert_array_equal(tests, paired_tests(-diff, draws=1000))
        np.testing.assert_allclose(holm([0.03, 0.01, 0.04, 0.8]), [0.09, 0.04, 0.09, 0.8])

    @unittest.skipUnless(
        (ROOT / "data/magicbrush/target").is_dir(), "Run Part D to prepare MagicBrush."
    )
    def test_validation_excludes_all_test_photos(self):
        groups = splits()
        validation = [p for d in DATASETS for p in groups[d, "validation"]]
        test = [p for d in DATASETS for p in groups[d, "test"]]
        self.assertEqual(len(test), 400)
        work = list(jobs(groups))
        self.assertEqual(len(work), len(validation) + 400 * 6 * 2)
        self.assertEqual(len(set(work)), len(work))
        self.assertEqual(len(groups["CocoGlide", "validation"]), 81)
        # Cross-dataset overlap in the MagicBrush validation draw depends on the seed.
        self.assertTrue(0 < len(groups["MagicBrush", "validation"]) <= 84)
        self.assertEqual(groups, splits())
        self.assertTrue({p.coco_id for p in validation}.isdisjoint({p.coco_id for p in test}))
        labels = edit_types()
        for p in test:
            self.assertIn(p.name, labels[p.dataset])
        with self.assertRaises(ValueError):
            tune(test)


if __name__ == "__main__":
    unittest.main()
