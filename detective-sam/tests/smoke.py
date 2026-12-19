"""Opt-in integration test for Parts B and A. Run with mise run smoke."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from detective_sam import predict
from detective_sam.analysis import CONDITIONS, METRICS, analyse
from detective_sam.predict import DATASETS, SETTINGS, infer, jobs, splits
from detective_sam.score import METHODS, VARIANTS, compute_report, evaluate, read_csv, tune


class PipelineSmokeTest(unittest.TestCase):
    def test_predictions_to_paired_analysis(self):
        groups = {key: photos[:2] for key, photos in splits().items()}
        for dataset in DATASETS:
            for split in ("validation", "test"):
                self.assertEqual(len(groups[dataset, split]), 2)

        # A fresh cache forces real inference without touching the full experiment.
        out = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(predict, "CACHE", out / "maps"))
        infer(groups)
        report = compute_report(jobs(groups))
        self.assertEqual(sum(row["inputs"] for row in report), 52)
        self.assertEqual(sum(row["checkpoint_predictions"] for row in report), 312)

        thresholds = [row for d in DATASETS for row in tune(groups[d, "validation"])]
        self.assertEqual(len(thresholds), len(DATASETS) * len(VARIANTS))
        for row in thresholds:
            self.assertEqual(row["images"], 2)
            self.assertGreaterEqual(row["pixel_f1"], row["default_pixel_f1"])

        evaluate(groups, thresholds, out)
        rows = read_csv(out / "per_image.csv")
        self.assertEqual(len(rows), 2 * len(DATASETS) * len(SETTINGS) * len(METHODS))
        for row in rows:
            for metric in METRICS:
                self.assertTrue(0 <= float(row[metric]) <= 1)

        summary, tests, subgroups = analyse(rows, out)
        self.assertEqual(
            len(summary), len(DATASETS) * len(CONDITIONS) * len(METHODS) * len(METRICS)
        )
        self.assertTrue(all(row["n"] == 2 for row in summary))
        self.assertTrue(tests)
        self.assertTrue(all(0 <= row["p_holm"] <= 1 for row in tests))
        self.assertTrue(subgroups)
