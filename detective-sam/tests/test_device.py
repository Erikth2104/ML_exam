import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import detective_sam
import torch
from detective_sam import api


class DeviceTests(unittest.TestCase):
    @staticmethod
    def probe(device):
        env = dict(os.environ, PORTFOLIO_DEVICE=device)
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "from detective_sam.predict import DEVICE, CACHE; print(DEVICE, CACHE.name)",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cpu_override_and_cache(self):
        result = self.probe("cpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "cpu maps-v1-a90e147-cpu")

    def test_invalid_device_fails(self):
        result = self.probe("invalid")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PORTFOLIO_DEVICE must be cpu, mps, or cuda", result.stderr)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_uses_separate_cache(self):
        result = self.probe("mps")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "mps maps-v1-a90e147-mps")

    def test_auto_device(self):
        for mps, cuda, expected in [
            (True, True, "mps"),
            (False, True, "cuda"),
            (False, False, "cpu"),
        ]:
            with (
                patch.object(torch.backends.mps, "is_available", return_value=mps),
                patch.object(torch.cuda, "is_available", return_value=cuda),
            ):
                self.assertEqual(detective_sam.auto_device(), expected)

    def test_evaluation_device(self):
        self.addCleanup(api._runner.cache_clear)
        for mps, cuda, override, expected in [
            (True, False, None, "mps"),
            (False, True, None, "cuda"),
            (False, False, None, "cpu"),
            (True, False, "cpu", "cpu"),
        ]:
            with (
                self.subTest(mps=mps, cuda=cuda, override=override),
                patch.object(torch.backends.mps, "is_available", return_value=mps),
                patch.object(torch.cuda, "is_available", return_value=cuda),
                patch("detective_sam.api.load_detector") as load,
                patch("detectivesam_inference.evaluation.PairDataset", return_value=[]),
            ):
                api._runner.cache_clear()
                detective_sam.evaluate(Path("images"), device=override)
                load.assert_called_once_with("detective_sam", device=expected)

    def test_runner_cache_separates_devices(self):
        api._runner.cache_clear()
        self.addCleanup(api._runner.cache_clear)
        with (
            patch("detective_sam.api.load_detector") as load,
            patch("detectivesam_inference.evaluation.PairDataset", return_value=[]),
        ):
            for device in ("cpu", "cuda", "cpu"):
                detective_sam.evaluate(Path("images"), device=device)
            self.assertEqual(load.call_count, 2)
