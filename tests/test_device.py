import os
import subprocess
import sys
import unittest

import torch


class DeviceTests(unittest.TestCase):
    def probe(self, device):
        env = dict(os.environ, PORTFOLIO_DEVICE=device)
        return subprocess.run(
            [sys.executable, "-c", "from detective_sam.predict import DEVICE, CACHE; print(DEVICE, CACHE.name)"],
            env=env, capture_output=True, text=True, check=False,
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
