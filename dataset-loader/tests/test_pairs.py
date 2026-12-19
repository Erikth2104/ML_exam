"""Dataset selection and transform isolation, without a model installation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset.pairs import authentic_items, cumulative_items, paired_copy
from PIL import Image, ImageOps


class PairTests(unittest.TestCase):
    def test_turn_history_and_authentic_inputs(self):
        root = Path("magicbrush")
        first, third = cumulative_items(root, ["42_1", "42_3"])
        self.assertEqual(first.earlier_masks, ())
        self.assertEqual(third.earlier_masks, (root / "mask/42_1.png", root / "mask/42_2.png"))
        (original,) = authentic_items(root, ["42_1"])
        self.assertEqual(original.source, original.target)
        self.assertIsNone(original.mask)

    def test_transform_only_changes_the_copied_target(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "cocoglide"
            for role in ("source", "target", "mask"):
                (root / role).mkdir(parents=True)
                Image.new("RGB", (3, 4), "black").save(root / role / "test.png")
            with paired_copy(root, ["test"], ImageOps.invert) as copy:
                self.assertEqual(copy.name, root.name)
                for role in ("source", "mask"):
                    self.assertEqual(
                        (root / role / "test.png").read_bytes(),
                        (copy / role / "test.png").read_bytes(),
                    )
                with Image.open(copy / "target/test.png") as target:
                    self.assertEqual(target.getpixel((0, 0)), (255, 255, 255))
            self.assertFalse(copy.exists())
            with Image.open(root / "target/test.png") as original:
                self.assertEqual(original.getpixel((0, 0)), (0, 0, 0))
            with (
                self.assertRaises(ValueError),
                paired_copy(root, ["test"], lambda im: im.resize((1, 1))),
            ):
                self.fail("A resized mask pair must be rejected before use")
