"""Benchmark datasets and the original portfolio annotations."""

import csv
from pathlib import Path

from .prepare import load_cocoglide, load_magicbrush

__all__ = ["CocoGlide", "MagicBrush", "edit_types"]


class CocoGlide:
    """The 512 prepared CocoGlide pairs, in official evaluation order."""

    def __init__(self):
        self.root, self.names = load_cocoglide()

    def __len__(self):
        return len(self.names)


class MagicBrush:
    """The 1,053 individual test edits with their published per-turn masks."""

    def __init__(self, split: str = "test"):
        self.root, self.names = load_magicbrush(split)

    def __len__(self):
        return len(self.names)


def edit_types() -> dict[str, dict[str, str]]:
    """CocoGlide object groups and the first-turn MagicBrush instruction labels."""
    groups = {}
    for dataset, filename in (
        ("CocoGlide", "cocoglide_metadata.csv"),
        ("MagicBrush", "magicbrush_types.csv"),
    ):
        with Path(__file__).with_name(filename).open(encoding="utf-8") as handle:
            groups[dataset] = {row["name"]: row["edit_type"] for row in csv.DictReader(handle)}
    return groups
