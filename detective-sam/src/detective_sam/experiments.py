"""Shared coursework settings. Each draw starts from a fresh generator."""

import csv
import tomllib
from pathlib import Path

import numpy as np
from dataset.prepare import ROOT


def read_seed(path: Path) -> int:
    seed = tomllib.loads(path.read_text(encoding="utf-8"))["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Experiment seed must be an integer between 0 and 2**32 - 1")
    return seed


SEED = read_seed(ROOT / "experiments.toml")


def generator(*stream: int) -> np.random.Generator:
    """Recreate a stream independently of the order in which cells run."""
    return np.random.default_rng([SEED, *stream])


def evaluation_pairs() -> dict[str, list[str]]:
    """Use the same annotated test photos in B and C, regardless of the resampling seed."""
    pairs: dict[str, list[str]] = {"CocoGlide": [], "MagicBrush": []}
    with (ROOT / "results" / "splits.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test":
                pairs[row["dataset"]].append(row["name"])
    for dataset, names in pairs.items():
        if len(names) != 200 or len(set(names)) != 200:
            raise ValueError(f"Expected 200 distinct test pairs for {dataset}")
        names.sort()
    return pairs


def robustness_sample(pools: dict[str, list[str]], count: int = 100) -> dict[str, list[str]]:
    """Pin Part D's filenames per seed and reject missing or duplicate inputs."""
    path = ROOT / "experiments" / f"part_d_{SEED}.csv"
    selected: dict[str, list[str]] = {"CocoGlide": [], "MagicBrush": []}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                selected[row["dataset"]].append(row["name"])
    else:
        for i, dataset in enumerate(selected):
            draw = generator(i).choice(sorted(pools[dataset]), count, replace=False)
            selected[dataset] = sorted(draw.tolist())

    for dataset, names in selected.items():
        if len(names) != count or len(set(names)) != count or not set(names) <= set(pools[dataset]):
            raise ValueError(f"Invalid {dataset} selection for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["dataset", "name"])
            for dataset, names in selected.items():
                writer.writerows((dataset, name) for name in names)
    return selected
