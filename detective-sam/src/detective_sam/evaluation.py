"""Evaluate paired robustness experiments and align scores by image name."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dataset.pairs import paired_images
from detectivesam_inference import ImagePair
from detectivesam_inference.dataset import PairDataset, create_combined_mask
from detectivesam_inference.evaluation import Scores
from PIL import Image

from .api import evaluate

SettingScores = dict[str, dict[str, Scores]]


def read_scores(directory: Path) -> Scores:
    """Read an official evaluation with ground truth."""
    summary = json.loads((directory / "summary.json").read_text())
    return {
        sample["name"]: {"iou": sample["iou"], "f1": sample["f1"]} for sample in summary["samples"]
    }


def mask_for(root: Path, name: str) -> np.ndarray:
    with Image.open(root / "mask" / f"{name}.png") as image:
        return create_combined_mask(np.array(image))


def edited_fraction(root: Path, name: str) -> float:
    return float(mask_for(root, name).mean())


class ImagePairs:
    """Look up RGB images and binary masks at the official evaluation resolution."""

    def __init__(self, root: Path, size: int):
        self.pairs = PairDataset(
            root, img_size=size, perturbation_type="none", perturbation_intensity=0.0
        )
        self.index = {path.stem: i for i, path in enumerate(self.pairs.target_files)}

    def __getitem__(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        sample = self.pairs[self.index[name]]
        if sample.mask is None:
            raise ValueError(f"Missing mask for {name}")
        image = np.asarray(sample.target_image, dtype=np.float32) / 255.0
        return image, sample.mask.squeeze().numpy().astype("uint8")


@dataclass
class RobustnessStudy:
    """Evaluate the same image IDs in each condition and preserve their order for pairing."""

    datasets: dict[str, Path]
    names: dict[str, list[str]]
    checkpoints: list[str]
    output: Path
    device: str | None = None

    def per_image(self, scores: Scores, dataset: str, metric: str = "iou") -> np.ndarray:
        return np.array([scores[name][metric] for name in self.names[dataset]])

    def scores_after(
        self,
        setting: str,
        change: Callable[[Image.Image], Image.Image] | None = None,
        *,
        threshold: float = 0.5,
    ) -> SettingScores:
        scores: SettingScores = {checkpoint: {} for checkpoint in self.checkpoints}
        for dataset, root in self.datasets.items():
            for checkpoint in self.checkpoints:
                pairs = (
                    ImagePair(name, target, source, mask, dataset=root.name)
                    for name, source, target, mask in paired_images(
                        root, self.names[dataset], change
                    )
                )
                scores[checkpoint][dataset] = evaluate(
                    pairs,
                    checkpoint=checkpoint,
                    output_dir=self.output / checkpoint / setting / root.name,
                    threshold=threshold,
                    device=self.device,
                ).by_name
        return scores
