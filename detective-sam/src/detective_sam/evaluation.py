"""Run the released evaluation script and align scores by image name."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dataset.pairs import paired_copy
from detectivesam_inference.dataset import PairDataset, create_combined_mask
from PIL import Image

from .setup import auto_device, ensure_weights

Scores = dict[str, dict[str, float]]
SettingScores = dict[str, dict[str, Scores]]


def read_scores(directory: Path) -> Scores:
    """Read an official evaluation with ground truth."""
    summary = json.loads((directory / "summary.json").read_text())
    return {
        sample["name"]: {"iou": sample["iou"], "f1": sample["f1"]} for sample in summary["samples"]
    }


def evaluate_official(
    checkpoint: str,
    dataset_root: Path,
    output_dir: Path,
    *,
    threshold: float = 0.5,
    device: str | None = None,
) -> Scores:
    """Run the official evaluator on the requested device, defaulting to MPS, CUDA, then CPU."""
    ensure_weights()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "detectivesam_inference.cli.evaluate",
            "--checkpoint",
            checkpoint,
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(output_dir),
            "--num-visualizations",
            "0",
            "--threshold",
            str(threshold),
            "--device",
            auto_device() if device is None else device,
        ],
        check=False,  # Include the dataset path in the error below.
        capture_output=True,
        text=True,
        # The script's progress bar is UTF-8; without this, Windows decodes it as cp1252 and fails.
        encoding="utf-8",
        errors="replace",
        # Any operation MPS lacks runs on the CPU instead of failing.
        env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
    )
    if result.returncode != 0:
        raise RuntimeError(f"evaluation failed for {dataset_root}:\n{result.stderr}")

    return read_scores(output_dir)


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
            with paired_copy(root, self.names[dataset], change) as copy:
                for checkpoint in self.checkpoints:
                    scores[checkpoint][dataset] = evaluate_official(
                        checkpoint,
                        copy,
                        self.output / checkpoint / setting / root.name,
                        threshold=threshold,
                        device=self.device,
                    )
        return scores
