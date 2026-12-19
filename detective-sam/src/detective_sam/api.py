"""Shared inference using the official preprocessing, threshold and metrics."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from dataset import CocoGlide, MagicBrush
from detectivesam_inference.dataset import PairDataset, PreparedSample, prepare_sample
from detectivesam_inference.metrics import compute_f1, compute_iou, summarize_results
from detectivesam_inference.runtime import get_repo_root
from detectivesam_inference.visualization import overlay_mask

from .setup import load_detector


# Keep one runner per released checkpoint. Experiments that modify their
# encoders use load_detector directly and cannot change these models.
@lru_cache(maxsize=2)
def _runner(checkpoint: str):
    return load_detector(checkpoint)


@dataclass
class Detection:
    """Maps use the model's resized image coordinates. The mask is binary uint8."""

    probability: np.ndarray
    mask: np.ndarray
    sample: PreparedSample
    device: str

    @property
    def ground_truth(self) -> np.ndarray | None:
        """Binary reference mask, when available."""
        mask = self.sample.mask
        return None if mask is None else mask.squeeze().numpy().astype("uint8")

    def show(self) -> None:
        """Display the input, probability map and detected region."""
        import matplotlib.pyplot as plt

        image = self.sample.target_image
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        axes[0].imshow(image)
        heatmap = axes[1].imshow(self.probability, cmap="magma", vmin=0, vmax=1)
        fig.colorbar(heatmap, ax=axes[1], fraction=0.046)
        axes[2].imshow(overlay_mask(image, self.mask, color=(255, 0, 0)))
        for ax, title in zip(axes, ("Input", "Edit probability", "Detected region")):
            ax.set_title(title)
            ax.axis("off")
        plt.show()


def detect(
    image: str | Path,
    threshold: float = 0.5,
    *,
    checkpoint: str = "detective_sam",
    source: str | Path | None = None,
    mask: str | Path | None = None,
) -> Detection:
    """Predict a single image. Supply source and mask paths to reproduce a benchmark seed."""
    if not Path(image).is_file():
        raise FileNotFoundError(image)
    runner = _runner(checkpoint)
    config = runner.config
    sample = prepare_sample(
        source_path=image if source is None else source,
        target_path=image,
        mask_path=mask,
        img_size=config.img_size,
        perturbation_type=config.perturbation_type,
        perturbation_intensity=config.perturbation_intensity,
    )
    prediction = runner.predict_sample(sample, threshold=threshold)
    return Detection(prediction.probability, prediction.pred_mask, sample, str(runner.device))


def detect_demo(
    name: str = "banana_28809",
    *,
    checkpoint: str = "detective_sam",
    threshold: float = 0.5,
) -> Detection:
    """Run a CocoGlide example from the editable portfolio checkout."""
    demo = get_repo_root() / "examples" / "cocoglide"
    if not demo.is_dir():
        raise FileNotFoundError(
            "Demo images require the portfolio checkout. Use detect() for your own image."
        )
    filename = f"{name}.png"
    return detect(
        demo / "target" / filename,
        source=demo / "source" / filename,
        mask=demo / "mask" / filename,
        checkpoint=checkpoint,
        threshold=threshold,
    )


@dataclass
class Evaluation:
    """One metrics record per image, in the order used by the official script."""

    per_image: list[dict[str, str | float | None]]

    def summary(self) -> dict[str, int | float | None]:
        """Return mean_iou, mean_f1 and the official sample counts."""
        return summarize_results(self.per_image)


def evaluate(
    dataset: CocoGlide | MagicBrush,
    threshold: float = 0.5,
    *,
    checkpoint: str = "detective_sam",
    max_samples: int | None = None,
) -> Evaluation:
    """Evaluate pairs with the official per-image seeds, retaining only their scores."""
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be nonnegative")
    runner = _runner(checkpoint)
    config = runner.config
    pairs = PairDataset(
        dataset.root,
        img_size=config.img_size,
        perturbation_type=config.perturbation_type,
        perturbation_intensity=config.perturbation_intensity,
        max_samples=max_samples,
    )
    rows: list[dict[str, str | float | None]] = []
    for sample in pairs:
        if sample.mask is None:
            raise ValueError(f"Missing ground truth for {sample.name}")
        truth = sample.mask.squeeze().numpy().astype("uint8")
        mask = runner.predict_sample(sample, threshold=threshold).pred_mask
        rows.append(
            {
                "name": sample.name,
                "iou": compute_iou(mask, truth),
                "f1": compute_f1(mask, truth),
            }
        )
    return Evaluation(rows)
