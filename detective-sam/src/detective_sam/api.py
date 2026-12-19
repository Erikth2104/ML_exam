"""Shared inference using the official preprocessing, threshold and metrics."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from dataset import CocoGlide, MagicBrush
from detectivesam_inference import Evaluation, ImagePair, ModelSpec, PreparedSample, predict_image
from detectivesam_inference import evaluate as evaluate_pairs
from detectivesam_inference.reporting import write_evaluation
from detectivesam_inference.runtime import get_repo_root
from detectivesam_inference.visualization import overlay_mask

from .setup import auto_device, load_detector


# Keep one runner per released checkpoint. Experiments that modify their
# encoders use load_detector directly and cannot change these models.
@lru_cache(maxsize=2)
def _runner(checkpoint: str | Path | ModelSpec, device: str):
    return load_detector(checkpoint, device=device)


def clear_model_cache() -> None:
    """Release cached runners, for example after replacing weights at the same path."""
    _runner.cache_clear()


@dataclass(frozen=True)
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
    image: str | Path | ImagePair,
    threshold: float = 0.5,
    *,
    checkpoint: str | Path | ModelSpec = "detective_sam",
    source: str | Path | None = None,
    mask: str | Path | None = None,
    device: str | None = None,
) -> Detection:
    """Predict from a file or ImagePair. File paths and pair identities determine noise seeds."""
    if not isinstance(image, ImagePair) and not Path(image).is_file():
        raise FileNotFoundError(image)
    runner = _runner(checkpoint, device if device is not None else auto_device())
    sample, prediction = predict_image(runner, image, source=source, mask=mask, threshold=threshold)
    return Detection(prediction.probability, prediction.pred_mask, sample, str(runner.device))


def detect_demo(
    name: str = "banana_28809",
    *,
    checkpoint: str | Path | ModelSpec = "detective_sam",
    threshold: float = 0.5,
    device: str | None = None,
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
        device=device,
    )


def evaluate(
    dataset: CocoGlide | MagicBrush | str | Path | Iterable[ImagePair],
    threshold: float = 0.5,
    *,
    checkpoint: str | Path | ModelSpec = "detective_sam",
    max_samples: int | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> Evaluation:
    """Score a dataset, directory or iterable of image pairs with a cached model.

    Pass output_dir to also save the vendor-compatible summary.json for later analyses.
    """
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be nonnegative")
    inputs = dataset.root if isinstance(dataset, (CocoGlide, MagicBrush)) else dataset
    root = Path(inputs) if isinstance(inputs, (str, Path)) else None
    runner = _runner(checkpoint, device if device is not None else auto_device())
    result = evaluate_pairs(runner, inputs, threshold=threshold, max_samples=max_samples)
    if output_dir is not None:
        write_evaluation(
            result,
            output_dir,
            checkpoint=runner.checkpoint_path,
            dataset_root=root,
            threshold=threshold,
        )
    return result
