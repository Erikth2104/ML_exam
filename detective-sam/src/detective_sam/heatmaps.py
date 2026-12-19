"""Native-image perturbations, cumulative masks and cached per-image statistics."""

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from dataset.pairs import Item
from detectivesam_inference.checkpoint import InferenceConfig
from detectivesam_inference.dataset import (
    ImagePair,
    PreparedSample,
    build_sample_seed,
    create_combined_mask,
    prepare_pair,
)
from detectivesam_inference.metrics import compute_f1, compute_iou
from PIL import Image

from .api import Detection, _runner
from .setup import auto_device
from .transforms import PostProcess


def prepare(
    item: Item, config: InferenceConfig, post: PostProcess | None = None, seed_offset: int = 0
) -> PreparedSample:
    """
    The official prepare_sample, with an optional post-processing step on the image the model sees.
    :param item: the image to prepare
    :param config: the checkpoint's inference config
    :param post: applied to the loaded image at its own resolution, before the resize to the model's size
    :param seed_offset: added to the official seed of the model's noise stream; 0 gives the official predictions
    :return: the sample the runner expects; an authentic image gets an all-zero mask
    """
    with Image.open(item.source) as image:
        source = image.convert("RGB")
    with Image.open(item.target) as image:
        target = image.convert("RGB")
    if post is not None:
        target = post(target, item.name)
    mask = None
    if item.mask is not None:
        with Image.open(item.mask) as image:
            mask = image.copy()
    seed = build_sample_seed(
        item.source, item.target, item.mask, config.perturbation_type, config.perturbation_intensity
    )
    sample = prepare_pair(
        ImagePair(item.name, target, source, mask),
        config.img_size,
        config.perturbation_type,
        config.perturbation_intensity,
        seed=seed + seed_offset,
    )
    # Authentic photos have an empty mask. Later turns include all prior edits.
    size = (config.img_size, config.img_size)
    truth = sample.mask if sample.mask is not None else torch.zeros((1, *size))
    for earlier in item.earlier_masks:
        with Image.open(earlier) as image:
            previous = create_combined_mask(np.array(image.resize(size, Image.Resampling.NEAREST)))
        truth = torch.maximum(truth, torch.from_numpy(previous).unsqueeze(0))
    return replace(
        sample, source_path=item.source, target_path=item.target, mask_path=item.mask, mask=truth
    )


@dataclass(frozen=True)
class HeatmapStudy:
    """Summarize each heatmap before processing the next image."""

    output: Path
    hist_bins: int
    calibration_bins: int
    threshold: float

    def __post_init__(self):
        if (
            self.calibration_bins <= 0
            or self.hist_bins <= 0
            or self.hist_bins % self.calibration_bins
        ):
            raise ValueError("Histogram bins must divide evenly into calibration bins")

    def detect(
        self, checkpoint: str, item: Item, post: PostProcess | None = None, seed_offset: int = 0
    ) -> Detection:
        runner = _runner(checkpoint, auto_device())
        sample = prepare(item, runner.config, post, seed_offset)
        prediction = runner.predict_sample(sample, threshold=self.threshold)
        return Detection(prediction.probability, prediction.pred_mask, sample, str(runner.device))

    def summarise_heatmap(
        self, probability: np.ndarray, truth: np.ndarray
    ) -> dict[str, np.ndarray | float]:
        """
        Reduces one heatmap to the statistics the analyses use.
        :param probability: the (H, W) heatmap
        :param truth: the (H, W) ground-truth mask, 1 where the pixel is edited
        :return: histograms by ground truth, calibration sums, the maximum, and the scores at self.threshold
        """
        # float64, so that a value just below a bin edge is not rounded onto it.
        probability = probability.astype(np.float64)
        edited_pixels = truth.astype(bool)
        bins = np.minimum((probability * self.hist_bins).astype(np.int64), self.hist_bins - 1)
        calibration_bins = np.minimum(
            (probability * self.calibration_bins).astype(np.int64), self.calibration_bins - 1
        )
        predicted = (probability > self.threshold).astype(np.uint8)
        return {
            "edited_hist": np.bincount(bins[edited_pixels], minlength=self.hist_bins),
            "authentic_hist": np.bincount(bins[~edited_pixels], minlength=self.hist_bins),
            "probability_sum": np.bincount(
                calibration_bins.ravel(),
                weights=probability.ravel(),
                minlength=self.calibration_bins,
            ),
            "max": probability.max(),
            "flagged": predicted.mean(),
            "edited_fraction": edited_pixels.mean(),
            "iou": compute_iou(predicted, truth),
            "f1": compute_f1(predicted, truth),
        }

    def run(
        self,
        dataset: str,
        checkpoint: str,
        role: str,
        items: list[Item],
        *,
        setting: str | None = None,
        post: PostProcess | None = None,
        seed_offset: int = 0,
    ) -> dict[str, np.ndarray]:
        """Reuse the original cache paths. A named intervention gets its own run."""
        if not items:
            raise ValueError("Select at least one image")
        prefix = "clean"
        if setting is not None:
            slug = "".join(ch if ch.isalnum() else "_" for ch in setting.lower())
            prefix = f"failure_{slug}"
        elif post is not None or seed_offset:
            raise ValueError("Name the intervention to keep the clean run separate")
        cache = self.output / "runs" / dataset / checkpoint / f"{prefix}_{role}.npz"
        # Historical caches all use 1,000 bins, 10 calibration bins and a 0.5 threshold.
        if (self.hist_bins, self.calibration_bins, self.threshold) != (1000, 10, 0.5):
            cache = cache.with_stem(
                f"{cache.stem}_{self.hist_bins}_{self.calibration_bins}_{self.threshold}"
            )
        names = np.array([item.name for item in items])
        if cache.exists():
            with np.load(cache) as saved:
                if not np.array_equal(saved["names"], names):
                    raise ValueError(
                        f"Different image selection in {cache}. Use a separate output directory."
                    )
                return dict(saved)

        statistics = []
        start = time.perf_counter()
        for item in items:
            result = self.detect(checkpoint, item, post, seed_offset)
            truth = result.ground_truth
            assert truth is not None
            statistics.append(self.summarise_heatmap(result.probability, truth))
        arrays = {key: np.array([stats[key] for stats in statistics]) for key in statistics[0]}
        arrays["names"] = names
        arrays["seconds"] = np.array(time.perf_counter() - start)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, allow_pickle=False, **arrays)
        return arrays
