"""Streaming inference and immutable scores, with no output files or terminal effects."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from .dataset import ImagePair, PairDataset, PreparedSample, prepare_pair
from .metrics import score_mask, summarize_results
from .runtime import DetectiveSAMRunner, PredictionResult

Scores = dict[str, dict[str, float]]


@dataclass(frozen=True)
class ImageScore:
    name: str
    iou: float | None
    f1: float | None


@dataclass(frozen=True)
class Evaluation:
    """Immutable scores in input order. Dictionary views are independent copies."""

    scores: tuple[ImageScore, ...]

    @property
    def per_image(self) -> list[dict[str, str | float | None]]:
        return [{"name": s.name, "iou": s.iou, "f1": s.f1} for s in self.scores]

    @property
    def by_name(self) -> Scores:
        records: Scores = {}
        for row in self.scores:
            if row.iou is None or row.f1 is None:
                raise ValueError(f"Missing ground truth for {row.name}")
            if row.name in records:
                raise ValueError(f"Duplicate image name: {row.name}")
            records[row.name] = {"iou": row.iou, "f1": row.f1}
        return records

    def summary(self) -> dict[str, int | float | None]:
        return summarize_results(self.per_image)


def _samples(
    runner: DetectiveSAMRunner, inputs: str | Path | Iterable[ImagePair], limit: int | None
) -> Iterator[PreparedSample]:
    config = runner.config
    if isinstance(inputs, (str, Path)):
        pairs = PairDataset(
            inputs,
            img_size=config.img_size,
            perturbation_type=config.perturbation_type,
            perturbation_intensity=config.perturbation_intensity,
            max_samples=limit,
        )
        for index in range(len(pairs)):
            yield pairs[index]
    else:
        for pair in islice(inputs, limit):
            yield prepare_pair(
                pair, config.img_size, config.perturbation_type, config.perturbation_intensity
            )


@dataclass(frozen=True)
class ScoredPrediction:
    sample: PreparedSample
    prediction: PredictionResult
    truth: np.ndarray | None
    score: ImageScore


def iter_predictions(
    runner: DetectiveSAMRunner,
    dataset_root: str | Path | Iterable[ImagePair],
    *,
    threshold: float = 0.5,
    max_samples: int | None = None,
    require_masks: bool = True,
) -> Iterator[ScoredPrediction]:
    """Yield each prediction once. Only consumers that need images retain them."""
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be nonnegative")
    for sample in _samples(runner, dataset_root, max_samples):
        if require_masks and sample.mask is None:
            raise ValueError(f"Missing ground truth for {sample.name}")
        truth = sample.mask.squeeze().numpy().astype("uint8") if sample.mask is not None else None
        prediction = runner.predict_sample(sample, threshold=threshold)
        metrics = score_mask(prediction.pred_mask, truth)
        score = ImageScore(sample.name, metrics["iou"], metrics["f1"])
        yield ScoredPrediction(sample, prediction, truth, score)


def evaluate(
    runner: DetectiveSAMRunner,
    dataset_root: str | Path | Iterable[ImagePair],
    *,
    threshold: float = 0.5,
    max_samples: int | None = None,
    require_masks: bool = True,
) -> Evaluation:
    """Collect only the scores from a directory or a single pass through native image pairs."""
    predictions = iter_predictions(
        runner,
        dataset_root,
        threshold=threshold,
        max_samples=max_samples,
        require_masks=require_masks,
    )
    return Evaluation(tuple(item.score for item in predictions))
