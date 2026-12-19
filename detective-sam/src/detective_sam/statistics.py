"""Image-level resampling and pixel and image metrics for the reproduction studies."""

import warnings

import numpy as np

from .experiments import SEED


def bootstrap_interval(
    values: np.ndarray, *, draws: int = 10_000, seed: int = SEED
) -> tuple[float, float]:
    """Percentile interval for a mean, resampling images with replacement."""
    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, len(values), size=(draws, len(values)))
    return interval(values[resamples].mean(axis=1))


def resample_weights(count: int, seed: int = SEED, *, draws: int = 10_000) -> np.ndarray:
    """
    :return: a (draws, count) array; row b says how often each image was drawn in resample b
    """
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, count, size=(draws, count))
    return np.stack([np.bincount(draw, minlength=count) for draw in indices]).astype(np.float64)


def interval(observations: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(observations, [2.5, 97.5])
    return float(lower), float(upper)


def band(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    :param curves: a (resamples, points) array, one resampled curve per row; NaN where a curve is undefined
    :return: the lower and upper end of the 95% interval at every point
    """
    with warnings.catch_warnings():
        # A point that is undefined in every resample stays NaN and is simply not drawn.
        warnings.simplefilter("ignore", RuntimeWarning)
        lower, upper = np.nanpercentile(curves, [2.5, 97.5], axis=0)
    return lower, upper


def step_values(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    Reads a curve off at fixed x positions, so that resampled curves can be compared point by point.
    :param y: the curve heights
    :param grid: positions at which to sample the curve
    :param x: the curve's x-coordinates, non-decreasing
    :return: y at the last point with x <= grid, NaN where the curve has not started yet
    """
    positions = np.searchsorted(x, grid, side="right") - 1
    return np.where(positions >= 0, y[np.maximum(positions, 0)], np.nan)


def weighted_mean(observations: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return counts @ observations / counts.sum(axis=-1)


def auroc(
    positive: np.ndarray,
    negative: np.ndarray,
    positive_weights: np.ndarray | None = None,
    negative_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    The area under the ROC curve: the chance that a random positive scores above a random negative,
    counting ties as one half. With weights it is computed for every resample at once.
    :param positive: scores of the edited images
    :param negative: scores of the authentic images
    :param positive_weights: edited image counts per resample
    :param negative_weights: authentic image counts per resample
    :return: one AUROC, or one per row of the weights
    """
    beats = (positive[None, :] > negative[:, None]) + 0.5 * (positive[None, :] == negative[:, None])
    if positive_weights is None:
        return np.array(beats.mean())
    assert negative_weights is not None
    return np.einsum("bp,bp->b", negative_weights @ beats, positive_weights) / (
        positive_weights.sum(axis=1) * negative_weights.sum(axis=1)
    )


def fmt(estimate: float, lower: float, upper: float, digits: int = 3) -> str:
    return f"{estimate:.{digits}f} [{lower:.{digits}f}, {upper:.{digits}f}]"


def calibration(
    edited_hist: np.ndarray,
    authentic_hist: np.ndarray,
    probability_sum: np.ndarray,
    *,
    skip_bins: int = 0,
):
    """
    Reliability-diagram numbers from summed histograms. Works on a single sum or on a stack of resampled sums.
    :param edited_hist: pixel counts inside the mask
    :param authentic_hist: pixel counts outside the mask
    :param probability_sum: summed predictions per calibration bin
    :param skip_bins: leave out the lowest calibration bins, e.g. 1 for only pixels above 0.1
    :return: pixels, mean prediction and fraction edited per calibration bin, and the ECE
    """
    bin_count = probability_sum.shape[-1]
    per_bin = edited_hist.shape[-1] // bin_count
    hits = edited_hist.reshape(*edited_hist.shape[:-1], bin_count, per_bin).sum(axis=-1)
    counts = hits + authentic_hist.reshape(*authentic_hist.shape[:-1], bin_count, per_bin).sum(
        axis=-1
    )
    hits, counts, probability_sum = (
        hits[..., skip_bins:],
        counts[..., skip_bins:],
        probability_sum[..., skip_bins:],
    )
    error = np.abs(hits - probability_sum).sum(axis=-1) / counts.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts, probability_sum / counts, hits / counts, error


def roc_points(
    positive: np.ndarray,
    negative: np.ndarray,
    positive_weights: np.ndarray | None = None,
    negative_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    :return: false- and true-positive rate at every cut-off, from the strictest down; with weights, one row per resample
    """
    thresholds = np.unique(np.concatenate([positive, negative, [np.inf]]))[::-1]
    flagged = (negative[None, :] >= thresholds[:, None]).astype(np.float64)
    caught = (positive[None, :] >= thresholds[:, None]).astype(np.float64)
    if positive_weights is None:
        return flagged.mean(axis=1), caught.mean(axis=1)
    assert negative_weights is not None
    return negative_weights @ flagged.T / len(negative), positive_weights @ caught.T / len(positive)


def precision_recall(edited_hist: np.ndarray, authentic_hist: np.ndarray):
    """
    Pixel precision and recall at every threshold k / HIST_BINS, from (summed) histograms.
    Works on a single sum or on a stack of resampled sums.
    :return: precision, recall and average precision; index k is the threshold k / HIST_BINS
    """
    true_positive = np.cumsum(edited_hist[..., ::-1], axis=-1)[..., ::-1]
    false_positive = np.cumsum(authentic_hist[..., ::-1], axis=-1)[..., ::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        pixel_precision = np.where(
            true_positive + false_positive > 0,
            true_positive / (true_positive + false_positive),
            1.0,
        )
    pixel_recall = true_positive / true_positive[..., :1]
    # Step-wise area: each drop in recall, from a lower threshold to the next higher one, times the precision there.
    recall_steps = pixel_recall - np.concatenate(
        [pixel_recall[..., 1:], np.zeros_like(pixel_recall[..., :1])], axis=-1
    )
    return pixel_precision, pixel_recall, (recall_steps * pixel_precision).sum(axis=-1)
