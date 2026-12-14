"""Paired bootstrap intervals for Part B."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from experiments.predict import SETTINGS
from experiments.score import METHODS

METRICS = ("iou", "f1", "flagged")
POOLED = "postprocessed"
RESAMPLES = 10_000


@lru_cache(maxsize=1)
def resampling_weights(n: int, draws: int):
    """A row counts how often each of the n photos is sampled in one bootstrap draw."""
    rng = np.random.default_rng(0)
    return rng.multinomial(n, np.full(n, 1 / n), size=draws)


def bootstrap(values, draws=RESAMPLES):
    """Resample rows jointly. Each row represents one independent source photo."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    weights = resampling_weights(n, draws)
    estimates = weights @ values.reshape(n, -1) / n
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    return bounds.reshape((2, *values.shape[1:]))


def paired_data(rows):
    """Join by ID so a missing or duplicated score cannot shift the pairing."""
    pairs = defaultdict(dict)
    for row in rows:
        key = row["setting"], row["method"]
        record = pairs[row["name"]]
        if key in record:
            raise ValueError(f"Duplicate result for {row['name']}, {key}")
        record[key] = [float(row[m]) for m in METRICS]
    expected = {(setting, method) for setting in SETTINGS for method in METHODS}
    if not pairs or any(record.keys() != expected for record in pairs.values()):
        raise ValueError("Incomplete comparison. Every photo needs every method and setting.")
    names = sorted(pairs)
    data = {}
    for setting in SETTINGS:
        data[setting] = np.array([[pairs[name][setting, m] for m in METHODS] for name in names])
    # Keep the five correlated observations of a photo together throughout.
    data[POOLED] = np.mean([data[s] for s in SETTINGS if s != "clean"], axis=0)
    return names, data


def estimates(values):
    mean = values.mean(axis=0)
    low, high = bootstrap(values)
    return [{"mean": m, "low": lo, "high": hi} for m, lo, hi in zip(mean, low, high)]


def summary_rows(dataset, setting, scores):
    """Absolute performance and paired changes for each metric and operating point."""
    delta = scores - scores[:, [METHODS.index("original")]]
    rows = []
    for index, metric in enumerate(METRICS):
        absolute = estimates(scores[:, :, index])
        change = estimates(delta[:, :, index])
        for method, result, diff in zip(METHODS, absolute, change):
            rows.append(
                dict(
                    dataset=dataset,
                    setting=setting,
                    method=method,
                    metric=metric,
                    n=len(scores),
                    **result,
                    delta=diff["mean"],
                    delta_low=diff["low"],
                    delta_high=diff["high"],
                )
            )
    return rows
