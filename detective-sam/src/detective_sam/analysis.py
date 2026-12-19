"""Paired bootstrap intervals and randomisation tests for Parts B and A."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from detective_sam.experiments import generator
from detective_sam.predict import DATASETS, OUT, SETTINGS
from detective_sam.score import METHODS, write_csv

METRICS = ("iou", "f1", "flagged")
POOLED = "postprocessed"
CONDITIONS = (*SETTINGS, POOLED)
RESAMPLES = 10_000
PERMUTATIONS = 50_000


@lru_cache(maxsize=1)
def resampling_weights(n: int, draws: int):
    """A row counts how often each of the n photos is sampled in one bootstrap draw."""
    rng = generator()
    return rng.multinomial(n, np.full(n, 1 / n), size=draws)


def bootstrap(values, draws=RESAMPLES):
    """Resample rows jointly. Each row represents one independent source photo."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    weights = resampling_weights(n, draws)
    bootstrap_means = weights @ values.reshape(n, -1) / n
    bounds = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)
    return bounds.reshape((2, *values.shape[1:]))


def paired_tests(differences, draws=PERMUTATIONS):
    """Two-sided paired randomisation tests of the mean difference, one per column."""
    diff = np.asarray(differences, dtype=float)
    observed = np.abs(diff.sum(axis=0))
    rng = generator()
    hits = np.zeros_like(observed, dtype=int)
    for start in range(0, draws, 1000):
        batch = min(1000, draws - start)
        signs = rng.choice([-1.0, 1.0], size=(batch, len(diff)))
        hits += (np.abs(signs @ diff) >= observed - 1e-12).sum(axis=0)
    return (hits + 1) / (draws + 1)


def holm(p_values):
    """Adjust a family of p-values for multiple comparisons using Holm's method."""
    p = np.asarray(p_values)
    order = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    adjusted[order] = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(max=1)
    return adjusted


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


def compare_methods(dataset, data):
    """Primary comparisons use the full method. Secondary tests isolate components."""
    contrasts, differences = [], []

    def compare(family, setting, method, reference):
        scores = data[setting]
        iou = scores[:, :, METRICS.index("iou")]
        differences.append(iou[:, METHODS.index(method)] - iou[:, METHODS.index(reference)])
        contrasts.append(
            {
                "family": family,
                "dataset": dataset,
                "setting": setting,
                "method": method,
                "reference": reference,
                "n": len(scores),
            }
        )

    for condition in CONDITIONS:
        compare("primary", condition, "full", "original")
    for condition in ("clean", POOLED):
        for variant in METHODS:
            if variant not in ("original", "full"):
                compare("secondary", condition, variant, "original")
        for baseline in (
            "ensemble+threshold",
            "tta+threshold",
            "tta+ensemble",
            "sota",
        ):
            compare("secondary", condition, "full", baseline)

    matrix = np.column_stack(differences)
    for row, estimate, p in zip(contrasts, estimates(matrix), paired_tests(matrix)):
        row.update(**estimate, p=p)
    return contrasts


def subgroup_rows(dataset, rows, names, data):
    labels = {r["name"]: r for r in rows}
    for field in ("size", "edit_type"):
        group = np.array([labels[name][field] for name in names])
        for label in sorted(set(group)):
            for setting, scores in data.items():
                subset = scores[group == label]
                for row in summary_rows(dataset, setting, subset):
                    if row["method"] in ("original", "full"):
                        yield dict(group=field, label=label, **row)


def analyse(rows, out=OUT):
    summary, significance, groups = [], [], []
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        names, data = paired_data(subset)
        for setting, scores in data.items():
            summary.extend(summary_rows(dataset, setting, scores))
        significance.extend(compare_methods(dataset, data))
        groups.extend(subgroup_rows(dataset, subset, names, data))
    for family in ("primary", "secondary"):
        comparisons = [r for r in significance if r["family"] == family]
        for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
            row["p_holm"] = adjusted
    write_csv(out / "summary.csv", summary)
    write_csv(out / "tests.csv", significance)
    write_csv(out / "subgroups.csv", groups)
    return summary, significance, groups
