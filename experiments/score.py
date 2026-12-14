"""Choose thresholds on clean validation images, then score all variants on matched pairs."""

import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from detectivesam_inference.dataset import create_combined_mask
from PIL import Image

from experiments.predict import (
    CHECKPOINTS,
    DATASETS,
    OUT,
    ROOT,
    SETTINGS,
    SIZE,
    VIEWS,
    Photo,
)

# A map is averaged before any pixels are thresholded. The two names for each
# map specify its fixed (0.5) and validation-tuned operating points.
VARIANTS = {
    "original": ("original", "threshold"),
    "tta": ("tta", "tta+threshold"),
    "ensemble": ("ensemble", "ensemble+threshold"),
    "tta+ensemble": ("tta+ensemble", "full"),
}
METHODS = [name for pair in VARIANTS.values() for name in pair] + ["sota"]
GRID = np.arange(1000) / 1000


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ground_truth(photo: Photo):
    with Image.open(photo.path("mask")) as mask:
        resized = mask.resize((SIZE, SIZE), Image.NEAREST)
        return create_combined_mask(np.asarray(resized)).astype(bool)


def average_maps(maps: np.ndarray):
    """Input dimensions are checkpoint, view, height and width."""
    return {
        "original": maps[0, 0],
        "tta": maps[0].mean(axis=0),
        "ensemble": maps[:, 0].mean(axis=0),
        "tta+ensemble": maps.mean(axis=(0, 1)),
    }


def histogram(probability, truth):
    """Count positive and negative pixels by how many thresholds they exceed."""
    # 'left' gives the official strict comparison probability > threshold, even on ties.
    bins = np.searchsorted(GRID.astype(np.float32), probability, side="left")
    return np.stack([np.bincount(bins[mask], minlength=len(GRID) + 1) for mask in (truth, ~truth)])


def precision_recall(hist):
    """Pool validation pixels. A bin with index k contributes to thresholds 0 through k-1."""
    tp, fp = np.cumsum(hist[:, :0:-1], axis=1)[:, ::-1]
    positives = hist[0].sum()
    precision = np.divide(tp, tp + fp, out=np.ones(len(GRID)), where=tp + fp > 0)
    recall = tp / positives
    f1 = 2 * tp / (positives + tp + fp)
    return precision, recall, f1


def tune(photos: list[Photo]):
    """Fit one threshold per map on validation data alone. Ties favour the lowest."""
    hist = {name: np.zeros((2, len(GRID) + 1), dtype=np.int64) for name in VARIANTS}
    for photo in photos:
        if photo.split != "validation":
            raise ValueError("Only validation photos can be used for threshold selection.")
        truth = ground_truth(photo)
        with np.load(photo.cache("clean", "target")) as cache:
            for name, prob in average_maps(cache["maps"]).items():
                hist[name] += histogram(prob, truth)

    rows = []
    for name, counts in hist.items():
        precision, recall, f1 = precision_recall(counts)
        best = int(f1.argmax())
        rows.append(
            {
                "dataset": photos[0].dataset,
                "map": name,
                "images": len(photos),
                "threshold": float(GRID[best]),
                "precision": precision[best],
                "recall": recall[best],
                "pixel_f1": f1[best],
                "default_pixel_f1": f1[500],
            }
        )
    return rows


def masks(maps: np.ndarray, thresholds: dict[str, float]):
    for name, prob in average_maps(maps).items():
        fixed, tuned = VARIANTS[name]
        yield fixed, prob > 0.5
        yield tuned, prob > thresholds[name]
    # Standalone second checkpoint, to test whether an ensemble adds anything.
    yield "sota", maps[1, 0] > 0.5


def overlap(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Per-image IoU and F1, using the official empty-mask convention."""
    intersection = np.count_nonzero(predicted & truth)
    total = np.count_nonzero(predicted) + np.count_nonzero(truth)
    if not total:
        return 1.0, 1.0
    return intersection / (total - intersection), 2 * intersection / total


def size_group(fraction: float) -> str:
    if fraction <= 0.05:
        return "small"
    if fraction <= 0.25:
        return "medium"
    return "large"


def edit_types() -> dict[str, dict[str, str]]:
    # CocoGlide has only one operation (GLIDE inpainting), so use its object groups.
    coco = read_csv(ROOT / "data/cocoglide/manifest.csv")
    magic = read_csv(Path(__file__).with_name("magicbrush_types.csv"))
    return {
        "CocoGlide": {r["name"]: r["edit_type"] for r in coco if r["kind"] == "edited"},
        "MagicBrush": {r["name"]: r["edit_type"] for r in magic},
    }


def score_pair(photo: Photo, setting: str, truth: np.ndarray, thresholds: dict[str, float]):
    with np.load(photo.cache(setting, "target")) as edited:
        scores = {method: overlap(mask, truth) for method, mask in masks(edited["maps"], thresholds)}
    with np.load(photo.cache(setting, "source")) as authentic:
        for method, mask in masks(authentic["maps"], thresholds):
            iou, f1 = scores[method]
            yield {"method": method, "iou": iou, "f1": f1, "flagged": mask.mean()}


def evaluate(groups, threshold_rows, out=OUT):
    """Save the exact split, then apply the frozen thresholds to test pairs."""
    cases = [asdict(photo) | {"coco_id": photo.coco_id} for photos in groups.values() for photo in photos]
    write_csv(out / "splits.csv", cases)

    labels = edit_types()
    results = []
    for dataset in DATASETS:
        thresholds = {r["map"]: float(r["threshold"]) for r in threshold_rows if r["dataset"] == dataset}
        for photo in groups[dataset, "test"]:
            truth = ground_truth(photo)
            details = {
                "dataset": dataset,
                "name": photo.name,
                "edit_type": labels[dataset][photo.name],
                "size": size_group(truth.mean()),
            }
            for setting in SETTINGS:
                for scores in score_pair(photo, setting, truth, thresholds):
                    results.append(details | {"setting": setting} | scores)
    write_csv(out / "per_image.csv", results)
    return results


def compute_report(jobs):
    counts, seconds = Counter(), Counter()
    for photo, setting, role in jobs:
        with np.load(photo.cache(setting, role)) as cache:
            device = str(cache["device"])
            counts[device] += 1
            seconds[device] += float(cache["seconds"])
    return [
        {
            "device": d,
            "inputs": n,
            "encoder_triplets": len(VIEWS) * n,
            "checkpoint_predictions": len(VIEWS) * len(CHECKPOINTS) * n,
            "inference_seconds": seconds[d],
        }
        for d, n in counts.items()
    ]
