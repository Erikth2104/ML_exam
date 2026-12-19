"""Heatmap reliability, image detection and paired post-processing reports."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dataset.pairs import Item

from .evaluation import read_scores
from .experiments import SEED
from .heatmaps import HeatmapStudy
from .score import write_csv
from .statistics import (
    auroc,
    band,
    calibration,
    fmt,
    interval,
    precision_recall,
    resample_weights,
    roc_points,
    step_values,
    weighted_mean,
)
from .transforms import PostProcess

type ImageSets = dict[str, dict[str, list[Item]]]
type Runs = dict[tuple[str, str, str], dict[str, np.ndarray]]


def _show(fig, output: Path, filename: str) -> None:
    directory = output / "figures"
    directory.mkdir(exist_ok=True, parents=True)
    fig.savefig(directory / filename, dpi=150)
    plt.show()


@dataclass
class HeatmapReport:
    """Compare two benchmarks using the same resamples across checkpoints."""

    study: HeatmapStudy
    datasets: ImageSets
    checkpoints: list[str]
    pixel_role: dict[str, str]
    draws: int = 10_000
    seed: int = SEED

    def _weights(self, count: int) -> np.ndarray:
        return resample_weights(count, draws=self.draws, seed=self.seed)

    def __post_init__(self):
        # The benchmark CSV schema names the default threshold and first bin edge.
        if (
            self.study.threshold != 0.5
            or self.study.calibration_bins != 10
            or self.study.hist_bins % 2
        ):
            raise ValueError(
                "Reports require threshold 0.5, ten calibration bins and an even histogram size"
            )

    @cached_property
    def clean(self) -> Runs:
        return {
            (dataset, checkpoint, role): self.study.run(dataset, checkpoint, role, items)
            for dataset, roles in self.datasets.items()
            for checkpoint in self.checkpoints
            for role, items in roles.items()
        }

    def run(self) -> None:
        """Load or compute each run and print the inference times."""
        for (dataset, checkpoint, role), result in self.clean.items():
            print(
                f"{dataset:<11}{checkpoint:<20}{role:<10}{len(result['names']):>5} images {float(result['seconds']):>7.1f} s"
            )

    def compare_official(self, folders: dict[str, Path]) -> None:
        for dataset, folder in folders.items():
            for checkpoint in self.checkpoints:
                try:
                    official = read_scores(folder / checkpoint)
                except FileNotFoundError:
                    print(
                        f"{dataset:<11}{checkpoint:<20}no official summary.json, run part_{'e' if dataset == 'CocoGlide' else 'd'}.ipynb to compare"
                    )
                    continue
                ours = self.clean[dataset, checkpoint, "edited"]
                shared = [
                    (official[name]["iou"], iou)
                    for name, iou in zip(ours["names"], ours["iou"])
                    if name in official
                ]
                if not shared:
                    print(
                        f"{dataset:<11}{checkpoint:<20}no image names in common with the official run"
                    )
                    continue
                difference = np.abs(np.subtract(*np.array(shared).T))
                print(
                    f"{dataset:<11}{checkpoint:<20}{len(shared):>5} images, largest IoU difference {difference.max():.2e}, mean IoU {ours['iou'].mean():.4f}"
                )

    def compare_masks(self, paper: dict[str, tuple[float, float]]) -> None:
        """Score the same MagicBrush predictions against per-turn and cumulative masks."""
        ground_truths = {"this turn's mask": "edited", "all turns so far": "cumulative"}

        turns = np.array(
            [int(item.name.rsplit("_", 1)[1]) for item in self.datasets["MagicBrush"]["edited"]]
        )
        turn_numbers = np.unique(turns)
        weights = self._weights(len(turns))

        truth_rows = []
        print(
            f"{'checkpoint':<20}{'ground truth':<18}{'IoU [95% CI]':>23}{'F1 [95% CI]':>23}"
            + "".join(
                f"{f'IoU, turn {turn} ({(turns == turn).sum()})':>19}" for turn in turn_numbers
            )
        )
        for checkpoint in self.checkpoints:
            for label, role in ground_truths.items():
                result = self.clean["MagicBrush", checkpoint, role]
                metrics: dict[str, float] = {}
                for metric in ("iou", "f1"):
                    metrics[metric] = float(result[metric].mean())
                    metrics[f"{metric}_low"], metrics[f"{metric}_high"] = interval(
                        weighted_mean(result[metric], weights)
                    )
                metrics |= {
                    f"iou_turn_{turn}": float(np.mean(result["iou"][turns == turn]))
                    for turn in turn_numbers
                }
                truth_rows.append(
                    {
                        "checkpoint": checkpoint,
                        "ground_truth": label,
                        "images": len(turns),
                        **metrics,
                    }
                )
                print(
                    f"{checkpoint:<20}{label:<18}{fmt(metrics['iou'], metrics['iou_low'], metrics['iou_high']):>23}"
                    f"{fmt(metrics['f1'], metrics['f1_low'], metrics['f1_high']):>23}"
                    + "".join(f"{metrics[f'iou_turn_{turn}']:>19.3f}" for turn in turn_numbers)
                )
            gain = (
                self.clean["MagicBrush", checkpoint, "cumulative"]["iou"]
                - self.clean["MagicBrush", checkpoint, "edited"]["iou"]
            )
            print(
                f"{'':<20}{'difference':<18}{fmt(float(gain.mean()), *interval(weighted_mean(gain, weights))):>23}"
            )
            paper_iou, paper_f1 = paper[checkpoint]
            print(f"{'':<20}{'paper':<18}{paper_iou:>8.3f}{'':>15}{paper_f1:>8.3f}\n")

        for label, role in ground_truths.items():
            covered = self.clean["MagicBrush", self.checkpoints[0], role]["edited_fraction"]
            print(
                f"{label}: the mask covers {covered.mean():.1%} of the image on average, and less than 25% of it in {(covered < 0.25).mean():.0%} of the images"
            )

        write_csv(self.study.output / "magicbrush_ground_truth.csv", truth_rows)

    def reliability(self) -> None:
        """Pool pixels within calibration bins and bootstrap whole images."""
        calibration_rows = []
        fig, axes = plt.subplots(
            2, 2, figsize=(11, 8), height_ratios=[3, 1], sharex=True, layout="constrained"
        )
        for column, dataset in enumerate(self.datasets):
            for checkpoint in self.checkpoints:
                result = self.clean[dataset, checkpoint, self.pixel_role[dataset]]
                weights = self._weights(len(result["names"]))
                sums = [
                    result[key].sum(axis=0)
                    for key in ("edited_hist", "authentic_hist", "probability_sum")
                ]
                resampled = [
                    weights @ result[key]
                    for key in ("edited_hist", "authentic_hist", "probability_sum")
                ]
                total, mean_prediction, fraction_edited, ece = calibration(*sums)
                band_low, band_high = band(calibration(*resampled)[2])
                errors_by_bin: dict[str, float] = {}
                for label, skip in (("ece", 0), ("ece_above_0.1", 1)):
                    value = float(calibration(*sums, skip_bins=skip)[3])
                    low, high = interval(calibration(*resampled, skip_bins=skip)[3])
                    errors_by_bin |= {label: value, f"{label}_low": low, f"{label}_high": high}
                calibration_rows.append(
                    {
                        "dataset": dataset,
                        "checkpoint": checkpoint,
                        "images": len(result["names"]),
                        **errors_by_bin,
                    }
                )

                (line,) = axes[0, column].plot(
                    mean_prediction,
                    fraction_edited,
                    "o-",
                    label=f"{checkpoint} (ECE {float(ece):.3f})",
                )
                axes[0, column].fill_between(
                    mean_prediction, band_low, band_high, color=line.get_color(), alpha=0.25
                )
                axes[1, column].plot(
                    (np.arange(self.study.calibration_bins) + 0.5) / self.study.calibration_bins,
                    total / total.sum(),
                    "o-",
                )
            axes[0, column].plot([0, 1], [0, 1], "k--", linewidth=1, label="perfectly calibrated")
            axes[0, column].set(
                title=dataset, ylabel="fraction of pixels really edited", xlim=(0, 1), ylim=(0, 1)
            )
            axes[0, column].legend(loc="upper left")
            axes[1, column].set(
                yscale="log", xlabel="predicted probability (bin)", ylabel="share of pixels"
            )
        fig.suptitle(
            "Pixel-level reliability diagrams, edited images (bands: 95% bootstrap intervals over images)"
        )
        _show(fig, self.study.output, "reliability.png")

        write_csv(self.study.output / "calibration.csv", calibration_rows)

        print(
            f"{'dataset':<11}{'checkpoint':<20}{'ECE, all pixels':>26}{'ECE, pixels above 0.1':>28}"
        )
        for row in calibration_rows:
            print(
                f"{row['dataset']:<11}{row['checkpoint']:<20}"
                f"{fmt(float(row['ece']), float(row['ece_low']), float(row['ece_high']), 4):>26}"
                f"{fmt(float(row['ece_above_0.1']), float(row['ece_above_0.1_low']), float(row['ece_above_0.1_high']), 4):>28}"
            )

    def detection(self, *, authentic_seed: int = SEED + 1) -> None:
        """Use the heatmap maximum and resample the two classes independently."""
        fpr_grid = np.linspace(0, 1, 201)

        detection_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        for ax, dataset in zip(axes, self.datasets):
            for checkpoint in self.checkpoints:
                edited_scores = self.clean[dataset, checkpoint, "edited"]["max"]
                authentic_scores = self.clean[dataset, checkpoint, "authentic"]["max"]
                value = float(auroc(edited_scores, authentic_scores))
                edited_weights, authentic_weights = (
                    self._weights(len(edited_scores)),
                    resample_weights(len(authentic_scores), seed=authentic_seed, draws=self.draws),
                )
                low, high = interval(
                    auroc(edited_scores, authentic_scores, edited_weights, authentic_weights)
                )
                detection_rows.append(
                    {
                        "dataset": dataset,
                        "checkpoint": checkpoint,
                        "edited": len(edited_scores),
                        "authentic": len(authentic_scores),
                        "auroc": value,
                        "auroc_low": low,
                        "auroc_high": high,
                        "edited_max_above_0.5": float(
                            (edited_scores > self.study.threshold).mean()
                        ),
                        "authentic_max_above_0.5": float(
                            (authentic_scores > self.study.threshold).mean()
                        ),
                    }
                )
                false_positive_rate, true_positive_rate = roc_points(
                    edited_scores, authentic_scores
                )
                (line,) = ax.plot(
                    false_positive_rate,
                    true_positive_rate,
                    label=f"{checkpoint}, AUROC {fmt(value, low, high)}",
                )
                resampled_curves = zip(
                    *roc_points(edited_scores, authentic_scores, edited_weights, authentic_weights)
                )
                band_low, band_high = band(
                    np.stack([step_values(fpr, tpr, fpr_grid) for fpr, tpr in resampled_curves])
                )
                ax.fill_between(fpr_grid, band_low, band_high, color=line.get_color(), alpha=0.25)
                ax.plot(
                    (authentic_scores > self.study.threshold).mean(),
                    (edited_scores > self.study.threshold).mean(),
                    "ko",
                    markersize=4,
                )
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            ax.set(
                title=dataset,
                xlabel="authentic images flagged (false-positive rate)",
                ylabel="edited images caught (true-positive rate)",
            )
            ax.legend(loc="lower right", fontsize=8)
        fig.suptitle(
            "Image-level detection with the heatmap maximum (dots: maximum > 0.5; bands: 95% bootstrap intervals)"
        )
        _show(fig, self.study.output, "detection_roc.png")

        write_csv(self.study.output / "detection.csv", detection_rows)

        print(
            f"{'dataset':<11}{'checkpoint':<20}{'AUROC [95% CI]':>24}{'edited max > 0.5':>18}{'authentic max > 0.5':>21}"
        )
        for row in detection_rows:
            print(
                f"{row['dataset']:<11}{row['checkpoint']:<20}{fmt(float(row['auroc']), float(row['auroc_low']), float(row['auroc_high'])):>24}"
                f"{row['edited_max_above_0.5']:>18.1%}{row['authentic_max_above_0.5']:>21.1%}"
            )

    def precision_recall(self) -> None:
        """Compare the default operating point with the test-set pixel F1 maximum."""
        threshold_index = int(self.study.threshold * self.study.hist_bins)
        recall_grid = np.linspace(0, 1, 201)
        pr_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        for ax, dataset in zip(axes, self.datasets):
            for checkpoint in self.checkpoints:
                result = self.clean[dataset, checkpoint, self.pixel_role[dataset]]
                precision, recall, average_precision = precision_recall(
                    result["edited_hist"].sum(axis=0), result["authentic_hist"].sum(axis=0)
                )
                weights = self._weights(len(result["names"]))
                resampled_precision, resampled_recall, resampled_ap = precision_recall(
                    weights @ result["edited_hist"], weights @ result["authentic_hist"]
                )
                low, high = interval(resampled_ap)
                with np.errstate(invalid="ignore", divide="ignore"):
                    f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
                best = int(f1.argmax())
                pr_rows.append(
                    {
                        "dataset": dataset,
                        "checkpoint": checkpoint,
                        "images": len(result["names"]),
                        "average_precision": float(average_precision),
                        "ap_low": low,
                        "ap_high": high,
                        "precision_at_0.5": float(precision[threshold_index]),
                        "recall_at_0.5": float(recall[threshold_index]),
                        "pixel_f1_at_0.5": float(f1[threshold_index]),
                        "best_f1_threshold": best / self.study.hist_bins,
                        "best_pixel_f1": float(f1[best]),
                        "precision_at_best": float(precision[best]),
                        "recall_at_best": float(recall[best]),
                    }
                )
                (line,) = ax.plot(
                    recall,
                    precision,
                    label=f"{checkpoint}, AP {fmt(float(average_precision), low, high)}",
                )
                # Recall falls as the threshold rises, so each curve is reversed to read it off at fixed recall.
                band_low, band_high = band(
                    np.stack(
                        [
                            step_values(r[::-1], p[::-1], recall_grid)
                            for p, r in zip(resampled_precision, resampled_recall)
                        ]
                    )
                )
                ax.fill_between(
                    recall_grid, band_low, band_high, color=line.get_color(), alpha=0.25
                )
                ax.plot(
                    recall[threshold_index], precision[threshold_index], "o", color=line.get_color()
                )
                ax.plot(
                    recall[best],
                    precision[best],
                    "x",
                    color=line.get_color(),
                    markersize=9,
                    markeredgewidth=2,
                )
            # Mask coverage is independent of the checkpoint.
            coverage = self.clean[dataset, self.checkpoints[0], self.pixel_role[dataset]]
            edited_share = coverage["edited_hist"].sum() / (
                coverage["edited_hist"].sum() + coverage["authentic_hist"].sum()
            )
            ax.axhline(
                edited_share,
                color="k",
                linestyle="--",
                linewidth=1,
                label=f"flag everything ({edited_share:.2f})",
            )
            ax.set(
                title=dataset,
                xlabel="recall (edited pixels found)",
                ylabel="precision (flagged pixels really edited)",
                xlim=(0, 1),
                ylim=(0, 1),
            )
            ax.legend(loc="lower left", fontsize=8)
        fig.suptitle(
            "Pixel precision–recall over thresholds (dot: 0.5, cross: best pixel F1; bands: 95% bootstrap intervals)"
        )
        _show(fig, self.study.output, "precision_recall.png")

        write_csv(self.study.output / "precision_recall.csv", pr_rows)

        print(
            f"{'dataset':<11}{'checkpoint':<20}{'AP [95% CI]':>24}{'P@0.5':>8}{'R@0.5':>8}{'best t':>8}{'P@best':>8}{'R@best':>8}"
        )
        for row in pr_rows:
            print(
                f"{row['dataset']:<11}{row['checkpoint']:<20}{fmt(float(row['average_precision']), float(row['ap_low']), float(row['ap_high'])):>24}"
                f"{row['precision_at_0.5']:>8.3f}{row['recall_at_0.5']:>8.3f}{row['best_f1_threshold']:>8.3f}"
                f"{row['precision_at_best']:>8.3f}{row['recall_at_best']:>8.3f}"
            )

    def worst_clean(self, checkpoint: str) -> None:
        fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
        for row_axes, dataset in zip(axes, self.datasets):
            result = self.clean[dataset, checkpoint, self.pixel_role[dataset]]
            by_name = {item.name: item for item in self.datasets[dataset][self.pixel_role[dataset]]}
            for ax, index in zip(row_axes, np.argsort(result["iou"])[:4]):
                _overlay(
                    self.study,
                    checkpoint,
                    ax,
                    by_name[str(result["names"][index])],
                    None,
                    f"{dataset} {result['names'][index]}\nIoU {float(result['iou'][index]):.2f}, edited {float(result['edited_fraction'][index]):.1%}",
                )
        fig.suptitle(f"Worst clean predictions ({checkpoint}; green: true edit)")
        _show(fig, self.study.output, "worst_clean.png")


def _overlay(study: HeatmapStudy, checkpoint: str, axis, item, post, caption: str) -> None:
    detection = study.detect(checkpoint, item, post)
    axis.imshow(detection.sample.target_image)
    axis.imshow(detection.probability, cmap="magma", vmin=0, vmax=1, alpha=0.6)
    truth = detection.ground_truth
    assert truth is not None
    if truth.any():
        axis.contour(truth, levels=[0.5], colors="lime", linewidths=1)
    axis.set_title(caption, fontsize=8)
    axis.axis("off")


def _score_label(scores, role: str, position: int) -> str:
    if role == "authentic":
        return f"flagged {scores['flagged'][position]:.1%}"
    return f"IoU {scores['iou'][position]:.2f}"


@dataclass
class PostProcessingReport:
    """Compare matched edited and authentic pairs under fixed input transformations."""

    study: HeatmapStudy
    pairs: ImageSets
    checkpoint: str
    settings: dict[str, PostProcess | None]
    seed_control: str
    false_alarm_area: float
    draws: int = 10_000
    seed: int = SEED

    @cached_property
    def runs(self) -> Runs:
        failure = {}
        for dataset, roles in self.pairs.items():
            for setting, transform in self.settings.items():
                for role, items in roles.items():
                    failure[dataset, setting, role] = self.study.run(
                        dataset,
                        self.checkpoint,
                        role,
                        items,
                        setting=f"{setting}_seed_{SEED}"
                        if setting.startswith("noise")
                        else setting,
                        post=transform,
                        seed_offset=int(setting == self.seed_control),
                    )
        return failure

    def run(self) -> None:
        """Load or compute each run and print the inference times."""
        for dataset, roles in self.pairs.items():
            for setting in self.settings:
                seconds = sum(float(self.runs[dataset, setting, role]["seconds"]) for role in roles)
                print(f"{dataset:<11}{setting:<13}{len(roles['edited'])} pairs {seconds:>7.1f} s")

    def summary(self) -> list[dict]:
        """Report paired changes from clean, keeping each source with its edit."""
        failure = self.runs
        failure_rows = []
        for dataset, roles in self.pairs.items():
            weights = resample_weights(len(roles["edited"]), draws=self.draws, seed=self.seed)
            reference = {role: failure[dataset, "clean", role] for role in roles}
            for setting in self.settings:
                edited, authentic = (
                    failure[dataset, setting, "edited"],
                    failure[dataset, setting, "authentic"],
                )
                estimates: dict[str, float] = {}
                measures = {
                    "iou": (edited["iou"], reference["edited"]["iou"]),
                    "f1": (edited["f1"], reference["edited"]["f1"]),
                    "authentic_flagged_area": (
                        authentic["flagged"],
                        reference["authentic"]["flagged"],
                    ),
                    "false_alarm_rate": (
                        authentic["flagged"] >= self.false_alarm_area,
                        reference["authentic"]["flagged"] >= self.false_alarm_area,
                    ),
                }
                for name, (values, clean_values) in measures.items():
                    values, clean_values = (
                        values.astype(np.float64),
                        clean_values.astype(np.float64),
                    )
                    estimates[name] = float(values.mean())
                    estimates[f"{name}_low"], estimates[f"{name}_high"] = interval(
                        weighted_mean(values, weights)
                    )
                    estimates[f"{name}_delta"] = float((values - clean_values).mean())
                    estimates[f"{name}_delta_low"], estimates[f"{name}_delta_high"] = interval(
                        weighted_mean(values - clean_values, weights)
                    )
                estimates["iou_abs_delta"] = float(
                    np.abs(edited["iou"] - reference["edited"]["iou"]).mean()
                )
                resampled = auroc(edited["max"], authentic["max"], weights, weights)
                resampled_clean = auroc(
                    reference["edited"]["max"], reference["authentic"]["max"], weights, weights
                )
                estimates["auroc"] = float(auroc(edited["max"], authentic["max"]))
                estimates["auroc_low"], estimates["auroc_high"] = interval(resampled)
                estimates["auroc_delta"] = estimates["auroc"] - float(
                    auroc(reference["edited"]["max"], reference["authentic"]["max"])
                )
                estimates["auroc_delta_low"], estimates["auroc_delta_high"] = interval(
                    resampled - resampled_clean
                )
                failure_rows.append(
                    {
                        "dataset": dataset,
                        "setting": setting,
                        "pairs": len(edited["names"]),
                        **estimates,
                    }
                )

        write_csv(self.study.output / "failure_post_processing.csv", failure_rows)

        def delta(record: dict, metric: str, digits: int = 3) -> str:
            return f"{record[f'{metric}_delta']:+.{digits}f} [{record[f'{metric}_delta_low']:+.{digits}f}, {record[f'{metric}_delta_high']:+.{digits}f}]"

        for dataset in self.pairs:
            print(f"\n{dataset}, {self.checkpoint}, {len(self.pairs[dataset]['edited'])} pairs")
            print(
                f"{'setting':<13}{'IoU edited':>8}{'Δ IoU':>27}{'|Δ IoU|':>9}{'flagged area':>14}{'Δ area':>27}{'false alarms':>14}{'AUROC':>8}{'Δ AUROC':>27}"
            )
            for row in (row for row in failure_rows if row["dataset"] == dataset):
                print(
                    f"{row['setting']:<13}{row['iou']:>8.3f}{delta(row, 'iou'):>27}{row['iou_abs_delta']:>9.3f}{row['authentic_flagged_area']:>14.3f}"
                    f"{delta(row, 'authentic_flagged_area'):>27}{row['false_alarm_rate']:>14.1%}{row['auroc']:>8.3f}{delta(row, 'auroc'):>27}"
                )
            moved = np.abs(
                failure[dataset, self.seed_control, "edited"]["iou"]
                - failure[dataset, "clean", "edited"]["iou"]
            )
            print(
                f"{self.seed_control}, per edited image: IoU moves by more than 0.05 on {float((moved > 0.05).mean()):.1%} of them, "
                f"95th percentile {float(np.percentile(moved, 95)):.3f}, largest {float(moved.max()):.3f}"
            )
        return failure_rows

    def plot(self, failure_rows: list[dict]) -> None:
        panels = {
            "iou": "mean IoU, edited images",
            "authentic_flagged_area": "flagged area, authentic images",
            "false_alarm_rate": f"false alarms (≥{self.false_alarm_area:.0%} flagged)",
            "auroc": "detection AUROC (heatmap max)",
        }
        settings = list(self.settings)
        fig, axes = plt.subplots(
            len(self.pairs), len(panels), figsize=(16, 7), layout="constrained", squeeze=False
        )
        for row_axes, dataset in zip(axes, self.pairs):
            rows = [row for row in failure_rows if row["dataset"] == dataset]
            for ax, (name, title) in zip(row_axes, panels.items()):
                values = np.array([row[name] for row in rows])
                errors = np.array(
                    [
                        [
                            float(row[name]) - float(row[f"{name}_low"]),
                            float(row[f"{name}_high"]) - float(row[name]),
                        ]
                        for row in rows
                    ]
                ).T
                ax.errorbar(range(len(settings)), values, yerr=errors, fmt="o", capsize=4)
                ax.axhline(values[0], color="k", linestyle="--", linewidth=1)
                ax.set_xticks(range(len(settings)), settings, rotation=35, ha="right")
                ax.set_title(f"{dataset}: {title}", fontsize=10)
        fig.suptitle(
            f"Post-processing applied to {self.checkpoint}'s input, same pairs in every setting (95% bootstrap CIs, dashed: clean)"
        )
        _show(fig, self.study.output, "failure_post_processing.png")

    def atlas(self) -> None:
        """Show the largest increase in flagged area and largest IoU loss for each transform."""
        failure = self.runs
        damaging = [setting for setting, post in self.settings.items() if post is not None]
        columns = [(dataset, role) for dataset in self.pairs for role in ("authentic", "edited")]
        fig, axes = plt.subplots(
            len(damaging),
            2 * len(columns),
            figsize=(2.2 * 2 * len(columns), 2.4 * len(damaging)),
            layout="constrained",
        )
        for row_axes, setting in zip(axes, damaging):
            for column, (dataset, role) in enumerate(columns):
                before, after = failure[dataset, "clean", role], failure[dataset, setting, role]
                if role == "authentic":
                    index = int(np.argmax(after["flagged"] - before["flagged"]))
                else:
                    index = int(np.argmax(before["iou"] - after["iou"]))
                item = self.pairs[dataset][role][index]
                _overlay(
                    self.study,
                    self.checkpoint,
                    row_axes[2 * column],
                    item,
                    None,
                    f"{dataset} {role}, clean\n{_score_label(before, role, index)}",
                )
                _overlay(
                    self.study,
                    self.checkpoint,
                    row_axes[2 * column + 1],
                    item,
                    self.settings[setting],
                    f"{setting}\n{_score_label(after, role, index)}",
                )
        fig.suptitle(
            f"Failure atlas: the image each setting hurts most ({self.checkpoint}; green: true edit)"
        )
        _show(fig, self.study.output, "failure_atlas.png")
