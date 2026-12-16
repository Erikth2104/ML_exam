# Detective SAM under ordinary post-processing

NTNU IDATG2208 portfolio, project 10. We reproduce the two released Detective SAM checkpoints, evaluate their robustness to common image post-processing operations, and test whether test-time augmentation, ensembling and threshold tuning improve forgery localisation.

## Main results

We reproduced both checkpoints on 512 CocoGlide images and 1,053 MagicBrush test edits. Part D evaluates robustness on 100 randomly sampled images per dataset.

The controlled failure analysis in Part C and the subsequent experiments in Parts B and A use 200 matched photo pairs per dataset under five post-processing conditions. Each pair consists of an edited image and its authentic source. The full method averages both checkpoints over three views and applies a threshold chosen on separate validation images.

| Dataset | Original IoU | Full IoU | Paired gain (95% CI) | Authentic area flagged, original → full |
| --- | ---: | ---: | ---: | ---: |
| CocoGlide | 0.361 | 0.397 | +0.037 [0.025, 0.049] | 24.9% → 30.0% |
| MagicBrush | 0.414 | 0.445 | +0.032 [0.018, 0.046] | 15.3% → 17.0% |

Threshold tuning contributed the most to the gain. Large edits benefited most. Clean scores also improved, so the results leave open whether post-processing itself caused less damage. We calculate changes before rounding.

![The full method improves mean IoU on both datasets but flags more of each authentic photo on average.](results/paired_changes.png)

The figure shows the full method minus the original checkpoint. Bars show paired 95% bootstrap confidence intervals. Positive values indicate better localisation on edited images (left) and a larger falsely flagged area on authentic images (right). The latter is measured in percentage points (pp). See the [results table](results/summary.csv) for the exact values.

## Run the portfolio

Install [uv](https://docs.astral.sh/uv/) and [mise](https://mise.jdx.dev/). From the repository root, run

```sh
mise run execute
```

This command installs the locked Python dependencies and executes the five notebooks in order, saving outputs in place. The first run requires internet access for the weights and the MagicBrush test split. Allow about 45 GB of free space for dependencies, downloads and predictions. The prediction cache alone takes about 29 GiB. A CPU works, although a complete run takes several hours. The device is selected automatically.

Without mise, the equivalent command is

```sh
uv run --locked jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace \
    part_e.ipynb part_d.ipynb part_c.ipynb part_b.ipynb part_a.ipynb
```

| Notebook | Question | Main output |
| --- | --- | --- |
| [Part E](part_e.ipynb) | Can we reproduce CocoGlide and beat a logistic regression on noise residuals? | Official IoU and F1, held-out baseline |
| [Part D](part_d.ipynb) | How well does this transfer to MagicBrush and survive post-processing? | Robustness curves and bootstrap intervals |
| [Part C](part_c.ipynb) | Can we trust the heatmaps? | Calibration, AUROC, precision–recall curves and paired failure analysis |
| [Part B](part_b.ipynb) | Can test-time changes recover the lost overlap? | Validation thresholds and per-photo scores |
| [Part A](part_a.ipynb) | Which changes help, and for which edits? | Ablations, paired tests and subgroup comparisons |

### Shorter runs

- `mise run test` runs the unit tests. The dataset split test requires the prepared MagicBrush images.
- `mise run lab` starts JupyterLab.
- `mise run smoke` runs both new notebooks on two validation and two test photos per dataset. It uses the data and weights from E and D. Its notebooks and tables go to `outputs/part_b/smoke/`. The prediction cache is shared.
- `mise run improvements` runs B and A in full after E and D. It resumes from any complete cached predictions. To rerun the statistics without inference, copy [per_image.csv](results/per_image.csv) into `outputs/part_b/` (create the directory if needed), then run [Part A](part_a.ipynb).

## How the comparison works

1. **Keep the same photo pairs.** We reconstruct Part C's 200 pairs per dataset using seed 0 and the same sorted names. Each pair contains an edited image and its authentic source. We use first-turn MagicBrush edits so that earlier changes cannot affect the mask.
2. **Keep tuning separate.** We remove the evaluation photos from CocoGlide's validation list and draw 84 MagicBrush validation candidates from the remaining first turns. Excluding COCO IDs present in either test set leaves 81 and 82 validation photos respectively.
3. **Predict and align.** [predict.py](experiments/predict.py) applies the clean, JPEG 75, JPEG 50, half-resolution, blur and noise settings. It predicts the original, mirrored and rescaled views with both checkpoints. It checks that the frozen encoders agree before sharing their output. The two decoders run independently.
4. **Average before thresholding.** [score.py](experiments/score.py) averages aligned probabilities across views and/or checkpoints. It computes the precision–recall curve for each map on clean validation edits and selects the threshold with the highest pooled pixel F1. It compares that choice with 0.5 on every test condition. The two choices for each of four maps give eight variants. The second checkpoint alone is an extra baseline.
5. **Compare like with like.** [analysis.py](experiments/analysis.py) pairs results by photo ID and computes the mean over the five distortions within each photo. It uses 10,000 bootstrap draws and 50,000 paired sign flips with seed 0. Holm adjustment covers 14 primary and 44 secondary comparisons in separate families. The notebook explains each family.

A higher IoU means better overlap with the true edit. A higher flagged area on an authentic image means a worse false alarm. Report both when assessing a change in threshold.

### Edit types and sizes

CocoGlide contains GLIDE inpainting only. We use the edited object's category in [the manifest](data/cocoglide/manifest.csv). The [MagicBrush labels](experiments/magicbrush_types.csv) are project annotations made with AI assistance from the 200 first-turn instructions before analysing subgroup performance. They are not official dataset labels. The primary change determines the group.

| Group | Definition |
| --- | --- |
| Addition | Introduce an object, person or feature |
| Removal | Delete an object or feature |
| Replacement | Substitute one entity for another |
| Attribute or state | Change appearance, pose, text or state |

We classify the resized ground-truth mask as small (up to 5%), medium (above 5% through 25%) or large (above 25%). Subgroups are descriptive and can be small.

### Results and caches

The files below are a snapshot of the full run reported above. Parts B and A write new results to `outputs/part_b/` without overwriting this snapshot. Parts E, D and C write to `outputs/cocoglide/`, `outputs/magicbrush/` and `outputs/part_c/`.

| File | Contents |
| --- | --- |
| [splits.csv](results/splits.csv) | Photo IDs and validation or test membership |
| [thresholds.csv](results/thresholds.csv) | Selected thresholds and validation scores |
| [per_image.csv](results/per_image.csv) | 21,600 rows for 400 pairs, six conditions and nine methods |
| [summary.csv](results/summary.csv) | Mean IoU, F1 and authentic area flagged, with intervals and paired changes |
| [tests.csv](results/tests.csv) | Contrasts, pointwise intervals, raw and Holm-adjusted p-values |
| [subgroups.csv](results/subgroups.csv) | Original and full method by size and edit type |
| [paired_changes.png](results/paired_changes.png) | Changes in IoU and falsely flagged area |
| [compute.csv](results/compute.csv) | Device, prediction counts and inference time, excluding cache reads |

Individual predictions are stored as float32 arrays indexed by checkpoint and aligned view. The cache key includes the weights revision and preprocessing version. If you change the inputs, model weights or transformations, change the cache version in [predict.py](experiments/predict.py) before rerunning. An interrupted write never replaces a completed file. Part A needs only the per-image table.

Part B selects a device automatically by default. To use the CPU backend used for the tracked Part B snapshot, run `PORTFOLIO_DEVICE=cpu mise run improvements` after preparing Parts E and D. `mps` (Apple Silicon GPU) or `cuda` can be selected instead when available. This override applies to Part B only; Parts E, D and C select their devices separately.

A small fresh comparison found a device-dependent difference for one noise-processed CocoGlide image (`airplane_208901`): fixed-0.5 TTA+ensemble IoU was 0.5147 on CPU and 0.7266 on MPS. Repeated predictions on each device matched their respective earlier maps. This is one case, not an estimate of aggregate impact; a fixed seed does not guarantee identical results across backends.

Part B cache directories include the device, so CPU, MPS and CUDA maps are not mixed. The old unsuffixed cache is left untouched and is not reused automatically; a new cache requires additional time and space. The device suffix does not fingerprint the whole environment: use a fresh cache when hardware, software, inputs, weights or transforms change.

## Sources

- [Detective SAM paper](https://openreview.net/forum?id=GKJHPHNFIx), [vendored inference code](vendor/README.md) and [model weights](https://huggingface.co/Gertlek/DetectiveSAM). The notebooks pin the downloads. Keep the weights out of Git.
- [CocoGlide via TruFor](https://github.com/grip-unina/TruFor#cocoglide-dataset). The repository includes the prepared data and metadata. See the [archive README](data/downloads/cocoglide_raw/README.txt) and [image licence records](data/downloads/cocoglide_raw/licenses.json). COCO annotations use CC BY 4.0. The source photos have individual Flickr licences.
- [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) by Zhang et al. (2023), CC BY 4.0. Part D extracts the six test shards at a pinned revision. Part C evaluates both per-turn and cumulative masks.
