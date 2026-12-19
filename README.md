# Detective SAM: finding edits after compression, resizing, blur and noise

NTNU · IDATG2208 Machine Learning · Portfolio project 10

Detective SAM is a model designed to locate AI-generated edits in photographs. It relies on differences in how edited
and unedited regions respond to small image perturbations, such as blur and noise.

This raises an interesting question: how well does the model perform when a photograph has already been compressed,
resized or blurred?

We reproduce the published evaluation of Detective SAM on CocoGlide and MagicBrush, investigate how common
post-processing operations affect its performance, and explore whether test-time augmentation, ensembling and threshold
tuning can improve localisation without retraining the model.

## What we found

**Changing the threshold made the biggest difference.** Detective SAM gives each pixel a score. By default, it marks a
pixel as edited if the score exceeds 0.5. Choosing that cutoff on a separate set of photos improved mean overlap by
0.026 on both datasets, with no extra predictions at test time.

We also tried combining predictions. Our _full method_ averages the two released versions of Detective SAM on three
views of each photo: the original, a mirror image and a smaller copy. We then apply the cutoff we chose for that
combination. The _original method_ uses the main model once at 0.5.

On edited photos we measure how closely the predicted region matches the actual edit. This is intersection over union
(IoU): 0 means no overlap and 1 means a perfect match. On unedited photos, any area the model marks is a mistake.

| Dataset    | Original IoU | Full IoU | Change in IoU (95% CI) | Unedited area flagged, original → full |
| ---------- | -----------: | -------: | ---------------------: | -------------------------------------: |
| CocoGlide  |        0.361 |    0.397 |  +0.037 [0.025, 0.049] |                          24.9% → 30.0% |
| MagicBrush |        0.414 |    0.445 |  +0.032 [0.018, 0.046] |                          15.3% → 17.0% |

The averages cover five ways of processing a photo: JPEG at quality 75 or 50, resizing to half the resolution and back,
blurring, and adding noise. We calculated the differences before rounding.

### Reading the figure

The bottom row shows the numbers in the table as changes from the original method. Take the two teal circles for
CocoGlide. On the left, the full method gained 0.037 IoU. On the right, it wrongly marked an extra 5.1 percentage points
of each unedited photo on average, up from 24.9% to 30.0%. So a move to the right is good in the first panel and bad in
the second. The orange squares show the same comparison for MagicBrush.

![Mean changes in overlap and falsely flagged area by condition. Both datasets show better overlap but more falsely flagged area on average.](results/paired_changes.png)

Zero means the two methods tied. The horizontal bars are 95% bootstrap confidence intervals. For example, the orange bar
for blur on the left crosses zero, so we can't tell whether the full method helped or hurt on blurred MagicBrush photos.

The _Clean_ row shows what happened without any extra processing. We left it out of the average, but it matters for
interpreting the result: the full method also did better on clean photos. We can say it found edits more accurately on
average, especially large ones. We can't say that compression or blur did less damage.

## What we ran

We started by reproducing the results in the [Detective SAM paper](https://openreview.net/forum?id=GKJHPHNFIx) with both
released checkpoints. The notebooks follow the course grading tasks, so they run from E to A.

| Notebook               | Experiment                                                                                                                                                     |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Part E](part_e.ipynb) | Evaluate both checkpoints on all 512 CocoGlide images. Compare them with logistic regression on noise residuals using 154 held-out images.                     |
| [Part D](part_d.ipynb) | Evaluate all 1,053 MagicBrush test edits. Try several strengths of each distortion on 100 randomly sampled images per dataset.                                 |
| [Part C](part_c.ipynb) | Check pixel calibration, detection AUROC and precision–recall curves. Compare clean and processed versions of 200 edited and unedited photo pairs per dataset. |
| [Part B](part_b.ipynb) | Try test-time augmentation, checkpoint averaging and threshold tuning on the same 200 pairs per dataset.                                                       |
| [Part A](part_a.ipynb) | Leave out one technique at a time, test the paired differences and compare results by edit type and size.                                                      |

### Why we used first edits for the paired comparison

A MagicBrush photo can go through several edits. If the first instruction removes a car and the second changes the sky,
the second mask covers only the sky. A model that finds both changes gets penalised for finding the first one. Part C
compares the individual masks with the union of all masks up to each turn. For the paired experiment we used only first
edits, so there's no ambiguity about which change to score.

We drew the pairs from sorted filenames with seed 0. Both datasets use COCO photos, so we excluded photo IDs from
**either** test set when choosing thresholds. That left 81 CocoGlide and 82 MagicBrush validation photos. The
[split table](results/splits.csv) lists every ID.

### How we compared the methods

[The prediction code](detective-sam/src/detective_sam/predict.py) lines up the mirrored and resized predictions with the
original photo. The checkpoints share encoder output only after we verify that their encoder weights match. Each decoder
runs separately.

[The scoring code](detective-sam/src/detective_sam/score.py) averages the pixel scores before applying a threshold. We
tried all eight combinations of the three techniques, plus the second checkpoint on its own. For each combination that
uses threshold tuning, we chose the cutoff that maximised pixel F1 on the clean validation edits and kept it fixed for
every distortion.

[The analysis](detective-sam/src/detective_sam/analysis.py) matches observations by photo ID. We average the five
processed scores for each photo before comparing methods, so five versions of one photo don't count as five independent
observations. We used 10,000 bootstrap draws and 50,000 paired sign flips with seed 0. We applied Holm's correction
separately to the 14 primary and 44 secondary tests.

For the subgroup comparisons, we grouped edits by the share of the image they covered: small (up to 5%), medium (over 5%
through 25%) or large (over 25%). CocoGlide uses GLIDE inpainting throughout, so we grouped edits by
[object category](data/cocoglide/manifest.csv). For MagicBrush, we classified the 200 first-turn instructions as
additions, removals, replacements or changes in appearance or state. We made
[these labels](dataset-loader/src/dataset/magicbrush_types.csv) with AI assistance before comparing the groups. They're
our annotations, not official MagicBrush labels. Some groups are small, so we treat the breakdown as descriptive.

## Explore the results

You can check the numbers without downloading the models. These files come from the run above. New runs write to
`outputs/`, leaving the copies in `results/` alone.

| File                                             | What's in it                                                                              |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| [summary.csv](results/summary.csv)               | IoU, F1 and falsely flagged area for each method and condition, with confidence intervals |
| [per_image.csv](results/per_image.csv)           | All 21,600 observations: 400 pairs × 6 conditions including clean × 9 methods             |
| [paired_changes.png](results/paired_changes.png) | The figure above                                                                          |
| [tests.csv](results/tests.csv)                   | Paired differences, intervals and p-values before and after correction                    |
| [subgroups.csv](results/subgroups.csv)           | Results by edit size and type                                                             |
| [thresholds.csv](results/thresholds.csv)         | Selected cutoffs and validation scores                                                    |
| [splits.csv](results/splits.csv)                 | Validation and test photo IDs                                                             |
| [compute.csv](results/compute.csv)               | Device, prediction counts and inference time, excluding cache reads                       |

## Run it yourself

Install [uv](https://docs.astral.sh/uv/) and run the commands below from the repository root. The shortcuts use
[mise](https://mise.jdx.dev/).

To repeat just the statistical analysis, copy the saved scores into the directory Part A reads, then open
[Part A](part_a.ipynb) in JupyterLab and run all cells:

```sh
mkdir -p outputs/part_b
cp -n results/per_image.csv outputs/part_b/
uv run --locked jupyter lab
```

The `-n` flag preserves any scores you've already generated. If the file exists, Part A will use those scores instead.

For the full run, allow several hours on CPU and about 45 GB of free space. The first run downloads the model weights
and MagicBrush test split. This command installs the locked dependencies and executes all five notebooks in order,
saving their outputs in place:

```sh
mise run execute
```

Without mise, use:

```sh
uv run --locked jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace \
    part_e.ipynb part_d.ipynb part_c.ipynb part_b.ipynb part_a.ipynb
```

Parts E, D and C write to `outputs/cocoglide/`, `outputs/magicbrush/` and `outputs/part_c/`. Parts B and A share
`outputs/part_b/`.

| Shortcut                | When to use it                                                                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `mise run lab`          | Open JupyterLab.                                                                                                                      |
| `mise run test`         | Run the unit tests. The split test needs the MagicBrush images from Part D.                                                           |
| `mise run smoke`        | After E and D, try B and A on two validation and two test photos per dataset. The notebooks and tables go to `outputs/part_b/smoke/`. |
| `mise run improvements` | Run B and A in full after E and D, reusing any completed predictions.                                                                 |

### Devices and cached predictions

Part B picks a device automatically. We used the CPU for the results in this repository. To use the same backend after
running E and D:

```sh
PORTFOLIO_DEVICE=cpu mise run improvements
```

You can also choose `mps` on Apple Silicon or `cuda` on a supported GPU. This setting only controls Part B. A fixed seed
doesn't guarantee identical predictions across devices. For example, on the noisy CocoGlide image `airplane_208901`,
averaging all six predictions at a threshold of 0.5 gave 0.5147 IoU on CPU and 0.7266 on MPS. We could repeat both
results, but one photo tells us little about the effect on the overall average.

A full Part B cache takes about 29 GiB per device. Smoke runs and full runs share predictions on the same device. Part B
stores the aligned maps as float32 arrays and writes each file only after the prediction is complete. Older caches
without a device suffix stay on disk but aren't reused.

The cache name includes the device, weights revision and preprocessing version. If you change the inputs, weights or
transformations, update the cache version in [predict.py](detective-sam/src/detective_sam/predict.py). Start a fresh
cache after changing hardware or software too.

## Code and data sources

- [Detective SAM](https://openreview.net/forum?id=GKJHPHNFIx): the [inference code](vendor/README.md) is in this
  repository. The notebooks download the [model weights](https://huggingface.co/Gertlek/DetectiveSAM) at a pinned
  revision. Keep the weights out of Git.
- [CocoGlide via TruFor](https://github.com/grip-unina/TruFor#cocoglide-dataset): the repository includes the prepared
  data and metadata. COCO annotations use CC BY 4.0. The photos have individual Flickr licences. See the
  [archive README](data/downloads/cocoglide_raw/README.txt) and
  [licence records](data/downloads/cocoglide_raw/licenses.json).
- [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) by Zhang et al. (2023), CC BY 4.0. Part D extracts the
  six test shards at a pinned revision.
