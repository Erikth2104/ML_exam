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

**Tuning the threshold alone improved localisation on both datasets.** By default, Detective SAM marks a pixel as edited
if its score exceeds 0.5. Choosing that cutoff on separate validation photos increased mean overlap on processed images
by 0.027 on CocoGlide and 0.023 on MagicBrush, with no extra predictions at test time.

We also tried combining predictions. Our _full method_ averages the two released versions of Detective SAM on three
views of each photo: the original, a mirror image and a smaller copy. We then apply the cutoff we chose for that
combination. The _original method_ uses the main model once at 0.5.

On edited photos we measure how closely the predicted region matches the actual edit. This is intersection over union
(IoU): 0 means no overlap and 1 means a perfect match. On unedited photos, any area the model marks is a mistake.

| Dataset    | Original IoU | Full IoU | Change in IoU (95% CI) | Unedited area flagged, original → full |
| ---------- | -----------: | -------: | ---------------------: | -------------------------------------: |
| CocoGlide  |        0.360 |    0.396 |  +0.036 [0.024, 0.048] |                          25.0% → 30.0% |
| MagicBrush |        0.416 |    0.434 |  +0.019 [0.004, 0.033] |                          15.3% → 14.2% |

The averages cover five ways of processing a photo: JPEG at quality 75 or 50, resizing to half the resolution and back,
blurring, and adding noise. We calculated the differences before rounding.

The table gives individual bootstrap intervals. After Holm correction across the 14 primary tests, the gain over the
original method was significant on CocoGlide (adjusted p < 0.001). The smaller gain on MagicBrush fell short of the 5%
significance threshold (adjusted p = 0.063). On MagicBrush, the tuned ensemble without test-time augmentation performed
best, reaching 0.455 IoU.

### Reading the figure

The bottom row shows the changes in the table. On CocoGlide, the full method gained 0.036 IoU and wrongly marked an
extra 5.0 percentage points of each unedited photo on average. On MagicBrush, the estimated IoU gain came with a 1.1
percentage point decrease in falsely flagged area.

![The full method increases mean overlap on both datasets. The falsely flagged area rises on CocoGlide and falls on MagicBrush.](results/paired_changes.png)

Zero means the two methods tied. The horizontal bars are 95% bootstrap confidence intervals. For example, the orange bar
for blur on the left crosses zero, so we can't tell whether the full method helped or hurt on blurred MagicBrush photos.

The _Clean_ row shows what happened without any extra processing. The full method also scored higher on clean photos.
The paired intervals for the reduction in IoU loss include zero on both datasets, so we can’t conclude that the method
makes compression or blur less damaging.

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

Parts B and C use the same 200 fixed test pairs per dataset from the [split table](results/splits.csv). This keeps the
MagicBrush photos aligned with our edit-type annotations. Both datasets use COCO photos, so we excluded photos from
either test set when choosing thresholds. This left 81 CocoGlide and 84 MagicBrush validation photos.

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
observations. We used 10,000 bootstrap draws and 50,000 paired sign flips with seed 42. We applied Holm's correction
separately to the 14 primary and 44 secondary tests.

For the subgroup comparisons, we grouped edits by the share of the image they covered: small (up to 5%), medium (over 5%
through 25%) or large (over 25%). CocoGlide uses GLIDE inpainting throughout, so we grouped edits by
[object category](dataset-loader/src/dataset/cocoglide_metadata.csv). For MagicBrush, we classified the 200 first-turn
instructions as additions, removals, replacements or changes in appearance or state. We made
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

The published run uses seed 42 in [experiments.toml](experiments.toml). After changing it, restart any open kernels.
Part D records its [100 images per dataset](experiments/part_d_42.csv) in a separate file for each seed and reuses those
filenames on later runs. The model keeps the authors’ per-image noise seeds.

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

For the full run, allow several hours on CPU and about 45 GB of free space. The first run downloads the model weights,
CocoGlide and the MagicBrush test split. This command installs the locked dependencies and executes all five notebooks
in order, saving their outputs in place:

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

| Shortcut                | When to use it                                                                              |
| ----------------------- | ------------------------------------------------------------------------------------------- |
| `mise run lab`          | Open JupyterLab.                                                                            |
| `mise run test`         | Run the unit tests. The split test needs the MagicBrush images from Part D.                 |
| `mise run smoke`        | Test prediction through analysis on two photos per dataset and split using temporary files. |
| `mise run improvements` | Run B and A, downloading missing inputs and reusing cached predictions.                     |

### Devices and cached predictions

Part B selects the device automatically. The published results used Apple Silicon (MPS). To request the same backend
explicitly, run `PORTFOLIO_DEVICE=mps mise run improvements`. You can also choose `cpu` or `cuda` for Part B. A fixed
seed does not guarantee identical predictions across devices.

A full Part B cache takes about 29 GiB per device. Smoke tests use temporary storage. Part B stores the aligned maps as
float32 arrays and writes each file only after the prediction is complete. Parts B and C keep predictions for added
noise separate by experiment seed.

The cache name includes the device, weights revision and preprocessing version. If you change the inputs, weights or
transformations, update the cache version in [predict.py](detective-sam/src/detective_sam/predict.py). Start a fresh
cache after changing hardware or software too.

## Code and data sources

- [Detective SAM](https://openreview.net/forum?id=GKJHPHNFIx): the [inference code](vendor/README.md) is in this
  repository. The notebooks download the [model weights](https://huggingface.co/Gertlek/DetectiveSAM) at a pinned
  revision. Keep the weights out of Git.
- [CocoGlide via TruFor](https://github.com/grip-unina/TruFor#cocoglide-dataset) is downloaded from a
  [pinned Hugging Face mirror](https://huggingface.co/datasets/nebula/CocoGlide/tree/275f045df7caa2544dd28de7fa86b044ab661bd0)
  and cached in `data/cocoglide/`. The repository includes the experiment annotations and splits. COCO annotations use
  CC BY 4.0. The photos have individual Flickr licences.
- [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) by Zhang et al. (2023), CC BY 4.0. Part D extracts the
  six test shards at a pinned revision.
