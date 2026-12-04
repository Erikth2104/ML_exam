# Vendored code

## DetectiveSAM

Official inference and evaluation code for Lek et al., *Detective SAM: Adaptive AI-Image Forgery Localization* (ICLR 2026, <https://openreview.net/forum?id=GKJHPHNFIx>).

- Source: <https://github.com/Gertlek/DetectiveSAM>
- Commit: `2ca86f12f6bab76ed693ddf105f7baa23f10b991`
- License: MIT (`DetectiveSAM/LICENSE`)

The tree is a `git archive` of that commit with one file added, `DetectiveSAM/pyproject.toml`. Upstream ships only a `requirements.txt`, so that file is what lets uv install the package (editable, as a workspace member) and lets editors and type checkers resolve `detectivesam_inference`. Leave the upstream files untouched so an update is a clean re-copy; put our own code outside `vendor/`.

Upstream's `requirements.txt` caps `torch<2.8`, which has no Python 3.15 wheels. Our `pyproject.toml` drops the cap and we run on the versions in `uv.lock` (torch 2.15).

The newer torch changes the results only at mask boundaries. On all of CocoGlide with the `detective_sam` checkpoint, on the same machine, torch 2.15 and upstream's torch 2.7.1 give the same IoU on 479 of 512 images, differ by at most 0.00003 on the rest, and give the same mean IoU and F1 to six decimals.

### Weights

The model weights (about 920 MB) are not in Git. `notebook.ipynb` downloads them from <https://huggingface.co/Gertlek/DetectiveSAM> into `DetectiveSAM/checkpoints/` and `DetectiveSAM/sam2configs/`, which upstream's `.gitignore` excludes. The Hugging Face model card says the release terms for the DetectiveSAM weights are not final, so do not redistribute them.

### Regression tests

```bash
uv run --with pytest pytest vendor/DetectiveSAM -k "not cocoglide_eval_summary"
```

The deselected test expects five CocoGlide demo pairs, but upstream ships two, so it fails as published.

### Updating

```bash
rm -rf /tmp/DetectiveSAM && git clone https://github.com/Gertlek/DetectiveSAM /tmp/DetectiveSAM
git -C /tmp/DetectiveSAM archive <commit> | tar -x -C vendor/DetectiveSAM
```

Our `pyproject.toml` survives the re-copy unless upstream adds its own. Then update the commit above, check `requirements.txt` against the dependencies in our `pyproject.toml`, and rerun the regression tests.
