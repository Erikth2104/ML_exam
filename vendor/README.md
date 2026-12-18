# Vendored code

## DetectiveSAM

Official inference and evaluation code for Lek et al., *Detective SAM: Adaptive AI-Image Forgery Localization* (ICLR 2026, <https://openreview.net/forum?id=GKJHPHNFIx>).

- Source: <https://github.com/Gertlek/DetectiveSAM>
- Commit: `2ca86f12f6bab76ed693ddf105f7baa23f10b991`
- License: MIT (`DetectiveSAM/LICENSE`)

Local Python changes cover resource lookup and the corresponding test paths. Inference and scoring are unchanged. Only Python code lives in `DetectiveSAM/src/`. The original YAMLs in `DetectiveSAM/configs/share/detectivesam-inference/` install under the environment’s `share/detectivesam-inference/` directory. The [examples](DetectiveSAM/examples/) stay outside the library build. Run `uv sync --locked` from the portfolio root and follow the [CLI instructions](DetectiveSAM/README.md) to supply explicit example paths.

Upstream specifies `torch<2.8`, which has no Python 3.15 wheels. The workspace uses torch 2.15 from `uv.lock` because SAM2 still calls `torch.jit.script`, which torch 2.16 removed.

The newer torch changes the results only at mask boundaries. On all of CocoGlide with the `detective_sam` checkpoint, on the same machine, torch 2.15 and upstream's torch 2.7.1 give the same IoU on 479 of 512 images, differ by at most 0.00003 on the rest, and give the same mean IoU and F1 to six decimals.

### Weights

The model weights (about 920 MB) are not in Git. `detective_sam.ensure_weights()` downloads them from <https://huggingface.co/Gertlek/DetectiveSAM> into `.cache/detective_sam/` at the portfolio root. Installed wheels use the same relative cache under the working directory. Both CLI and Python aliases read the packaged YAMLs directly. Git ignores the weight files. The wheel and source archive exclude the weights. The Hugging Face model card says the release terms for the DetectiveSAM weights are not final, so do not redistribute them.

### Regression tests

```bash
uv run --locked python -c "import detective_sam; detective_sam.ensure_weights()"
uv run --locked --with pytest pytest vendor/DetectiveSAM
```

The pytest configuration in `DetectiveSAM/pyproject.toml` deselects only `test_baseline_cocoglide_eval_summary` because it expects five CocoGlide demo pairs and upstream ships two.

### Updating

Extract the new upstream archive into a temporary directory and compare it with the pinned commit. Map the Python package to `DetectiveSAM/src/` and upstream config directories to `DetectiveSAM/configs/share/detectivesam-inference/`. Map upstream `demo/` to `DetectiveSAM/examples/`. Preserve the local resource lookup changes, `pyproject.toml`, the portfolio’s root `.gitignore` and cached weights. Update the commit above, review dependencies, rebuild with `uv build --package detectivesam-inference` and rerun the regression tests.
