# DetectiveSAM

DetectiveSAM is an inference-only image forgery localization bundle built around SAM2. This GitHub repo keeps the lightweight code, configs, and demo assets. The full runnable bundle with model weights is hosted on Hugging Face:

- https://huggingface.co/Gertlek/DetectiveSAM

## What is bundled

- Inference checkpoint configs under `configs/share/detectivesam-inference/checkpoints/`
- SAM2 config under `configs/share/detectivesam-inference/sam2configs/`
- Poster demo pairs under `examples/cocoglide/`, `examples/flux_test/`, and `examples/qwen_test/`
- A drop-in single-image slot at `examples/user_image/demo_input.png`

Built-in checkpoint aliases:

- `detective_sam`
- `detective_sam_sota`

## Setup

From the portfolio root, sync the shared environment and download the pinned weights from Hugging Face.

```bash
uv sync --locked
uv run --locked python -c "import detective_sam; detective_sam.ensure_weights()"
source .venv/bin/activate
cd vendor/DetectiveSAM
```

Run the commands below from this directory. The examples are available in the checkout only. The expected weight paths are documented in
[checkpoints/README.md](configs/share/detectivesam-inference/checkpoints/README.md) and [sam2configs/README.md](configs/share/detectivesam-inference/sam2configs/README.md).

See the [Python API](API.md) for in-memory evaluation. Both commands accept `--parameters`, `--sam-config` and
`--sam-checkpoint` alongside `--checkpoint` for files outside the default layout.

## Poster Demo Flows

### 1. Live single-image demo

Place your image at `examples/user_image/demo_input.png`, then run:

```bash
detective-sam-predict \
  --checkpoint detective_sam \
  --target examples/user_image/demo_input.png \
  --output-dir outputs/poster_user_image
```

In this mode the CLI reuses the target image as its own source reference so the demo stays runnable with a single image.

### 2. Bundled baseline example

Run the CocoGlide sample `banana_28809` with its original source and mask to reproduce the benchmark seed.

```bash
detective-sam-predict \
  --checkpoint detective_sam \
  --source examples/cocoglide/source/banana_28809.png \
  --target examples/cocoglide/target/banana_28809.png \
  --mask examples/cocoglide/mask/banana_28809.png \
  --output-dir outputs/poster_baseline
```

### 3. Bundled SOTA examples

Flux example:

```bash
detective-sam-predict \
  --checkpoint detective_sam_sota \
  --source examples/flux_test/source/548.png \
  --target examples/flux_test/target/548.png \
  --mask examples/flux_test/mask/548.png \
  --output-dir outputs/poster_flux
```

Qwen example:

```bash
detective-sam-predict \
  --checkpoint detective_sam_sota \
  --source examples/qwen_test/source/166.png \
  --target examples/qwen_test/target/166.png \
  --mask examples/qwen_test/mask/166.png \
  --output-dir outputs/poster_qwen
```

### 4. Bundled CocoGlide subset sweep

Use this to evaluate the bundled banana and train CocoGlide demo pairs.

```bash
detective-sam-evaluate \
  --checkpoint detective_sam \
  --dataset-root examples/cocoglide \
  --output-dir outputs/poster_eval_cocoglide \
  --num-visualizations 2
```

## Outputs

Each `predict` run writes a compact set of visual artifacts plus a JSON summary:

- `<name>_comparison.png`
- `<name>_probability.png`
- `<name>_pred_mask.png`
- `<name>_pred_overlay.png`
- `<name>_summary.json`

If a ground-truth mask is provided, the run also saves:

- `<name>_gt_mask.png`
- `<name>_gt_overlay.png`

The `evaluate` command writes `summary.json` plus a few visualization examples under `visualizations/`.

## Notes

- The runtime selects `cuda` automatically when available and otherwise runs on CPU.
- The two aliases read packaged YAMLs and use weights from the portfolio’s `.cache/detective_sam/` directory. Custom checkpoints can provide adjacent YAML sidecars.
- The GitHub repo does not bundle `.pth` or `.pt` weight files; download them from the Hugging Face repo before running inference.
- This repo does not include training code or training-only dependencies.

## License

This project is released under the [MIT License](LICENSE).
