# DetectiveSAM Checkpoints

This GitHub repo does not bundle the `.pth` checkpoint files.

The full runnable bundle is hosted on Hugging Face:

- https://huggingface.co/Gertlek/DetectiveSAM

From the portfolio root, run `uv run --locked python -c "import detective_sam; detective_sam.ensure_weights()"` to cache the weights in `.cache/detective_sam/checkpoints/`.

- `model_epoch22_batch999_score1.1114.pth`
- `detective_sam_sota.pth`

This directory holds the original YAML templates. The runner reads them directly for the released checkpoint aliases.
