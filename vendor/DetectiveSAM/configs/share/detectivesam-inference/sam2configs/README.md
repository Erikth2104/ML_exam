# SAM2 Weights

This public repo does not bundle the SAM2 Hiera Base Plus checkpoint.

The full runnable bundle is hosted on Hugging Face:

- https://huggingface.co/Gertlek/DetectiveSAM

The portfolio loader caches this checkpoint in `.cache/detective_sam/sam2configs/`.

- `sam2.1_hiera_base_plus.pt`

The runner loads the SAM2 YAML from this directory and the weights from the cache.
