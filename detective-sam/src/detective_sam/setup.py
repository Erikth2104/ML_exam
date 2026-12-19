"""Shared model weights and device selection."""

from functools import cache
from pathlib import Path

import torch
from detectivesam_inference import DetectiveSAMRunner, ModelSpec
from detectivesam_inference.checkpoint import CHECKPOINT_ALIASES
from detectivesam_inference.resources import WEIGHTS_ROOT
from huggingface_hub import hf_hub_download

WEIGHTS_REPO = "Gertlek/DetectiveSAM"
WEIGHTS_REVISION = "a90e147e985ef8f532d3b38d9319e494275201a9"
WEIGHT_FILES = (
    *(path.as_posix() for path in CHECKPOINT_ALIASES.values()),
    "sam2configs/sam2.1_hiera_base_plus.pt",
)


@cache
def ensure_weights() -> None:
    """Download pinned weights once for both released checkpoints and SAM2."""
    for filename in WEIGHT_FILES:
        hf_hub_download(WEIGHTS_REPO, filename, revision=WEIGHTS_REVISION, local_dir=WEIGHTS_ROOT)


def auto_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_detector(
    checkpoint: str | Path | ModelSpec = "detective_sam", device: str | None = None
) -> DetectiveSAMRunner:
    """Build an independent runner for experiments that modify the model."""
    if isinstance(checkpoint, str) and checkpoint in CHECKPOINT_ALIASES:
        ensure_weights()
    return DetectiveSAMRunner(checkpoint_path=checkpoint, device=device or auto_device())
