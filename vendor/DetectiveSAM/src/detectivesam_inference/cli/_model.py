"""Common resource options for both command-line entry points."""

import argparse
from pathlib import Path

from detectivesam_inference import ModelSpec, resolve_model


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint", default="detective_sam", help="Checkpoint path or released alias."
    )
    parser.add_argument("--parameters", type=Path, help="Detective SAM parameter YAML.")
    parser.add_argument("--sam-config", type=Path, help="SAM2 model YAML.")
    parser.add_argument("--sam-checkpoint", type=Path, help="SAM2 backbone weights.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)


def model_spec(args: argparse.Namespace) -> ModelSpec:
    return resolve_model(
        args.checkpoint,
        parameters=args.parameters,
        sam_config=args.sam_config,
        sam_checkpoint=args.sam_checkpoint,
    )
