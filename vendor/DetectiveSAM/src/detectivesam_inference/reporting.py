"""Serialization and filesystem boundaries for the released evaluation format."""

from __future__ import annotations

import json
from pathlib import Path

from .evaluation import Evaluation


def evaluation_json(
    result: Evaluation, *, checkpoint: str, dataset_root: str | None, threshold: float
) -> str:
    """Serialize explicit metadata without consulting the filesystem."""
    return json.dumps(
        {
            "checkpoint": checkpoint,
            "dataset_root": dataset_root,
            "threshold": threshold,
            "summary": result.summary(),
            "samples": result.per_image,
        },
        indent=2,
    )


def write_evaluation(
    result: Evaluation,
    directory: str | Path,
    *,
    checkpoint: Path,
    dataset_root: Path | None,
    threshold: float,
) -> None:
    """Write a vendor-compatible report. In-memory streams have no filesystem root."""
    text = evaluation_json(
        result,
        checkpoint=str(checkpoint.resolve()),
        dataset_root=str(dataset_root.resolve()) if dataset_root is not None else None,
        threshold=threshold,
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(text, encoding="utf-8")
