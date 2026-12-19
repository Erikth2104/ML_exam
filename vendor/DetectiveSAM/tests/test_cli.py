"""Offline contracts between the vendored library and its CLI."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import numpy as np
import pytest
from detectivesam_inference import DetectiveSAMRunner, PredictionResult, evaluate
from detectivesam_inference.cli import evaluate as evaluate_cli
from detectivesam_inference.cli import predict as predict_cli
from PIL import Image


@pytest.fixture
def runner(tmp_path):
    for role in ("source", "target"):
        folder = tmp_path / role
        folder.mkdir()
        for name in ("a", "b"):
            Image.new("RGB", (16, 16)).save(folder / f"{name}.png")

    def predict_sample(_sample, threshold):
        probability = np.full((16, 16), 0.5, dtype=np.float32)
        return PredictionResult(probability, (probability > threshold).astype("uint8"))

    model = create_autospec(DetectiveSAMRunner, instance=True)
    model.config = SimpleNamespace(
        img_size=16, perturbation_type="none", perturbation_intensity=0.0
    )
    model.checkpoint_path = tmp_path / "demo.pth"
    model.predict_sample.side_effect = predict_sample
    return model


def test_optional_masks_and_limit(runner, tmp_path):
    with pytest.raises(ValueError, match="Missing ground truth"):
        evaluate(runner, tmp_path)
    result = evaluate(runner, tmp_path, require_masks=False, max_samples=1)
    assert result.per_image == [{"name": "a", "iou": None, "f1": None}]
    assert result.summary()["num_samples_with_gt"] == 0
    assert not (tmp_path / "summary.json").exists()


def test_cli_evaluation_matches_library(runner, tmp_path):
    out = tmp_path / "report"
    args = [
        "evaluate",
        "--dataset-root",
        str(tmp_path),
        "--output-dir",
        str(out),
        "--num-visualizations",
        "1",
        "--threshold",
        "0.4",
    ]
    with (
        patch.object(sys, "argv", args),
        patch("detectivesam_inference.cli.evaluate.DetectiveSAMRunner", return_value=runner),
        patch("detectivesam_inference.cli.evaluate.save_prediction_outputs") as save,
    ):
        evaluate_cli.main()
    save.assert_called_once()
    assert save.call_args.kwargs["name"] == "a"
    assert save.call_args.kwargs["pred_mask"].all()
    payload = json.loads((out / "summary.json").read_text())
    result = evaluate(runner, tmp_path, require_masks=False, threshold=0.4)
    assert payload["summary"] == result.summary()
    assert payload["samples"] == result.per_image


def test_cli_prediction_uses_target_as_source(runner, tmp_path):
    out = tmp_path / "prediction"
    args = ["predict", "--target", str(tmp_path / "target/a.png"), "--output-dir", str(out)]
    with (
        patch.object(sys, "argv", args),
        patch("detectivesam_inference.cli.predict.DetectiveSAMRunner", return_value=runner),
    ):
        predict_cli.main()
    payload = json.loads((out / "a_summary.json").read_text())
    assert payload["reference_mode"] == "target_as_source"
    assert payload["metrics"] == {"iou": None, "f1": None}
