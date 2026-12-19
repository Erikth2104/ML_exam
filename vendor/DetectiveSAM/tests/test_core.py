"""File-independent checks for the public inference and reporting contracts."""

import json
from unittest.mock import create_autospec, patch

import numpy as np
import pytest
import torch
from detectivesam_inference import (
    DetectiveSAMRunner,
    Evaluation,
    ImagePair,
    ImageScore,
    ModelSpec,
    PredictionResult,
    evaluate,
    parse_inference_config,
    resolve_model,
)
from detectivesam_inference.reporting import evaluation_json, write_evaluation
from hydra import version
from hydra.core.global_hydra import GlobalHydra
from PIL import Image


def test_explicit_model_resources_and_pure_parser(tmp_path):
    params = {"training_config": {"img_size": 32}, "model_config": {"prompt": 64}}
    config = parse_inference_config(params)
    assert config == parse_inference_config(params)
    assert (config.img_size, config.prompt_dim) == (32, 64)
    assert params == {"training_config": {"img_size": 32}, "model_config": {"prompt": 64}}
    yaml = tmp_path / "parameters.yaml"
    yaml.write_text("img_size: 32\nprompt_dim: 64\n")
    spec = ModelSpec(tmp_path / "model.pth", config, tmp_path / "sam.yaml", tmp_path / "base.pt")
    assert (
        resolve_model(
            spec.checkpoint,
            parameters=yaml,
            sam_config=spec.sam_config,
            sam_checkpoint=spec.sam_checkpoint,
        )
        == spec
    )


def test_failed_load_restores_hydra_and_cpu_rng(tmp_path):
    spec = ModelSpec(
        tmp_path / "model.pth",
        parse_inference_config({}),
        tmp_path / "config.yaml",
        tmp_path / "base.pt",
    )
    state = torch.random.get_rng_state()
    previous = GlobalHydra.instance().hydra
    previous_version = version.getbase()

    def fail(_spec):
        torch.rand(10)
        raise RuntimeError("failed loading weights")

    with (
        patch.object(DetectiveSAMRunner, "_load_model", side_effect=fail),
        pytest.raises(RuntimeError, match="failed loading"),
    ):
        DetectiveSAMRunner(spec, device="cpu")
    assert GlobalHydra.instance().hydra is previous
    assert version.getbase() == previous_version
    assert torch.equal(state, torch.random.get_rng_state())


def test_one_pass_in_memory_evaluation_never_reads_files():
    model = create_autospec(DetectiveSAMRunner, instance=True)
    model.config = parse_inference_config(
        {"img_size": 16, "perturbation_type": "gaussian_noise", "perturbation_intensity": 0.5}
    )
    model.predict_sample.return_value = PredictionResult(
        np.zeros((16, 16)), np.zeros((16, 16), dtype=np.uint8)
    )
    image = Image.new("RGB", (24, 32), "red")
    pair = ImagePair("a", image, mask=Image.new("L", image.size), dataset="test")

    def pairs():
        yield pair
        raise AssertionError("consumed past max_samples")

    state = torch.random.get_rng_state()
    with patch("PIL.Image.open", side_effect=AssertionError("Unexpected file access")):
        result = evaluate(model, pairs(), max_samples=1)
        assert result == evaluate(model, [pair])
        assert evaluate(model, pairs(), max_samples=0).per_image == []
    assert result.by_name == {"a": {"iou": 1.0, "f1": 1.0}}
    assert image.size == (24, 32)
    assert torch.equal(state, torch.random.get_rng_state())
    first, second = (call.args[0] for call in model.predict_sample.call_args_list)
    assert torch.equal(first.streams[0], second.streams[0])
    assert first.source_path is None and first.target_path is None


def test_immutable_scores_and_separate_export(tmp_path):
    result = Evaluation((ImageScore("a", 0.5, 0.6),))
    result.per_image[0]["iou"] = 0.0
    result.by_name["a"]["iou"] = 0.0
    assert result.summary()["mean_iou"] == 0.5
    path = tmp_path / "model.pth"
    text = evaluation_json(result, checkpoint=str(path), dataset_root=None, threshold=0.5)
    assert text == evaluation_json(result, checkpoint=str(path), dataset_root=None, threshold=0.5)
    assert not list(tmp_path.iterdir())
    write_evaluation(result, tmp_path, checkpoint=path, dataset_root=None, threshold=0.5)
    assert (tmp_path / "summary.json").read_text() == text
    assert json.loads(text)["samples"] == result.per_image
    with pytest.raises(ValueError, match="Duplicate"):
        _ = Evaluation(result.scores * 2).by_name
