from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np
import torch
from hydra import initialize_config_dir, version
from hydra.core.global_hydra import GlobalHydra

from detectivesam_inference.checkpoint import ModelSpec, resolve_model
from detectivesam_inference.dataset import ImagePair, PreparedSample, prepare_pair, prepare_sample
from detectivesam_inference.resources import REPO_ROOT

if TYPE_CHECKING:
    from detectivesam_inference.models.forgerylocalizer import ForgeryLocalizer


@dataclass(frozen=True)
class PredictionResult:
    probability: np.ndarray
    pred_mask: np.ndarray


def get_repo_root() -> Path:
    return REPO_ROOT


def select_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_model_lock = RLock()


@contextmanager
def _sam_configuration(directory: Path):
    """Isolate SAM2's process-wide Hydra setup and restore the caller even on failure."""
    with _model_lock:
        previous = GlobalHydra.instance().hydra
        previous_version = version.getbase()
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=str(directory.resolve()), version_base=None):
                yield
        finally:
            GlobalHydra.instance().clear()
            if previous is not None:
                GlobalHydra.instance().initialize(previous)
            # Before Hydra's first use this can be its unspecified-version sentinel.
            version.VersionBase.instance().version_base = previous_version


class DetectiveSAMRunner:
    def __init__(
        self,
        checkpoint_path: str | Path | ModelSpec | None = None,
        device: str | None = None,
    ) -> None:
        spec = (
            checkpoint_path
            if isinstance(checkpoint_path, ModelSpec)
            else resolve_model(checkpoint_path)
        )
        self.checkpoint_path = spec.checkpoint
        self.device = select_device(device)
        self.config = spec.config
        with _sam_configuration(spec.sam_config.parent), torch.random.fork_rng(devices=[]):
            self.model = self._load_model(spec)

    def _load_model(self, spec: ModelSpec) -> ForgeryLocalizer:
        # SAM2 initializes Hydra on import, so import it only inside our scoped context.
        from detectivesam_inference.models.forgerylocalizer import ForgeryLocalizer

        model = ForgeryLocalizer(
            sam_config=spec.sam_config.name,
            sam_checkpoint=str(spec.sam_checkpoint),
            prompt_dim=self.config.prompt_dim,
            downscale=self.config.downscale,
            dropout_rate=self.config.dropout_rate,
            max_streams=self.config.max_streams,
            device=str(self.device),
        ).to(self.device)

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def autocast_context(self):
        if self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda")
        return nullcontext()

    def predict_sample(
        self,
        sample: PreparedSample,
        threshold: float = 0.5,
    ) -> PredictionResult:
        orig = sample.orig.unsqueeze(0).to(self.device)
        streams = [stream.unsqueeze(0).to(self.device) for stream in sample.streams]

        with torch.inference_mode(), self.autocast_context():
            logits = self.model(orig, streams)

        probability = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
        pred_mask = (probability > threshold).astype("uint8")
        return PredictionResult(probability=probability, pred_mask=pred_mask)


def predict_image(
    runner: DetectiveSAMRunner,
    target: str | Path | ImagePair,
    *,
    source: str | Path | None = None,
    mask: str | Path | None = None,
    threshold: float = 0.5,
) -> tuple[PreparedSample, PredictionResult]:
    """Prepare an image with the loaded checkpoint's settings and predict its mask."""
    config = runner.config
    if isinstance(target, ImagePair):
        if source is not None or mask is not None:
            raise ValueError("Supply the source and mask on the ImagePair")
        sample = prepare_pair(
            target, config.img_size, config.perturbation_type, config.perturbation_intensity
        )
    else:
        sample = prepare_sample(
            source_path=target if source is None else source,
            target_path=target,
            mask_path=mask,
            img_size=config.img_size,
            perturbation_type=config.perturbation_type,
            perturbation_intensity=config.perturbation_intensity,
        )
    return sample, runner.predict_sample(sample, threshold=threshold)
