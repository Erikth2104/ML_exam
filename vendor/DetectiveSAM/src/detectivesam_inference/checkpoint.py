from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from detectivesam_inference.resources import CONFIG_ROOT, REPO_ROOT, WEIGHTS_ROOT

DEFAULT_CHECKPOINT = Path("checkpoints/model_epoch22_batch999_score1.1114.pth")
CHECKPOINT_ALIASES = {
    "detective_sam": DEFAULT_CHECKPOINT,
    "detective_sam_sota": Path("checkpoints/detective_sam_sota.pth"),
}


@dataclass(frozen=True)
class InferenceConfig:
    img_size: int
    prompt_dim: int
    downscale: int
    dropout_rate: float
    perturbation_type: str
    perturbation_intensity: float
    sam_config_file: str
    sam_checkpoint: str

    @property
    def max_streams(self) -> int:
        return count_perturbation_streams(self.perturbation_type)


@dataclass(frozen=True)
class ModelSpec:
    """Explicit inputs for loading a model, independent of the release directory layout."""

    checkpoint: Path
    config: InferenceConfig
    sam_config: Path
    sam_checkpoint: Path


def resolve_checkpoint_path(checkpoint_value: str | Path | None, repo_root: str | Path) -> Path:
    repo_root = Path(repo_root)
    if checkpoint_value is None:
        return WEIGHTS_ROOT / DEFAULT_CHECKPOINT

    checkpoint_str = str(checkpoint_value)
    if checkpoint_str in CHECKPOINT_ALIASES:
        return WEIGHTS_ROOT / CHECKPOINT_ALIASES[checkpoint_str]

    checkpoint_path = Path(checkpoint_value)
    if checkpoint_path.is_absolute():
        return checkpoint_path
    if checkpoint_path.exists():
        return checkpoint_path.resolve()

    repo_candidate = repo_root / checkpoint_path
    if repo_candidate.exists():
        return repo_candidate

    aliased_checkpoint = WEIGHTS_ROOT / "checkpoints" / f"{checkpoint_str}.pth"
    if aliased_checkpoint.exists():
        return aliased_checkpoint
    return repo_candidate


def resolve_repo_path(path_value: str | Path, repo_root: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path

    repo_root = Path(repo_root)
    direct = repo_root / path
    if direct.exists():
        return direct

    sam_config = CONFIG_ROOT / "sam2configs" / path.name
    if sam_config.exists():
        return sam_config
    return WEIGHTS_ROOT / path


def load_inference_config(
    checkpoint_path: str | Path, *, parameters: Path | None = None
) -> InferenceConfig:
    """Read explicit YAML or discover the release template or an adjacent sidecar."""
    path = parameters if parameters is not None else _params_path(Path(checkpoint_path))
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise TypeError(f"Checkpoint parameters must be a mapping: {path}")
    return parse_inference_config(loaded)


def parse_inference_config(params: Mapping[str, Any]) -> InferenceConfig:
    """Interpret a parameter mapping without looking up any files."""
    return InferenceConfig(
        img_size=int(_resolve_param(params, "img_size", section="training_config", default=512)),
        prompt_dim=int(
            _resolve_param(
                params,
                "prompt_dim",
                section="model_config",
                default=_resolve_param(params, "prompt", section="model_config", default=128),
            )
        ),
        downscale=int(_resolve_param(params, "downscale", section="model_config", default=16)),
        dropout_rate=float(
            _resolve_param(
                params,
                "dropout_rate",
                section="model_config",
                default=_resolve_param(params, "dropout", section="model_config", default=0.1),
            )
        ),
        perturbation_type=str(
            _resolve_param(params, "perturbation_type", section="data_config", default="none")
        ),
        perturbation_intensity=float(
            _resolve_param(params, "perturbation_intensity", section="data_config", default=0.0)
        ),
        sam_config_file=str(
            _resolve_param(
                params,
                "sam_config_file",
                section="sam_config",
                default="sam2.1_hiera_b+.yaml",
            )
        ),
        sam_checkpoint=str(
            _resolve_param(
                params,
                "sam_checkpoint",
                section="sam_config",
                default="sam2configs/sam2.1_hiera_base_plus.pt",
            )
        ),
    )


def count_perturbation_streams(perturbation_type: str) -> int:
    if perturbation_type == "none":
        return 0
    if "+" in perturbation_type:
        return len(perturbation_type.split("+"))
    if "/" in perturbation_type:
        return len(perturbation_type.split("/"))
    return 1


def _params_path(checkpoint_path: Path) -> Path:
    candidate_paths = [
        checkpoint_path.with_name(f"{checkpoint_path.stem}_params.yaml"),
        checkpoint_path.parent / "model_params.yaml",
    ]
    # Released checkpoints use the packaged templates. Custom checkpoints
    # retain upstream's adjacent sidecar lookup.
    if checkpoint_path in (WEIGHTS_ROOT / path for path in CHECKPOINT_ALIASES.values()):
        candidate_paths.insert(0, CONFIG_ROOT / "checkpoints" / candidate_paths[0].name)
    for candidate in candidate_paths:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find a params file for checkpoint {checkpoint_path}. "
        f"Checked: {', '.join(str(path) for path in candidate_paths)}"
    )


def _resolve_param(
    params: Mapping[str, Any],
    key: str,
    *,
    section: str,
    default: Any,
) -> Any:
    if key in params:
        return params[key]
    return params.get(section, {}).get(key, default)


def resolve_model(
    checkpoint: str | Path | None = None,
    *,
    parameters: Path | None = None,
    sam_config: Path | None = None,
    sam_checkpoint: Path | None = None,
) -> ModelSpec:
    """Resolve files once. Explicit paths take precedence over release conventions."""
    path = resolve_checkpoint_path(checkpoint, REPO_ROOT)
    config = load_inference_config(path, parameters=parameters)
    return ModelSpec(
        checkpoint=path.resolve(),
        config=config,
        sam_config=(sam_config or resolve_repo_path(config.sam_config_file, REPO_ROOT)).resolve(),
        sam_checkpoint=(
            sam_checkpoint or resolve_repo_path(config.sam_checkpoint, REPO_ROOT)
        ).resolve(),
    )
