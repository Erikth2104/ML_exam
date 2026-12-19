"""Detective SAM inference. File exports are available separately in reporting."""

from .checkpoint import InferenceConfig, ModelSpec, parse_inference_config, resolve_model
from .dataset import ImagePair, PreparedSample
from .evaluation import Evaluation, ImageScore, ScoredPrediction, evaluate, iter_predictions
from .runtime import DetectiveSAMRunner, PredictionResult, predict_image

__all__ = [
    "DetectiveSAMRunner",
    "Evaluation",
    "ImagePair",
    "ImageScore",
    "InferenceConfig",
    "ModelSpec",
    "PredictionResult",
    "PreparedSample",
    "ScoredPrediction",
    "evaluate",
    "iter_predictions",
    "parse_inference_config",
    "predict_image",
    "resolve_model",
]
