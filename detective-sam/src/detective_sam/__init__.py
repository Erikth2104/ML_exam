"""Detect edits in a photo or evaluate a prepared benchmark.

import detective_sam
from dataset import CocoGlide

result = detective_sam.detect("photo.jpg", threshold=0.5)
result.show()
scores = detective_sam.evaluate(CocoGlide())
print(scores.summary())
"""

from detectivesam_inference import Evaluation, ImagePair, ModelSpec, resolve_model
from detectivesam_inference.metrics import compute_f1, compute_iou
from detectivesam_inference.visualization import overlay_mask

from .api import Detection, clear_model_cache, detect, detect_demo, evaluate
from .setup import auto_device, ensure_weights, load_detector

__all__ = [
    "Detection",
    "Evaluation",
    "ImagePair",
    "ModelSpec",
    "auto_device",
    "clear_model_cache",
    "compute_f1",
    "compute_iou",
    "detect",
    "detect_demo",
    "ensure_weights",
    "evaluate",
    "load_detector",
    "overlay_mask",
    "resolve_model",
]
