"""Detect edits in a photo or evaluate a prepared benchmark.

import detective_sam
from dataset import CocoGlide

result = detective_sam.detect("photo.jpg", threshold=0.5)
result.show()
scores = detective_sam.evaluate(CocoGlide())
print(scores.summary())
"""

import os

# Set before importing torch, including when Part B imports the prediction module.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .api import Detection, Evaluation, detect, detect_demo, evaluate
from .setup import auto_device, ensure_weights, load_detector

__all__ = [
    "Detection",
    "Evaluation",
    "auto_device",
    "detect",
    "detect_demo",
    "ensure_weights",
    "evaluate",
    "load_detector",
]
