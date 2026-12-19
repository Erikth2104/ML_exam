# Detective SAM Python API

## Notebook interface

The portfolio package selects a device, downloads missing released weights and caches up to two
runners by checkpoint and device. Call `clear_model_cache()` after replacing a file at the same path.

```python
import detective_sam as sam
from dataset import CocoGlide

result = sam.evaluate(CocoGlide(), max_samples=10)
print(result.summary())
```

`detect(image)` and `evaluate(dataset)` accept an explicit `device` and `checkpoint`.
Use `output_dir` on `evaluate` to request a JSON report. Without it, evaluation returns scores in memory.
The saved report uses a null dataset root for in-memory inputs.

## File-independent inputs

For images already loaded into memory, supply a PIL target, optional source and ground-truth mask.
Use a stable dataset identifier and image name. To reproduce a benchmark's noise, use the dataset
folder name and the shared filename stem of the source, target and mask.

```python
pair = sam.ImagePair(name="banana_28809", dataset="cocoglide",
                     target=edited_image, source=original_image, mask=mask_image)
prediction = sam.detect(pair)
scores = sam.evaluate([pair])
```

Evaluation consumes any iterable of pairs once, in order. Use a new iterator for each run.
A missing source defaults to the target. Scoring requires masks by default. Treat input images and
prediction arrays as caller-owned mutable objects. The library does not modify the inputs.

## Explicit resources and inference

The standalone `detectivesam_inference` package accepts a model specification without a downloader.
Use `resolve_model` for YAML files, or construct a `ModelSpec` with a configuration returned by
`parse_inference_config(mapping)`. Pass the same specification as `checkpoint` in the notebook interface
to bypass automatic downloads. Use trusted checkpoints only.

```python
from pathlib import Path
import detectivesam_inference as core

spec = core.resolve_model(
    Path("models/detector.pth"),
    parameters=Path("settings/detector.yaml"),
    sam_config=Path("settings/backbone.yaml"),
    sam_checkpoint=Path("models/backbone.pt"),
)
runner = core.DetectiveSAMRunner(spec, device="cpu")
result = core.evaluate(runner, [pair])
```

- `predict_image` returns a prepared sample and prediction. `iter_predictions` yields one scored
  prediction at a time, including masks and probability maps. Pass `require_masks=False` to
  retain unlabelled images with null scores.
- `evaluate` collects only immutable image scores. `per_image`, `by_name` and `summary()` produce
  independent views. `by_name` requires unique names and ground truth.
- `reporting.evaluation_json` converts scores and explicit metadata to text.
  `reporting.write_evaluation` writes `summary.json` and replaces any previous report there.

Configuration parsing, score calculation and JSON formatting depend only on their inputs.
Model loading reads files and temporarily configures Hydra. The loader restores the previous
Hydra context and CPU random state on exit. Inference uses the selected hardware and can vary
numerically between devices.
