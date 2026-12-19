"""Parts B and A: paired inference with an atomic cache of aligned probability maps."""

import csv
import io
import os
import time
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset.prepare import ROOT
from detectivesam_inference.dataset import (
    build_sample_seed,
    build_streams,
    prepare_sample,
)
from PIL import Image, ImageOps
from sam2.utils.transforms import SAM2Transforms
from torchvision.transforms.functional import to_tensor

from dataset import CocoGlide, MagicBrush

from .setup import auto_device, load_detector

OUT = ROOT / "outputs" / "part_b"
DATASETS = ("CocoGlide", "MagicBrush")
SETTINGS = ("clean", "jpeg75", "jpeg50", "resize", "blur", "noise")
CHECKPOINTS = ("detective_sam", "detective_sam_sota")
VIEWS = ("identity", "flip", "scale")
SIZE, INNER = 512, 384
BORDER = (SIZE - INNER) // 2
# Change this key if the pinned weights, view geometry, or post-processing changes.
AUTO_DEVICE = auto_device()
DEVICE = os.environ.get("PORTFOLIO_DEVICE", AUTO_DEVICE)
if DEVICE not in ("cpu", "mps", "cuda"):
    raise ValueError("PORTFOLIO_DEVICE must be cpu, mps, or cuda")
if DEVICE == "mps" and not torch.backends.mps.is_available():
    raise RuntimeError("PORTFOLIO_DEVICE=mps is unavailable")
if DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("PORTFOLIO_DEVICE=cuda is unavailable")
CACHE = OUT / f"maps-v1-a90e147-{DEVICE}"


@dataclass(frozen=True)
class Photo:
    dataset: str
    name: str
    split: str

    @property
    def coco_id(self) -> str:
        # CocoGlide uses object_id and MagicBrush uses id_turn.
        return self.name.rsplit("_", 1)[1 if self.dataset == "CocoGlide" else 0]

    def path(self, role: str) -> Path:
        return ROOT / "data" / self.dataset.lower() / role / f"{self.name}.png"

    def cache(self, setting: str, role: str) -> Path:
        return CACHE / self.dataset / setting / role / f"{self.name}.npz"


def splits() -> dict[tuple[str, str], list[Photo]]:
    """Recreate Part C's two sequential draws, then exclude those photos from tuning."""
    cocoglide = CocoGlide()
    magicbrush = MagicBrush(split="test")
    with (cocoglide.root / "manifest.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == "edited"]
    coco = sorted(r["name"] for r in rows)
    magic = [name for name in magicbrush.names if name.endswith("_1")]
    if (len(set(coco)), len(set(magic))) != (512, 535):
        raise ValueError("Prepare CocoGlide and the MagicBrush test set before running B.")
    rng = np.random.default_rng(0)
    groups = {}
    for dataset, names in zip(DATASETS, (coco, magic)):
        test = set(rng.choice(names, 200, replace=False).tolist())
        if dataset == "CocoGlide":
            val = {r["name"] for r in rows if r["split"] == "val"} - test
        else:
            val = set(
                np.random.default_rng(0)
                .choice(sorted(set(names) - test), 84, replace=False)
                .tolist()
            )
        assert not val & test and len(val) == 84 and len(test) == 200
        for split, selected in (("validation", val), ("test", test)):
            groups[dataset, split] = [Photo(dataset, n, split) for n in sorted(selected)]
    # Both benchmarks start with COCO photos. Keep the Part C test sets intact
    # and drop candidate validation photos used by EITHER test set.
    held_out = {p.coco_id for dataset in DATASETS for p in groups[dataset, "test"]}
    for dataset in DATASETS:
        key = dataset, "validation"
        groups[key] = [p for p in groups[key] if p.coco_id not in held_out]
    return groups


def jobs(groups):
    """Tune on clean edits only. Each test photo has six matched pairs of inputs."""
    for dataset in DATASETS:
        for photo in groups[dataset, "validation"]:
            yield photo, "clean", "target"
    for dataset in DATASETS:
        for photo in groups[dataset, "test"]:
            for setting in SETTINGS:
                yield photo, setting, "target"
                yield photo, setting, "source"


def postprocess(image: Image.Image, setting: str, name: str) -> Image.Image:
    """Same native-resolution interventions and paired noise as in Part C."""
    if setting == "clean":
        return image
    if setting in ("jpeg75", "jpeg50"):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(setting[-2:]))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if setting == "resize":
        half = (round(image.width / 2), round(image.height / 2))
        return image.resize(half, Image.Resampling.BICUBIC).resize(
            image.size, Image.Resampling.BICUBIC
        )
    if setting == "blur":
        return Image.fromarray(cv2.GaussianBlur(np.asarray(image), (0, 0), 1.0))
    if setting == "noise":
        pixels = np.asarray(image, dtype=np.float64)
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        noisy = pixels + rng.normal(0.0, 5.0, size=pixels.shape)
        return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))
    raise ValueError(setting)


def transform(image: Image.Image, view: str) -> Image.Image:
    if view == "identity":
        return image
    if view == "flip":
        return ImageOps.mirror(image)
    if view == "scale":
        small = image.resize((INNER, INNER), Image.Resampling.BICUBIC)
        return Image.fromarray(
            np.pad(
                np.asarray(small),
                ((BORDER, BORDER), (BORDER, BORDER), (0, 0)),
                mode="reflect",
            )
        )
    raise ValueError(view)


def align(prob: np.ndarray, view: str) -> np.ndarray:
    if view == "identity":
        return prob
    if view == "flip":
        return np.fliplr(prob)
    if view == "scale":
        cropped = prob[BORDER:-BORDER, BORDER:-BORDER]
        return cv2.resize(cropped, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    raise ValueError(view)


class SharedEncoder(torch.nn.Module):
    """Reuse features only for the exact same three tensor objects within one view."""

    def __init__(self, first, second):
        super().__init__()
        a, b = first.state_dict(), second.state_dict()
        if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in a):
            raise ValueError("The encoders differ. Reusing their features would be unsafe.")
        self.encoder = first
        self.features = {}

    def forward(self, x):
        if x not in self.features:
            self.features[x] = self.encoder(x)
        return self.features[x]


class Predictor:
    def __init__(self):
        warnings.filterwarnings(
            "ignore",
            message="`torch.jit.script` is not supported",
            category=FutureWarning,
        )
        self.runners = [load_detector(c, device=DEVICE) for c in CHECKPOINTS]
        a, b = self.runners
        self.config = a.config
        for key in (
            "img_size",
            "perturbation_type",
            "perturbation_intensity",
            "sam_config_file",
        ):
            assert getattr(a.config, key) == getattr(b.config, key)
        assert self.config.img_size == SIZE
        self.normalize = SAM2Transforms(resolution=SIZE, mask_threshold=0.0).transforms
        # Keep both projection layers, adapters and decoders independent.
        self.shared = SharedEncoder(a.model.encoder, b.model.encoder)
        for runner in self.runners:
            runner.model.set_submodule("encoder", self.shared, strict=True)

    @torch.inference_mode()
    def view(self, image: Image.Image, seed: int) -> list[np.ndarray]:
        streams = build_streams(
            image,
            self.config.perturbation_type,
            self.config.perturbation_intensity,
            seed,
        )
        x, *rest = [self.normalize(t).unsqueeze(0).to(DEVICE) for t in (to_tensor(image), *streams)]
        try:
            with self.runners[0].autocast_context():
                logits = [r.model(x, rest) for r in self.runners]
            return [torch.sigmoid(z).squeeze().float().cpu().numpy() for z in logits]
        finally:
            self.shared.features.clear()

    def predict(self, photo: Photo, setting: str, role: str) -> np.ndarray:
        path = photo.path(role)
        mask = photo.path("mask") if role == "target" else None
        config = self.config
        seed = build_sample_seed(
            photo.path("source"),
            path,
            mask,
            config.perturbation_type,
            config.perturbation_intensity,
        )
        with Image.open(path) as src:
            image = postprocess(src.convert("RGB"), setting, photo.name).resize(
                (SIZE, SIZE), Image.Resampling.BILINEAR
            )
        maps = np.empty((len(CHECKPOINTS), len(VIEWS), SIZE, SIZE), dtype=np.float32)
        for j, view in enumerate(VIEWS):
            for i, prob in enumerate(self.view(transform(image, view), seed)):
                maps[i, j] = align(prob, view)
        if not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
            raise ValueError(f"Invalid map for {path}, {setting}")
        return maps

    def check(self, photo: Photo) -> None:
        """Compare with unmodified single-checkpoint inference, including the seed."""
        config = self.config
        sample = prepare_sample(
            photo.path("source"),
            photo.path("target"),
            photo.path("mask"),
            SIZE,
            config.perturbation_type,
            config.perturbation_intensity,
        )
        got = self.predict(photo, "clean", "target")
        for i, checkpoint in enumerate(CHECKPOINTS):
            runner = load_detector(checkpoint, device=DEVICE)
            ref = runner.predict_sample(sample).probability
            np.testing.assert_allclose(got[i, 0], ref, rtol=1e-5, atol=1e-6)
            print(
                photo.dataset,
                checkpoint,
                "max error",
                abs(got[i, 0] - ref).max(),
                flush=True,
            )
            del runner


def infer(groups):
    work = list(jobs(groups))
    pending = [(p, s, r) for p, s, r in work if not p.cache(s, r).exists()]
    print(f"{len(work) - len(pending)}/{len(work)} cached, {DEVICE}", flush=True)
    if not pending:
        return
    predictor = Predictor()
    for dataset in DATASETS:
        predictor.check(groups[dataset, "validation"][0])
    start = time.perf_counter()
    for i, (photo, setting, role) in enumerate(pending, 1):
        dest = photo.cache(setting, role)
        dest.parent.mkdir(parents=True, exist_ok=True)
        before = time.perf_counter()
        maps = predictor.predict(photo, setting, role)
        seconds = time.perf_counter() - before
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, maps=maps, seconds=seconds, device=DEVICE)
        tmp.replace(dest)
        if i % 50 == 0 or i == 1 or i == len(pending):
            print(
                f"{i}/{len(pending)} new inputs, {time.perf_counter() - start:.1f}s elapsed",
                flush=True,
            )


if __name__ == "__main__":
    infer(splits())
