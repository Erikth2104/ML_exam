"""Paths for matched benchmark images and isolated copies for the official evaluator."""

import shutil
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


@dataclass(frozen=True)
class Item:
    name: str
    source: Path
    target: Path
    mask: Path | None
    # Masks of earlier edits to the same photo. The ground truth is their union with `mask`.
    earlier_masks: tuple[Path, ...] = ()


def load_pair(root: Path, name: str) -> tuple[Image.Image, Image.Image]:
    """Open the source and edited image at native resolution."""
    with (
        Image.open(root / "source" / f"{name}.png") as source,
        Image.open(root / "target" / f"{name}.png") as target,
    ):
        return source.convert("RGB"), target.convert("RGB")


def edited_items(root: Path, names: list[str]) -> list[Item]:
    return [
        Item(
            name,
            root / "source" / f"{name}.png",
            root / "target" / f"{name}.png",
            root / "mask" / f"{name}.png",
        )
        for name in names
    ]


def cumulative_items(root: Path, names: list[str]) -> list[Item]:
    """
    The edited images, scored against every edit made to the photo so far.
    :param root: the prepared MagicBrush directory
    :param names: image names ending in the turn number; turn k gets the masks of turns 1 to k-1 on top of its own
    """
    items = []
    for item in edited_items(root, names):
        photo, turn = item.name.rsplit("_", 1)
        earlier = tuple(
            root / "mask" / f"{photo}_{prior_turn}.png" for prior_turn in range(1, int(turn))
        )
        items.append(Item(item.name, item.source, item.target, item.mask, earlier))
    return items


def authentic_items(root: Path, names: list[str]) -> list[Item]:
    return [
        Item(name, root / "source" / f"{name}.png", root / "source" / f"{name}.png", None)
        for name in names
    ]


@contextmanager
def paired_copy(
    root: Path, names: list[str], change: Callable[[Image.Image], Image.Image] | None = None
) -> Generator[Path]:
    """Transform only the target. Keep the dataset directory name used by SAM's seed."""
    with TemporaryDirectory() as temp:
        copy = Path(temp) / root.name
        for role in ("source", "target", "mask"):
            (copy / role).mkdir(parents=True)
        for name in names:
            filename = f"{name}.png"
            if Path(filename).name != filename:
                raise ValueError(f"Expected an image stem, got {name!r}")
            for role in ("source", "mask"):
                shutil.copyfile(root / role / filename, copy / role / filename)
            with Image.open(root / "mask" / filename) as mask:
                size = mask.size
            with Image.open(root / "target" / filename) as original:
                image = original.convert("RGB")
            if image.size != size:
                raise ValueError(f"Image and mask sizes differ for {name}")
            if change is not None:
                image = change(image)
            if image.size != size:
                raise ValueError(f"Transform changed dimensions for {name}")
            image.save(copy / "target" / filename)
        yield copy
