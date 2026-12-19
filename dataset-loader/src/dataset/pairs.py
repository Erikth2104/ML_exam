"""Paths and native-resolution image pairs for benchmark experiments."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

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


def paired_images(
    root: Path, names: list[str], change: Callable[[Image.Image], Image.Image] | None = None
) -> Iterator[tuple[str, Image.Image, Image.Image, Image.Image]]:
    """Stream the selected native pairs with only the target transformed."""
    for name in names:
        filename = f"{name}.png"
        if Path(filename).name != filename:
            raise ValueError(f"Expected an image stem, got {name!r}")
        source, target = load_pair(root, name)
        with Image.open(root / "mask" / filename) as original:
            mask = original.copy()
        if target.size != mask.size:
            raise ValueError(f"Image and mask sizes differ for {name}")
        if change is not None:
            target = change(target)
        if target.size != mask.size:
            raise ValueError(f"Transform changed dimensions for {name}")
        yield name, source, target, mask
