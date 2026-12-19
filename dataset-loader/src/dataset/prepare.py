"""Download and prepare benchmark pairs without importing the inference stack."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

# Editable workspace installs share the checkout. Standalone wheels use the
# caller's working directory, never site-packages, for downloaded data.
_src = Path(__file__).resolve().parents[1]
ROOT = (
    _src.parent.parent
    if _src.name == "src" and (_src.parent.parent / "pyproject.toml").is_file()
    else Path.cwd()
)
DATA = ROOT / "data"
COCOGLIDE_REVISION = "275f045df7caa2544dd28de7fa86b044ab661bd0"
MAGICBRUSH_REVISION = "6c254560879df7851233ea0fd2ae2a62764d0ef2"


def _download_cocoglide(root: Path) -> None:
    import pyarrow.parquet as pq

    local = hf_hub_download(
        "nebula/CocoGlide",
        "data/glide-00000-of-00001.parquet",
        repo_type="dataset",
        revision=COCOGLIDE_REVISION,
    )
    for role in ("source", "target", "mask"):
        (root / role).mkdir(parents=True, exist_ok=True)
    for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            image = row["image"]
            if row["label"] == 0:
                name = Path(image["path"]).name.replace(" ", "_")
                (root / "source" / name).write_bytes(image["bytes"])
            else:
                # Only the mask filename retains the matching source category and ID.
                mask = row["mask"]
                stem = Path(mask["path"]).stem.removesuffix("_mask").replace(" ", "_")
                (root / "target" / f"{stem}.png").write_bytes(image["bytes"])
                (root / "mask" / f"{stem}.png").write_bytes(mask["bytes"])


def _download_magicbrush(root: Path) -> None:
    import pyarrow.parquet as pq

    columns = {"source": "source_img", "target": "target_img", "mask": "mask_img"}
    for role in columns:
        (root / role).mkdir(parents=True, exist_ok=True)
    for index in range(6):
        shard = f"data/test-{index:05d}-of-00006.parquet"
        local = hf_hub_download(
            "osunlp/MagicBrush",
            shard,
            repo_type="dataset",
            revision=MAGICBRUSH_REVISION,
        )
        for batch in pq.ParquetFile(local).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                name = f"{row['img_id']}_{row['turn_index']}"
                for role, column in columns.items():
                    (root / role / f"{name}.png").write_bytes(row[column]["bytes"])


def _write_manifest(root: Path, names: list[str]) -> None:
    """Restore the original experiment splits and annotations from the prepared manifest."""
    with Path(__file__).with_name("cocoglide_metadata.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [row["name"] for row in rows] != names:
        raise ValueError("CocoGlide image names do not match the experiment metadata")

    with (root / "manifest.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "group",
                "source_path",
                "detail",
                "name",
                "kind",
                "image_path",
                "mask_path",
                "edit_type",
                "mask_fraction",
                "size_bin",
                "split",
            ]
        )
        for kind in ("authentic", "edited"):
            for row in rows:
                name = row["name"]
                source = f"data/cocoglide/source/{name}.png"
                fields = [name.rsplit("_", 1)[1], source, row["detail"], name, kind]
                if kind == "edited":
                    fields.extend(
                        [
                            f"data/cocoglide/target/{name}.png",
                            f"data/cocoglide/mask/{name}.png",
                            row["edit_type"],
                            row["mask_fraction"],
                            row["size_bin"],
                        ]
                    )
                else:
                    fields.extend([source, "", "", "0.0", ""])
                writer.writerow([*fields, row["split"]])


def _names(root: Path, expected: int) -> list[str]:
    names = sorted(path.stem for path in (root / "target").glob("*.png"))
    if len(names) != expected:
        raise ValueError(f"expected {expected} images in {root}, found {len(names)}")
    for role in ("source", "mask"):
        if sorted(path.stem for path in (root / role).glob("*.png")) != names:
            raise ValueError(f"{role} files do not match the targets in {root}")
    return names


def _prepare(root: Path, expected: int, download) -> list[str]:
    # Publish only complete downloads so an interrupted run can retry.
    if root.exists():
        return _names(root, expected)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / root.name
        download(folder)
        names = _names(folder, expected)
        folder.rename(root)
    return names


def load_cocoglide() -> tuple[Path, list[str]]:
    # Folder name and original prepared stems determine the official noise seeds.
    root = DATA / "cocoglide"
    names = _prepare(root, 512, _download_cocoglide)
    if not (root / "manifest.csv").exists():
        _write_manifest(root, names)
    return root, names


def load_magicbrush(split: str = "test") -> tuple[Path, list[str]]:
    if split != "test":
        raise ValueError("Only the MagicBrush test split is supported")
    root = DATA / "magicbrush"
    return root, _prepare(root, 1053, _download_magicbrush)
