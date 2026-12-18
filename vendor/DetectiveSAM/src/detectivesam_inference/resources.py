"""Locations shared by the CLI, inference runtime and portfolio downloader."""

import sysconfig
from pathlib import Path

# Editable installs read templates in place. Wheel data installs under the
# environment prefix, while downloads belong to the caller's project.
_SHARE = Path("share/detectivesam-inference")
_VENDOR = Path(__file__).resolve().parents[2]
if (_VENDOR / "configs" / _SHARE).is_dir():
    REPO_ROOT = _VENDOR
    CONFIG_ROOT = _VENDOR / "configs" / _SHARE
    PROJECT_ROOT = _VENDOR.parents[1] if _VENDOR.parent.name == "vendor" else _VENDOR
else:
    REPO_ROOT = PROJECT_ROOT = Path.cwd()
    CONFIG_ROOT = Path(sysconfig.get_path("data")) / _SHARE

WEIGHTS_ROOT = PROJECT_ROOT / ".cache" / "detective_sam"
