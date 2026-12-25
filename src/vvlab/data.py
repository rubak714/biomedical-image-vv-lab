"""Where the images come from, and which image may be used for what."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data" / "test"
RAW_DIR = ROOT / "data" / "raw"
URL = "https://github.com/stardist/stardist/releases/download/0.1.0/dsb2018.zip"
SHA256 = "e44921950edce378063aa4457e625581ba35b4c2dbd9a07c19d48900129f386f"


def download(target: Path = RAW_DIR) -> Path:
    """Fetch the full image set once, and check that it is exactly the expected file."""
    folder = target / "dsb2018"
    if folder.exists():
        return folder
    with urllib.request.urlopen(URL, timeout=120) as reply:  # noqa: S310, fixed https address
        blob = reply.read()
    found = hashlib.sha256(blob).hexdigest()
    if found != SHA256:
        raise RuntimeError(f"the download has changed: expected {SHA256}, got {found}")
    target.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(blob)).extractall(target)
    return folder


def load_folder(folder: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Name, image and annotation for every image in a folder, in a fixed order."""
    return [
        (p.stem, tifffile.imread(p), tifffile.imread(folder / "masks" / p.name).astype(np.int32))
        for p in sorted((folder / "images").glob("*.tif"))
    ]


def load_test() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The 50 images that no method and no limit was tuned on."""
    return load_folder(TEST_DIR)


def split_train(items: list) -> tuple[list, list]:
    """Every sixth training image is kept aside to choose settings with."""
    tuning = items[::6]
    learning = [x for i, x in enumerate(items) if i % 6]
    return learning, tuning
