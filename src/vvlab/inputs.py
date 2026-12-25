"""The front door: check a file or an array before anything else touches it."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

MIN_SIDE = 64
MAX_SIDE = 4096


class InputRefused(ValueError):
    """The input cannot be measured. `code` says why in one word."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def check_image(image: object) -> np.ndarray:
    """Return the image as 8-bit gray, or refuse it with a reason code.

    A 16-bit image is refused and not quietly squeezed into 8 bits, because that
    would change the brightness that every later step depends on.
    """
    if not isinstance(image, np.ndarray):
        raise InputRefused("NOT_AN_IMAGE", f"expected an array, got {type(image).__name__}")
    if image.ndim != 2:
        raise InputRefused("NOT_GRAY", f"expected 2 dimensions, got {image.ndim}")
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        raise InputRefused("NOT_FINITE", "the image holds NaN or infinite values")
    if image.dtype != np.uint8:
        raise InputRefused("WRONG_DEPTH", f"expected uint8, got {image.dtype}")
    if min(image.shape) < MIN_SIDE:
        raise InputRefused("TOO_SMALL", f"{image.shape} is under {MIN_SIDE} pixels")
    if max(image.shape) > MAX_SIDE:
        raise InputRefused("TOO_LARGE", f"{image.shape} is over {MAX_SIDE} pixels")
    if int(image.max()) == int(image.min()):
        raise InputRefused("NO_SIGNAL", "every pixel has the same value")
    return image


def read_image(path: str | Path) -> np.ndarray:
    """Read a TIFF file and check it."""
    try:
        image = tifffile.imread(path)
    except FileNotFoundError:
        raise InputRefused("NO_FILE", f"{path} does not exist") from None
    except Exception as error:  # a broken file can fail in many ways inside the reader
        raise InputRefused("UNREADABLE", f"{path}: {error}") from error
    return check_image(image)
