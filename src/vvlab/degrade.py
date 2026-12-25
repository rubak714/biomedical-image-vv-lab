"""Eight ways to spoil an image on purpose, each in four levels.

These are simple models of real microscope problems, not recordings of them.
Strength is given relative to the signal range of each image, so that a dim image and
a bright image are spoiled equally hard.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

LEVELS = (1, 2, 3, 4)


def signal_range(image: np.ndarray) -> float:
    """Distance between the dark background and the bright cells, in gray values."""
    low, high = np.percentile(image, (1, 99.8))
    return max(float(high - low), 1.0)


def _camera_noise(x, s, rng, v):
    return x + rng.normal(0, v * s, x.shape)


def _few_photons(x, s, rng, v):
    # v is the number of photons that arrive for a full-range pixel. Fewer means grainier.
    low = np.percentile(x, 1)
    clean = np.clip((x - low) / s, 0, None)
    return low + rng.poisson(clean * v + 0.05 * v) / v * s


def _defocus(x, s, rng, v):
    size = 2 * v + 1
    yy, xx = np.mgrid[-v : v + 1, -v : v + 1]
    disc = (yy**2 + xx**2 <= v * v + 0.5).astype(np.float32)
    assert disc.shape == (size, size)
    return cv2.filter2D(x.astype(np.float32), -1, disc / disc.sum(), borderType=cv2.BORDER_REFLECT)


def _dim_lamp(x, s, rng, v):
    # The light goes down, but the camera keeps its own noise of about one gray value.
    return x * v + rng.normal(0, 1.0, x.shape)


def _uneven_light(x, s, rng, v):
    h, w = x.shape
    cy, cx = rng.choice([0, h - 1]), rng.choice([0, w - 1])
    yy, xx = np.mgrid[:h, :w]
    glow = np.exp(-((yy - cy) ** 2 / (0.6 * h) ** 2 + (xx - cx) ** 2 / (0.6 * w) ** 2))
    return x + v * s * glow


def _overexposed(x, s, rng, v):
    low = np.percentile(x, 1)
    return (x - low) / s * 255 * v + 20 * v


def _haze(x, s, rng, v):
    return x + v * cv2.GaussianBlur(x.astype(np.float32), (0, 0), 20)


def _debris(x, s, rng, v):
    canvas = np.zeros(x.shape, np.float32)
    h, w = x.shape
    for _ in range(v):
        start = rng.uniform((0, 0), (w, h))
        angle, length = rng.uniform(0, 2 * np.pi), rng.uniform(15, 60)
        bend = rng.uniform(-0.6, 0.6)
        steps = np.linspace(0, 1, 12)
        path = start + length * np.stack(
            [steps * np.cos(angle + bend * steps), steps * np.sin(angle + bend * steps)], 1
        )
        cv2.polylines(canvas, [path.astype(np.int32)], False, 1.0, int(rng.integers(2, 6)))
    return x + cv2.GaussianBlur(canvas, (0, 0), 1) * s


# name: (plain description, function, strength at level 1 to 4)
FAULTS: dict[str, tuple[str, Callable, tuple]] = {
    "camera_noise": ("Camera noise", _camera_noise, (0.05, 0.10, 0.20, 0.40)),
    "few_photons": ("Too few photons", _few_photons, (100, 30, 10, 4)),
    "defocus": ("Out of focus", _defocus, (1, 2, 4, 8)),
    "dim_lamp": ("Dim lamp", _dim_lamp, (0.50, 0.25, 0.12, 0.06)),
    "uneven_light": ("Uneven light", _uneven_light, (0.2, 0.5, 1.0, 2.0)),
    "overexposed": ("Overexposed", _overexposed, (1.5, 2.5, 5.0, 10.0)),
    "haze": ("Background haze", _haze, (0.3, 0.6, 1.2, 2.4)),
    "debris": ("Dust and fibres", _debris, (1, 3, 8, 20)),
}


def degrade(image: np.ndarray, fault: str, level: int, seed: int = 0) -> np.ndarray:
    """Return a spoiled copy as uint8. Level 0 gives an untouched copy."""
    if level == 0:
        return image.copy()
    _, function, strengths = FAULTS[fault]
    if level not in LEVELS:
        raise ValueError(f"level must be 0 to 4, got {level}")
    x = image.astype(np.float64)
    spoiled = function(x, signal_range(image), np.random.default_rng(seed), strengths[level - 1])
    return np.clip(np.rint(spoiled), 0, 255).astype(np.uint8)
