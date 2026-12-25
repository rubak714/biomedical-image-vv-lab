"""Drawn test images with a known truth.

A real microscope is checked with a calibration slide. A phantom is the software
version: I know the count and the area because the picture was drawn that way.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import numpy as np


def draw_phantom(
    seed: int = 0, side: int = 256, count: int = 12, radius: tuple[int, int] = (9, 16)
) -> tuple[np.ndarray, np.ndarray]:
    """Draw separate bright discs. Returns the image and the label mask."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:side, :side]
    labels = np.zeros((side, side), np.uint16)
    placed: list[tuple[float, float, float]] = []
    for _ in range(5000):
        if len(placed) == count:
            break
        r = float(rng.uniform(*radius))
        y, x = rng.uniform(r + 3, side - r - 3, 2)
        if all(np.hypot(y - b, x - a) > r + c + 6 for b, a, c in placed):
            placed.append((y, x, r))
            labels[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = len(placed)
    if len(placed) < count:
        raise ValueError(f"only {len(placed)} of {count} discs fit into {side} pixels")
    image = np.where(labels > 0, 180, 20).astype(np.uint8)
    return image, labels
