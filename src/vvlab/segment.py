"""Three classical ways to find nuclei. The neural network lives in unet.py.

Every method takes an 8-bit gray image and returns a label mask: 0 is background,
1, 2, 3 ... are the nuclei.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

MIN_AREA = 20


def number_objects(mask: np.ndarray, min_area: int = MIN_AREA) -> np.ndarray:
    """Number the connected spots, fill their holes and drop specks."""
    labels, _ = ndi.label(ndi.binary_fill_holes(mask))
    return drop_small(labels, min_area)


def drop_small(labels: np.ndarray, min_area: int = MIN_AREA) -> np.ndarray:
    """Remove objects under min_area pixels and close the gaps in the numbering."""
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False
    new_number = np.where(keep, np.cumsum(keep), 0)
    return new_number[labels].astype(np.int32)


def _smooth(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), 1)


def otsu(image: np.ndarray) -> np.ndarray:
    """One brightness limit for the whole image. Simple and easy to explain."""
    _, mask = cv2.threshold(_smooth(image), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return number_objects(mask > 0)


def local_threshold(image: np.ndarray) -> np.ndarray:
    """A brightness limit that follows the neighbourhood, against uneven light."""
    x = _smooth(image).astype(np.float32)
    mean = cv2.GaussianBlur(x, (0, 0), 25)
    spread = np.sqrt(np.maximum(cv2.GaussianBlur(x * x, (0, 0), 25) - mean * mean, 0))
    # The second condition keeps empty background from being cut into random shapes.
    mask = (x > mean + 0.2 * spread) & (x > np.percentile(x, 20) + 0.1 * np.ptp(x))
    return number_objects(mask)


def otsu_watershed(image: np.ndarray) -> np.ndarray:
    """Otsu, then cut touching nuclei apart at their narrow waist."""
    mask = otsu(image) > 0
    if not mask.any():
        return np.zeros(image.shape, np.int32)
    depth = cv2.GaussianBlur(
        cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5), (0, 0), 1
    )
    # The seeds should be about one nucleus apart, and nuclei differ a lot between images.
    typical = float(np.median(ndi.maximum(depth, ndi.label(mask)[0], range(1, mask.max() + 1))))
    gap = max(3, int(round(typical)))
    peaks = peak_local_max(depth, min_distance=gap, labels=mask.astype(int), exclude_border=False)
    seeds = np.zeros(image.shape, np.int32)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return drop_small(watershed(-depth, seeds, mask=mask))


CLASSICAL = {"otsu": otsu, "local": local_threshold, "watershed": otsu_watershed}
