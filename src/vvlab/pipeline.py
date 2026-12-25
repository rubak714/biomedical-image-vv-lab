"""From image to released or stopped result, with a record that can be traced back."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from vvlab import RESEARCH_LABEL, __version__, unet
from vvlab.gate import decide, signs
from vvlab.inputs import check_image
from vvlab.segment import otsu_watershed

RECORD_FIELDS = (
    "image_sha256", "model_sha256", "version", "method", "decision", "reasons", "label",
)  # fmt: skip


@dataclass
class Result:
    labels: np.ndarray
    second: np.ndarray
    record: dict


def analyse(image: np.ndarray, name: str = "image") -> Result:
    """Check, segment, get a second opinion, then release or stop.

    A stopped result keeps its picture for inspection, but its numbers are withheld.
    A number that is printed with a warning still gets copied without the warning.
    """
    start = time.perf_counter()
    check_image(image)
    model = str(unet.DEFAULT_MODEL)
    p = unet.predict(image, unet.load_model(model))
    labels = unet.to_labels(p)
    second = otsu_watershed(image)
    verdict = decide(signs(image, p, labels, second))
    released = verdict["decision"] == "RELEASE"
    areas = np.bincount(labels.ravel())[1:]
    record = {
        "image": name,
        "image_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
        "model_sha256": unet.model_hash(model),
        "version": __version__,
        "method": "unet_robust, checked by otsu_watershed",
        **verdict,
        "count": len(areas) if released else None,
        "median_area_px": float(np.median(areas)) if released and len(areas) else None,
        "seconds": round(time.perf_counter() - start, 3),
        "label": RESEARCH_LABEL,
    }
    return Result(labels, second, record)
