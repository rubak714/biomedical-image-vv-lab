"""The quality gate: decide whether a result may leave, without knowing the truth.

In daily use there is no annotation to compare with. The gate looks for signs of
trouble instead: in the image, in how sure the network is, and in how much a second
and completely different method disagrees.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import regionprops_table

from vvlab.degrade import signal_range
from vvlab.metrics import score

GATE_FILE = Path(__file__).resolve().parents[2] / "models" / "gate.npz"

# name: what a person reads when this sign is the reason for a stop
SIGNS = {
    "noise": "the image is grainy",
    "sharpness": "the edges are not as sharp as usual",
    "log_range": "the brightness range is unusual",
    "saturated": "bright areas are clipped at the camera maximum",
    "uneven": "the background is brighter on one side",
    "unsure": "the network is unsure about many pixels",
    "disagree": "the second method finds different nuclei",
    "area_disagree": "the second method finds a different stained area",
    "log_count": "the number of nuclei is unusual",
    "rough": "the outlines are ragged",
    "log_area": "the nuclei have an unusual size",
    "area_spread": "the nuclei differ a lot in size",
    "roundness": "the shapes have dents, as if nuclei were joined",
    "worst_roundness": "some shapes have deep dents, as if nuclei were joined",
    "sure": "the network is not sure about the nuclei",
    "worst_sure": "the network is not sure about some nuclei",
    "sure_inside": "the network sees more border than nucleus",
    "worst_contrast": "some nuclei hardly stand out from the background",
    "contrast_spread": "the nuclei differ a lot in brightness",
}
# The same sign can be too low instead of too high, and that means something else.
TOO_LOW = {
    "noise": "the image is unusually smooth, as if out of focus",
    "log_range": "the image is dim",
    "log_count": "very few nuclei were found",
    "log_area": "the nuclei are unusually small",
}
IMAGE_SIGNS = ("noise", "sharpness", "log_range", "saturated", "uneven")


def object_signs(image: np.ndarray, p: np.ndarray, labels: np.ndarray, s: float) -> list[float]:
    """Look at each found nucleus: size, dents, certainty and contrast."""
    n = int(labels.max())
    if n == 0:
        return [0.0] * 9
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n + 1)[1:].astype(float)
    sure = np.bincount(flat, 1 - p[0].ravel(), minlength=n + 1)[1:] / area
    inside = np.bincount(flat, p[1].ravel(), minlength=n + 1)[1:] / area
    shape = regionprops_table(labels, image, properties=("solidity", "intensity_mean"))
    background = np.median(image[labels == 0]) if (labels == 0).any() else 0
    contrast = (shape["intensity_mean"] - background) / s
    solid = shape["solidity"]
    return [np.log(np.median(area)), np.log(area).std(), solid.mean(), np.percentile(solid, 10),
            sure.mean(), np.percentile(sure, 10), inside.mean(), np.percentile(contrast, 10),
            contrast.std()]  # fmt: skip


def signs(image: np.ndarray, p: np.ndarray, labels: np.ndarray, second: np.ndarray) -> dict:
    """Measure the 19 warning signs for one image and its result."""
    x = image.astype(np.float32)
    s = signal_range(image)
    fine = x - cv2.GaussianBlur(x, (0, 0), 1)
    soft = cv2.GaussianBlur(x, (0, 0), 1)
    slope = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 8
    h, w = x.shape
    tiles = [np.percentile(x[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4], 10)
             for i in range(4) for j in range(4)]  # fmt: skip
    found = labels > 0
    versus = score(second, labels)
    n = int(labels.max())
    edge = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    area = found.sum() / n if n else 0.0
    whole = {
        "noise": float(np.log(1.4826 * np.median(np.abs(fine)) / s + 0.002)),
        "sharpness": float(np.log(np.percentile(slope, 99) / s + 0.002)),
        "log_range": float(np.log(s)),
        "saturated": float((image == 255).mean()),
        "uneven": float(np.ptp(tiles) / s),
        "unsure": float((p.max(0) < 0.8).sum() / max(found.sum(), 100)),
        "disagree": 1 - versus["f1"],
        "area_disagree": 1 - versus["dice"],
        "log_count": float(np.log1p(n)),
        "rough": float(edge.sum() / n / np.sqrt(area)) if n else 0.0,
    }
    each = object_signs(image, p, labels, s)
    return whole | {k: float(v) for k, v in zip(list(SIGNS)[10:], each, strict=True)}


def limit_for(expected: np.ndarray, failed: np.ndarray, catch: float) -> float:
    """The lowest limit that still stops the wanted share of failed results."""
    ordered = np.sort(expected[failed])
    return float(ordered[int(np.ceil(catch * len(ordered))) - 1])


def expected_f1(gate: dict, rows: np.ndarray) -> np.ndarray:
    """Estimate the quality of a result from its warning signs.

    The estimate is the average of many small decision trees. Each tree asks questions
    such as "is noise above 0.1?" until it reaches an answer.
    """
    rows = np.atleast_2d(rows)
    total = np.zeros(len(rows))
    everyone = np.arange(len(rows))
    for root in gate["roots"]:
        at = np.full(len(rows), root)
        while (asking := gate["left"][at] >= 0).any():
            low = rows[everyone, gate["sign"][at]].astype(np.float32) <= gate["cut"][at]
            step = np.where(low, gate["left"][at], gate["right"][at])
            at = np.where(asking, step, at)
        total += gate["value"][at]
    return total / len(gate["roots"])


@functools.lru_cache(maxsize=2)
def load_gate(path: str = str(GATE_FILE)) -> dict:
    # allow_pickle stays off: a stored gate must never be able to run code.
    with np.load(path, allow_pickle=False) as stored:
        return {k: stored[k] for k in stored.files}


def decide(found: dict, gate: dict | None = None) -> dict:
    """Release or stop one result, with the strongest reasons first."""
    gate = gate or load_gate()
    row = np.array([found[n] for n in SIGNS])
    expected = float(expected_f1(gate, row)[0])
    stop = expected <= float(gate["limit"])
    why = []
    if stop:
        # Which sign hurts most? Replace each one by its typical value and look what improves.
        trial = np.tile(row, (len(row), 1))
        np.fill_diagonal(trial, gate["typical"])
        gain = expected_f1(gate, trial) - expected
        names = list(SIGNS)
        for i in np.argsort(-gain)[:2]:
            if gain[i] > 0:
                words = TOO_LOW if row[i] < gate["typical"][i] else {}
                why.append(words.get(names[i], SIGNS[names[i]]))
    return {"decision": "STOP" if stop else "RELEASE", "expected_f1": round(expected, 4),
            "limit": round(float(gate["limit"]), 4), "reasons": why}  # fmt: skip
