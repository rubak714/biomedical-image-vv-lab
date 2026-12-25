"""Simulate a microscope lamp that gets weaker from image to image."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import numpy as np

from vvlab import unet
from vvlab.degrade import signal_range
from vvlab.drift import BASELINE, ewma_warning
from vvlab.metrics import GOOD_F1, score

STRENGTHS = np.geomspace(1, 0.03, 16)
LENGTH = 80


def measure_ageing(items: list) -> dict[tuple, list]:
    """For each camera format: brightness and F1 of every image at 16 lamp strengths."""
    model = unet.load_model(str(unet.DEFAULT_MODEL))
    groups: dict[tuple, list] = {}
    for number, (_, image, truth) in enumerate(items):
        rng = np.random.default_rng(number)
        line = []
        for strength in STRENGTHS:
            dim = image * strength + rng.normal(0, 1.0, image.shape) * (strength < 1)
            dim = np.clip(np.rint(dim), 0, 255).astype(np.uint8)
            found = unet.to_labels(unet.predict(dim, model))
            line.append((np.log(signal_range(dim)), score(truth, found)["f1"]))
        groups.setdefault(image.shape, []).append(line)
    # Fewer than five images are too few to act as one microscope.
    return {k: np.array(v) for k, v in groups.items() if len(v) >= 5}


def simulate(groups: dict, limit: float, runs: int = 400, seed: int = 11) -> dict:
    """Many runs of 80 images. The lamp is stable for 20 images and then fades, or never fades."""
    rng = np.random.default_rng(seed)
    first, false, lead, failing = 0, 0, [], 0
    kinds = list(groups.values())
    for run in range(runs):
        images = kinds[run % len(kinds)]
        order = rng.integers(0, len(images), LENGTH)
        false += ewma_warning(images[order, 0, 0], limit) is not None
        end = rng.integers(8, 16)  # how weak the lamp is at the end
        step = np.concatenate([np.zeros(BASELINE), np.linspace(0, end, LENGTH - BASELINE)])
        step = np.rint(step).astype(int)
        warned = ewma_warning(images[order, step, 0], limit)
        # Failures caused by the lamp only: the same image must have been fine at full light.
        bad = (images[order, step, 1] < GOOD_F1) & (images[order, 0, 1] >= GOOD_F1)
        if bad.any():
            failing += 1
            start = int(np.argmax(bad))
            if warned is not None and warned < start:
                first += 1
                lead.append(start - warned)
    return {
        "runs": runs,
        "runs_with_failure": failing,
        "warned_first": round(first / max(failing, 1), 4),
        "false_alarm": round(false / runs, 4),
        "median_images_of_notice": float(np.median(lead)) if lead else 0.0,
    }
