"""The quality gate: decide whether a result may leave, without knowing the truth.

In daily use there is no annotation to compare with. The gate looks for signs of
trouble instead: in the image, in how sure the network is, and in how much a second
and completely different method disagrees.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import functools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from vvlab.degrade import signal_range
from vvlab.metrics import score

GATE_FILE = Path(__file__).resolve().parents[2] / "models" / "gate.json"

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
}
IMAGE_SIGNS = ("noise", "sharpness", "log_range", "saturated", "uneven")


def signs(image: np.ndarray, p: np.ndarray, labels: np.ndarray, second: np.ndarray) -> dict:
    """Measure the ten warning signs for one image and its result."""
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
    return {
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


def fit(rows: np.ndarray, failed: np.ndarray, names: list[str], strength: float = 1.0) -> dict:
    """Logistic regression: one weight per sign, so every decision can be explained."""
    mean, spread = rows.mean(0), rows.std(0) + 1e-9
    z = (rows - mean) / spread
    y = np.where(failed, 1.0, -1.0)

    def cost(w):
        margin = y * (z @ w[:-1] + w[-1])
        pull = -y / (1 + np.exp(np.clip(margin, -500, 500)))
        value = np.logaddexp(0, -margin).sum() + strength * (w[:-1] ** 2).sum() / 2
        return value, np.append(z.T @ pull + strength * w[:-1], pull.sum())

    w = minimize(cost, np.zeros(len(names) + 1), jac=True, method="L-BFGS-B").x
    return {"names": names, "mean": mean.tolist(), "spread": spread.tolist(),
            "weights": w[:-1].tolist(), "bias": float(w[-1])}  # fmt: skip


def risk(gate: dict, rows: np.ndarray) -> np.ndarray:
    """Estimated chance, 0 to 1, that a result has failed."""
    z = (np.atleast_2d(rows) - gate["mean"]) / np.array(gate["spread"])
    return 1 / (1 + np.exp(-np.clip(z @ np.array(gate["weights"]) + gate["bias"], -500, 500)))


def limit_for(chance: np.ndarray, failed: np.ndarray, catch: float) -> float:
    """The highest limit that still stops the wanted share of failed results."""
    ordered = np.sort(chance[failed])
    return float(ordered[int(np.floor((1 - catch) * len(ordered)))])


@functools.lru_cache(maxsize=2)
def load_gate(path: str = str(GATE_FILE)) -> dict:
    return json.loads(Path(path).read_text())


def decide(found: dict, gate: dict | None = None) -> dict:
    """Release or stop one result, with the strongest reasons first."""
    gate = gate or load_gate()
    row = np.array([found[n] for n in gate["names"]])
    chance = float(risk(gate, row)[0])
    push = (row - gate["mean"]) / np.array(gate["spread"]) * np.array(gate["weights"])
    stop = chance >= gate["limit"]
    why = [SIGNS[gate["names"][i]] for i in np.argsort(-push)[:2] if push[i] > 0]
    return {"decision": "STOP" if stop else "RELEASE", "risk": round(chance, 4),
            "limit": gate["limit"], "reasons": why if stop else []}  # fmt: skip
