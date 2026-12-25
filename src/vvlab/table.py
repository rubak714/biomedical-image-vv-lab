"""Read the stored study results back, one dictionary per line."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import csv
from pathlib import Path

import numpy as np

from vvlab.gate import SIGNS
from vvlab.metrics import GOOD_F1

RESULTS = Path(__file__).resolve().parents[2] / "results"
TEXT = ("image", "fault", "method")


def read(name: str) -> list[dict]:
    with open(RESULTS / f"{name}.csv", newline="") as f:
        return [
            {k: v if k in TEXT else float(v) for k, v in line.items() if v != ""}
            for line in csv.DictReader(f)
        ]


def pick(lines: list[dict], **want) -> list[dict]:
    return [x for x in lines if all(x[k] == v for k, v in want.items())]


def mean(lines: list[dict], key: str) -> float:
    return float(np.mean([x[key] for x in lines]))


def gate_rows(lines: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """The lines of the main method, their warning signs, and which of them failed."""
    mine = pick(lines, method="unet_robust")
    signs = np.array([[x[n] for n in SIGNS] for x in mine])
    return mine, signs, np.array([x["f1"] < GOOD_F1 for x in mine])
