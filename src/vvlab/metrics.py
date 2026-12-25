"""How right is a result? Compare predicted labels with the human annotation."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import numpy as np

GOOD_F1 = 0.70


def overlap_table(truth: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Count shared pixels for every pair of labels. Row and column 0 are background."""
    if truth.shape != found.shape:
        raise ValueError(f"shapes differ: {truth.shape} and {found.shape}")
    # Relabel to 0..n first. Annotations can skip numbers, and a gap must not count as a cell.
    t_ids, t = np.unique(truth, return_inverse=True)
    f_ids, f = np.unique(found, return_inverse=True)
    t, f = t.ravel() + (t_ids[0] != 0), f.ravel() + (f_ids[0] != 0)
    rows, cols = t.max() + 1, f.max() + 1
    return np.bincount(t * cols + f, minlength=rows * cols).reshape(rows, cols)


def score(truth: np.ndarray, found: np.ndarray, iou_limit: float = 0.5) -> dict[str, float]:
    """Object and area scores for one image.

    With an IoU limit of 0.5 or more, one object can match at most one other, so no
    extra matching step is needed.
    """
    if iou_limit < 0.5:
        raise ValueError("below 0.5 one cell could match two others")
    table = overlap_table(truth, found)
    inner = table[1:, 1:].astype(float)
    area_t = table[1:].sum(1).astype(float)
    area_f = table[:, 1:].sum(0).astype(float)
    n_t, n_f = len(area_t), len(area_f)
    union = area_t[:, None] + area_f[None, :] - inner
    iou = np.divide(inner, union, out=np.zeros_like(inner), where=union > 0)
    # Strictly above the limit: at exactly 0.5 two objects could tie.
    hits = int((iou > iou_limit).sum())
    f1 = 2 * hits / (n_t + n_f) if n_t + n_f else 1.0
    total = area_t.sum() + area_f.sum()
    dice = 2 * inner.sum() / total if total else 1.0
    # Merged: one found object swallows most of two or more real nuclei.
    # Split: most of one real nucleus is shared out over two or more found objects.
    inside_found = inner / area_t[:, None] > 0.5 if n_t and n_f else np.zeros((n_t, n_f), bool)
    inside_truth = inner / area_f[None, :] > 0.5 if n_t and n_f else np.zeros((n_t, n_f), bool)
    return {
        "f1": f1,
        "dice": float(dice),
        "count_true": n_t,
        "count_found": n_f,
        "count_error": abs(n_f - n_t) / max(n_t, 1),
        "missed": n_t - hits,
        "false": n_f - hits,
        "merged": int((inside_found.sum(0) > 1).sum()),
        "split": int((inside_truth.sum(1) > 1).sum()),
    }


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share. A share from 20 images is less sure than one from 2,000."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    centre = p + z * z / (2 * trials)
    spread = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    scale = 1 + z * z / trials
    return float(max(0, (centre - spread) / scale)), float(min(1, (centre + spread) / scale))
