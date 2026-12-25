"""Inputs that are broken in a known way, with the reason code each one must get."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import numpy as np

_GOOD = np.arange(6400, dtype=np.uint8).reshape(80, 80)


def _with_nan():
    x = _GOOD.astype(np.float32)
    x[3, 3] = np.nan
    return x


def _with_infinity():
    x = _GOOD.astype(np.float64)
    x[5, 5] = np.inf
    return x


BROKEN_INPUTS = {
    "nothing at all": (lambda: None, "NOT_AN_IMAGE"),
    "a file name": (lambda: "cells.tif", "NOT_AN_IMAGE"),
    "colour photo": (lambda: np.dstack([_GOOD] * 3), "NOT_GRAY"),
    "single row": (lambda: _GOOD[0], "NOT_GRAY"),
    "NaN pixel": (_with_nan, "NOT_FINITE"),
    "infinite pixel": (_with_infinity, "NOT_FINITE"),
    "16-bit image": (lambda: _GOOD.astype(np.uint16) * 200, "WRONG_DEPTH"),
    "decimal image": (lambda: _GOOD / 255, "WRONG_DEPTH"),
    "true and false": (lambda: _GOOD > 100, "WRONG_DEPTH"),
    "thumbnail": (lambda: _GOOD[:20, :20], "TOO_SMALL"),
    "empty": (lambda: np.zeros((0, 0), np.uint8), "TOO_SMALL"),
    "giant": (lambda: np.zeros((64, 5000), np.uint8), "TOO_LARGE"),
    "shutter closed": (lambda: np.zeros((80, 80), np.uint8), "NO_SIGNAL"),
    "all white": (lambda: np.full((80, 80), 255, np.uint8), "NO_SIGNAL"),
}
