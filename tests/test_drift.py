"""The control chart must notice a slow slide and stay quiet when nothing moves."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import numpy as np
import pytest

from vvlab.drift import BASELINE, ewma_warning

NOISE = np.random.default_rng(4).normal(0, 1, 80)


@pytest.mark.req("REQ-12")
def test_slow_slide_is_noticed():
    slide = np.concatenate([np.zeros(BASELINE), np.linspace(0, 6, 60)])
    at = ewma_warning(NOISE - slide, 4)
    assert at is not None and BASELINE < at < 60


@pytest.mark.req("REQ-13")
def test_stable_values_stay_quiet():
    assert ewma_warning(NOISE, 4) is None


def test_a_perfectly_flat_baseline_does_not_divide_by_zero():
    assert ewma_warning(np.ones(40), 4) is None
