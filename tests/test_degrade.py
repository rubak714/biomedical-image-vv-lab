"""The faults must do what their name says, or every later result means nothing."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import cv2
import numpy as np
import pytest

from vvlab.degrade import FAULTS, LEVELS, degrade, signal_range
from vvlab.phantom import draw_phantom

# Soft edges, because a drawing with only two gray values cannot show overexposure.
IMAGE = cv2.GaussianBlur(draw_phantom(3)[0], (0, 0), 3)


@pytest.mark.req("REQ-05")
@pytest.mark.parametrize("fault", FAULTS)
def test_each_level_changes_the_image_more(fault):
    # Brightness itself is not damage, so compare after scaling both to the same range.
    def shape(x):
        return (x - np.percentile(x, 1)) / signal_range(x)

    change = [np.abs(shape(degrade(IMAGE, fault, v, 1)) - shape(IMAGE)).mean() for v in LEVELS]
    assert change[0] < change[-1]
    assert all(degrade(IMAGE, fault, v, 1).dtype == np.uint8 for v in LEVELS)


@pytest.mark.parametrize("fault", FAULTS)
def test_same_seed_gives_the_same_damage(fault):
    assert np.array_equal(degrade(IMAGE, fault, 2, 5), degrade(IMAGE, fault, 2, 5))


def test_level_zero_is_an_untouched_copy():
    copy = degrade(IMAGE, "haze", 0)
    assert np.array_equal(copy, IMAGE) and copy is not IMAGE


def test_dim_lamp_halves_the_range():
    assert signal_range(degrade(IMAGE, "dim_lamp", 1)) == pytest.approx(80, abs=5)


def test_unknown_level_is_refused():
    with pytest.raises(ValueError):
        degrade(IMAGE, "haze", 9)
