"""Drawn discs with a known count and size, given to every method."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import cv2
import numpy as np
import pytest

from vvlab import unet
from vvlab.metrics import score
from vvlab.phantom import draw_phantom
from vvlab.segment import CLASSICAL, drop_small, otsu, otsu_watershed

METHODS = CLASSICAL | {"unet": unet.unet}


@pytest.mark.req("REQ-10")
@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("seed", range(3))
def test_every_disc_is_found(name, seed):
    image, truth = draw_phantom(seed)
    # A microscope has soft edges. What happens without them: experiments/sharp_edges.py
    image = cv2.GaussianBlur(image, (0, 0), 1)
    assert score(truth, METHODS[name](image))["f1"] == 1


def test_touching_discs_are_cut_apart():
    yy, xx = np.mgrid[:128, :128]
    image = np.full((128, 128), 20, np.uint8)
    for x in (48, 76):
        image[(yy - 64) ** 2 + (xx - x) ** 2 <= 16**2] = 180
    assert otsu(image).max() == 1
    assert otsu_watershed(image).max() == 2


def test_specks_are_dropped_and_numbers_stay_without_gaps():
    labels = np.zeros((20, 20), int)
    labels[0, 0] = 1
    labels[5:12, 5:12] = 2
    cleaned = drop_small(labels)
    assert set(np.unique(cleaned)) == {0, 1} and (cleaned == 1).sum() == 49


@pytest.mark.parametrize("shape", [(64, 64), (65, 97), (100, 260)])
def test_network_keeps_any_image_shape(shape):
    image = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    assert unet.unet(image).shape == shape
