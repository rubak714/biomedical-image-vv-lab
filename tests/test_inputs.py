"""Hand over broken files on purpose. None of them may get a number."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import numpy as np
import pytest
import tifffile

from vvlab.faults import BROKEN_INPUTS
from vvlab.inputs import InputRefused, check_image, read_image


@pytest.mark.req("REQ-01")
@pytest.mark.parametrize("name", BROKEN_INPUTS)
def test_broken_input_is_refused_with_the_right_code(name):
    make, code = BROKEN_INPUTS[name]
    with pytest.raises(InputRefused) as refused:
        check_image(make())
    assert refused.value.code == code


@pytest.mark.req("REQ-01")
def test_missing_and_damaged_files_are_refused(tmp_path):
    with pytest.raises(InputRefused, match="NO_FILE"):
        read_image(tmp_path / "nothing.tif")
    good = tmp_path / "good.tif"
    tifffile.imwrite(good, np.eye(80, dtype=np.uint8), compression="zlib")
    cut = tmp_path / "cut.tif"
    cut.write_bytes(good.read_bytes()[:150])
    with pytest.raises(InputRefused):
        read_image(cut)
    assert read_image(good).shape == (80, 80)


def test_a_usable_image_passes_unchanged():
    image = np.arange(6400, dtype=np.uint8).reshape(80, 80)
    assert check_image(image) is image
