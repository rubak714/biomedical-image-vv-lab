"""Check the ruler before measuring with it: small cases that can be counted by hand."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import numpy as np
import pytest

from vvlab.metrics import overlap_table, score, wilson


def boxes(*spans, side=40):
    out = np.zeros((side, side), np.int32)
    for i, (y0, y1, x0, x1) in enumerate(spans, 1):
        out[y0:y1, x0:x1] = i
    return out


TWO = boxes((0, 10, 0, 10), (20, 30, 20, 30))


@pytest.mark.req("REQ-02")
def test_perfect_result_scores_one():
    s = score(TWO, TWO)
    assert (s["f1"], s["dice"], s["missed"], s["false"]) == (1, 1, 0, 0)


@pytest.mark.req("REQ-02")
def test_one_missed_nucleus():
    s = score(TWO, boxes((0, 10, 0, 10)))
    assert s["f1"] == pytest.approx(2 / 3)
    assert (s["missed"], s["false"]) == (1, 0)


@pytest.mark.req("REQ-03")
def test_half_shifted_box_by_hand():
    # 100 pixels each, 50 shared: Dice 0.5, IoU 50/150, so no match.
    s = score(boxes((0, 10, 0, 10)), boxes((0, 10, 5, 15)))
    assert s["dice"] == pytest.approx(0.5)
    assert s["f1"] == 0


def test_merged_and_split_are_told_apart():
    pair = boxes((0, 10, 0, 10), (0, 10, 10, 20))
    whole = boxes((0, 10, 0, 20))
    assert score(pair, whole)["merged"] == 1 and score(pair, whole)["split"] == 0
    assert score(whole, pair)["split"] == 1 and score(whole, pair)["merged"] == 0


@pytest.mark.req("REQ-04")
def test_count_error_goes_up_for_too_many_and_too_few():
    assert score(TWO, boxes((0, 10, 0, 10)))["count_error"] == 0.5
    assert score(boxes((0, 10, 0, 10)), TWO)["count_error"] == 1.0


def test_gaps_in_the_numbering_do_not_create_cells():
    gaps = TWO * 50
    assert overlap_table(gaps, TWO).shape == (3, 3)
    assert score(gaps, TWO)["count_true"] == 2


def test_empty_results():
    nothing = np.zeros((40, 40), int)
    assert score(TWO, nothing)["f1"] == 0
    assert score(nothing, nothing)["f1"] == 1
    assert score(nothing, TWO)["count_error"] == 2


def test_label_mask_without_any_background():
    full = np.ones((40, 40), int)
    assert score(full, full)["f1"] == 1


def test_wrong_use_is_refused():
    with pytest.raises(ValueError):
        score(TWO, TWO[:20])
    with pytest.raises(ValueError):
        score(TWO, TWO, iou_limit=0.3)


def test_wilson_interval():
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.404, abs=0.001) and high == pytest.approx(0.596, abs=0.001)
    assert wilson(0, 0) == (0, 1)
    assert wilson(20, 20)[0] < 0.85  # 20 of 20 is not proof of 100%
