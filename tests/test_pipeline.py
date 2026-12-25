"""The whole way, on real test images: release, stop, record and command line."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import json

import numpy as np
import pytest
import tifffile

from vvlab import RESEARCH_LABEL
from vvlab.cli import main
from vvlab.data import TEST_DIR, load_test
from vvlab.degrade import degrade
from vvlab.gate import SIGNS, decide, limit_for, load_gate
from vvlab.pipeline import RECORD_FIELDS, analyse

ITEMS = load_test()


@pytest.mark.req("REQ-08")
def test_same_image_same_answer():
    first, second = analyse(ITEMS[0][1]), analyse(ITEMS[0][1])
    assert np.array_equal(first.labels, second.labels)
    assert first.record["expected_f1"] == second.record["expected_f1"]


@pytest.mark.req("REQ-09")
def test_one_image_takes_less_than_two_seconds():
    analyse(ITEMS[0][1])  # loads the model
    assert analyse(ITEMS[1][1]).record["seconds"] < 2


@pytest.mark.req("REQ-11")
def test_record_is_complete_and_can_be_stored():
    record = analyse(ITEMS[0][1], "one").record
    assert all(record[f] is not None for f in RECORD_FIELDS)
    assert record["label"] == RESEARCH_LABEL
    assert json.loads(json.dumps(record)) == record


@pytest.mark.req("REQ-11")
def test_one_changed_pixel_gives_another_image_hash():
    changed = ITEMS[0][1].copy()
    changed[0, 0] ^= 1
    a, b = analyse(ITEMS[0][1]).record, analyse(changed).record
    assert a["image_sha256"] != b["image_sha256"] and a["model_sha256"] == b["model_sha256"]


@pytest.mark.req("REQ-06")
def test_ruined_images_are_stopped_and_their_numbers_withheld():
    stopped = [analyse(degrade(x, "overexposed", 4, 1)).record for _, x, _ in ITEMS[:5]]
    for record in stopped:
        if record["decision"] == "STOP":
            assert record["count"] is None and record["median_area_px"] is None
            assert record["reasons"]
    assert sum(r["decision"] == "STOP" for r in stopped) >= 3


@pytest.mark.req("REQ-07")
def test_most_untouched_images_are_released():
    released = [analyse(x).record["decision"] == "RELEASE" for _, x, _ in ITEMS[:10]]
    assert sum(released) >= 7


@pytest.mark.req("REQ-06")
def test_one_tree_by_hand():
    # One question only: is the first sign (noise) at most 0.5? Yes is 0.9, no is 0.2.
    n = len(SIGNS)
    gate = {
        "roots": np.array([0]), "left": np.array([1, -1, -1]), "right": np.array([2, -1, -1]),
        "sign": np.array([0, 0, 0]), "cut": np.array([0.5, 0, 0]),
        "value": np.array([0.0, 0.9, 0.2]), "limit": 0.7, "typical": np.zeros(n),
    }  # fmt: skip
    calm, grainy = dict.fromkeys(SIGNS, 0.0), dict.fromkeys(SIGNS, 0.0) | {"noise": 3.0}
    assert decide(calm, gate)["decision"] == "RELEASE"
    stopped = decide(grainy, gate)
    assert stopped["decision"] == "STOP" and stopped["expected_f1"] == 0.2
    assert stopped["reasons"] == ["the image is grainy"]


def test_a_blurred_image_is_not_called_grainy():
    # Found on a screenshot: the stop was right, but the reason said the opposite.
    reasons = [analyse(degrade(x, "defocus", 4, 1)).record["reasons"] for _, x, _ in ITEMS[:10]]
    assert any(reasons)
    assert not any("grainy" in words for why in reasons for words in why)


@pytest.mark.req("REQ-06")
def test_limit_catches_at_least_the_wanted_share():
    expected = np.linspace(0, 1, 101)
    failed = expected < 0.7
    limit = limit_for(expected, failed, 0.9)
    assert (expected[failed] <= limit).mean() >= 0.9


def test_stored_gate_knows_all_its_signs():
    gate = load_gate()
    assert len(gate["typical"]) == len(SIGNS) == 19
    assert gate["sign"].max() < 19 and 0.4 < gate["limit"] < 0.95


def test_command_line(tmp_path, capsys):
    good = next((TEST_DIR / "images").glob("*.tif"))
    assert main(["analyse", str(good)]) in (0, 1)
    assert "image_sha256" in capsys.readouterr().out
    colour = tmp_path / "colour.tif"
    tifffile.imwrite(colour, np.zeros((80, 80, 3), np.uint8), photometric="rgb")
    assert main(["analyse", str(colour)]) == 2
    assert "NOT_GRAY" in capsys.readouterr().err
    assert main(["status"]) == 0
