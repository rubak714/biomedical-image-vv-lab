"""The numbers in the story must be the numbers in the files."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import json

from vvlab.data import ROOT

STORY = (ROOT / "docs" / "FOOTPRINTS.md").read_text()


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def test_requirements_in_the_story():
    for r in load("results")["requirements"]:
        value = r["value"]
        words = f"{value:.3f}" if r["id"] == "REQ-02" else f"{value:.1%}"
        if r["id"] in ("REQ-02", "REQ-04", "REQ-06", "REQ-07", "REQ-13"):
            line = next(x for x in STORY.splitlines() if x.startswith(f"| {r['id']}"))
            assert words in line, r["id"]


def test_the_price_of_safety():
    chapter = STORY.split("## ⚖️ The Price of Safety")[1].split("\n## ")[0].replace("*", "")
    for caught, price in load("tuning")["price"].items():
        assert f"{float(caught):.0%}" in chapter
        assert f"| {price['good_refused']:.0%} |" in chapter


def test_the_museum():
    first = load("tuning_first_gate")["versions"]["all ten signs"]
    assert f"{first['failures_caught']:.0%} of the failed results" in STORY
    assert f"{first['good_refused']:.0%} of the good ones" in STORY
    discs = load("sharp_edges")
    for step in discs.values():
        assert f"{step['network_area_error']:+.1%}" in STORY
    assert f"{-discs['0']['network_area_error']:.0%} too small" in STORY
    blur = load("tuning")["unknown_fault"]["defocus"]
    assert f"{blur['caught_unknown']:.0%} instead of {blur['caught_known']:.0%}" in STORY
