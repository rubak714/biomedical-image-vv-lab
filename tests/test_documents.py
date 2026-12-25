"""The documents must say the same as the measurements, and every requirement needs a test."""

# Tests written by Claude (AI). Idea and direction: Rubaiya.

import json
import re
import sys

import pytest

from vvlab.data import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import documents
import verify

STORED = json.loads((ROOT / "results" / "results.json").read_text())
WANTED = json.loads((ROOT / "requirements" / "requirements.json").read_text())["requirements"]


def test_every_requirement_has_a_test_and_every_test_a_real_requirement():
    assert set(verify.linked_tests()) == {r["id"] for r in WANTED}


def test_every_risk_named_by_a_requirement_exists():
    known = {m["id"] for m in json.loads((ROOT / "risk" / "fmea.json").read_text())["modes"]}
    assert {x for r in WANTED for x in r["risks"]} <= known


def test_limits_were_not_moved_after_the_measurement():
    assert [(r["id"], r["limit"]) for r in STORED["requirements"]] == [
        (r["id"], r["limit"]) for r in WANTED
    ]


@pytest.mark.parametrize(
    "name, write",
    [("RESULTS", documents.results), ("TRACEABILITY", documents.traceability),
     ("FMEA", documents.risks)],
)  # fmt: skip
def test_document_matches_the_stored_numbers(name, write):
    assert (ROOT / "docs" / f"{name}.md").read_text() == write(STORED)


def test_readme_matches_the_stored_numbers():
    page = (ROOT / "README.md").read_text()
    assert documents.summary(STORED) in page and documents.honest(STORED) in page


def test_links_in_the_documents_lead_somewhere():
    for page in [ROOT / "README.md", ROOT / "data" / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\(([^)#\s]+)", page.read_text()):
            if not target.startswith("http"):
                assert (page.parent / target).exists(), f"{page.name}: {target}"
