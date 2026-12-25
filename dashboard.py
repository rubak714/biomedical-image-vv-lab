"""See an image, spoil it, and watch what the method and the gate do.

pip install -e ".[dashboard]"
streamlit run dashboard.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json

import cv2
import numpy as np
import streamlit as st

from vvlab import RESEARCH_LABEL
from vvlab.data import ROOT, load_test
from vvlab.degrade import FAULTS, degrade
from vvlab.metrics import score
from vvlab.pipeline import analyse

GREEN, RED, BLUE = (0, 184, 148), (236, 70, 71), (37, 125, 224)

st.set_page_config("Cell image verification lab", "🔬", layout="wide")
st.title("🔬 Can I trust this cell count?")
st.caption(RESEARCH_LABEL)


@st.cache_data
def images():
    return load_test()


def picture(image, layers=()):
    """Stretch the contrast for the eye and paint areas on top. The measurement is untouched."""
    low, high = np.percentile(image, (1, 99.8))
    gray = np.clip((image.astype(float) - low) / max(high - low, 1), 0, 1)
    rgb = np.repeat(gray[..., None], 3, 2) * 255
    for mask, color in layers:
        rgb[mask] = 0.45 * rgb[mask] + 0.55 * np.array(color)
    return cv2.resize(rgb.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


try_it, results_tab, risks_tab = st.tabs(["🧪 Try it", "📊 Results", "⚠️ Risks"])

with try_it:
    items = images()
    a, b, c = st.columns(3)
    number = a.selectbox("Test image", range(len(items)), format_func=lambda i: f"Image {i + 1}")
    fault = b.selectbox("Fault", list(FAULTS), format_func=lambda f: FAULTS[f][0], index=2)
    level = c.slider("Level of damage", 0, 4, 2)
    name, image, truth = items[number]
    spoiled = degrade(image, fault, level, seed=number * 100 + level)
    result = analyse(spoiled, name)
    record, true_score = result.record, score(truth, result.labels)

    if record["decision"] == "RELEASE":
        st.success(
            f"RELEASED: {record['count']} nuclei. Expected quality {record['expected_f1']:.2f}"
        )
    else:
        st.error(f"STOPPED, number withheld: {' and '.join(record['reasons'])}. "
                 f"Expected quality {record['expected_f1']:.2f}")  # fmt: skip

    left, middle, right = st.columns(3)
    left.image(picture(spoiled), caption="What the camera would deliver", width="stretch")
    middle.image(picture(spoiled, [(result.labels > 0, GREEN)]), caption="What the method found",
                 width="stretch")  # fmt: skip
    right.image(
        picture(spoiled, [((truth > 0) & (result.labels == 0), RED),
                          ((truth == 0) & (result.labels > 0), BLUE)]),
        caption="Errors: red was missed, blue is too much", width="stretch",
    )  # fmt: skip
    st.subheader("The truth, which daily use does not have")
    m = st.columns(5)
    m[0].metric("Object F1", f"{true_score['f1']:.2f}", help="1 is perfect, below 0.70 is failed")
    m[1].metric("Nuclei, annotated", true_score["count_true"])
    m[2].metric("Nuclei, found", true_score["count_found"])
    m[3].metric("Merged", true_score["merged"])
    m[4].metric("Split", true_score["split"])
    with st.expander("The record that is stored with this result"):
        st.json(record)

stored = json.loads((ROOT / "results" / "results.json").read_text())
with results_tab:
    st.dataframe(
        [{"": "✅" if r["passed"] else "❌", "Requirement": r["id"], "What is measured": r["text"],
          "Result": r["value"], "Limit": f"{r['op']} {r['limit']}"} for r in stored["requirements"]],
        hide_index=True, width="stretch",
    )  # fmt: skip
    st.image(str(ROOT / "docs" / "assets" / "robustness.svg"), width="stretch")
    st.image(str(ROOT / "docs" / "assets" / "gate.svg"), width="stretch")
with risks_tab:
    st.write("Severity x occurrence x detection. An exercise, not a risk file of a real product.")
    st.dataframe(
        [{"Risk": r["id"], "Failure mode": r["mode"], "Before": r["rpn_before"],
          "After": r["rpn_after"], "Control": r["control"],
          "Rated from": "measurement" if r["measured"] else "judgement"}
         for r in sorted(stored["risks"], key=lambda r: -r["rpn_after"])],
        hide_index=True, width="stretch",
    )  # fmt: skip
