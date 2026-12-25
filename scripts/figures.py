"""Draw the figures from the stored results. Plain SVG, no drawing library."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json
from html import escape

import cv2
import numpy as np
from skimage.segmentation import find_boundaries

from vvlab.data import ROOT, load_test
from vvlab.degrade import FAULTS, degrade
from vvlab.pipeline import analyse

OUT = ROOT / "docs" / "assets"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
LINES = {
    "watershed": ("Otsu and watershed", "#257de0"),
    "unet_clean": ("U-Net, trained on clean images", "#f47230"),
    "unet_robust": ("U-Net, trained on spoiled images", "#00b894"),
}


def text(x, y, words, size=13, color=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(words))}</text>')  # fmt: skip


def save(name, width, height, title, body):
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif"><title>{escape(title)}</title>'
        f'<rect width="{width}" height="{height}" rx="12" fill="#ffffff"/>\n' + "\n".join(body)
        + "\n</svg>\n"
    )  # fmt: skip


def robustness(out):
    body = [text(30, 36, "How much damage can each method take?", 19, weight=600),
            text(30, 58, "Mean object F1 on 50 test images. Left: untouched. Right: worst level.",
                 13, SOFT)]  # fmt: skip
    x = 30
    for name, color in LINES.values():
        body.append(f'<line x1="{x}" x2="{x + 22}" y1="80" y2="80" stroke="{color}" '
                    'stroke-width="3" stroke-linecap="round"/>')  # fmt: skip
        body.append(text(x + 30, 84, name))
        x += 52 + 7 * len(name)
    w, h = 190, 130
    for i, (fault, (title, *_)) in enumerate(FAULTS.items()):
        left, top = 55 + (i % 4) * 230, 135 + (i // 4) * 205
        body.append(text(left, top - 14, title, 14, weight=600))
        for mark in (0, 0.5, 1):
            y = top + h * (1 - mark)
            body.append(f'<line x1="{left}" x2="{left + w}" y1="{y}" y2="{y}" stroke="{GRID}"/>')
            if i % 4 == 0:
                body.append(text(left - 8, y + 4, f"{mark:g}", 11, SOFT, "end"))
        for level in range(5):
            body.append(text(left + w * level / 4, top + h + 17, level, 11, SOFT, "middle"))
        for m, (_, color) in LINES.items():
            points = [(left + w * k / 4, top + h * (1 - v))
                      for k, v in enumerate(out["methods"][m]["f1"][fault])]  # fmt: skip
            path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
            body.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                        'stroke-width="2.2" stroke-linejoin="round"/>')  # fmt: skip
            a, b = points[-1]
            body.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{color}" '
                        'stroke="#fff" stroke-width="2"/>')  # fmt: skip
    save("robustness.svg", 960, 510, "F1 against damage level for eight faults", body)


def gate(out):
    g = out["gate"]
    body = [text(30, 36, "Which wrong results does the gate stop?", 19, weight=600),
            text(30, 58, f"{g['failed']} failed results from {g['results']} images, by fault. "
                 "Four damage levels each.", 13, SOFT)]  # fmt: skip
    for x, color, name in ((30, "#00b894", "stopped"), (120, "#ec4647", "slipped through")):
        body.append(f'<rect x="{x}" y="74" width="12" height="12" rx="3" fill="{color}"/>')
        body.append(text(x + 18, 85, name))
    rows = sorted(FAULTS, key=lambda f: -g["faults"][f]["failed"])
    scale = 520 / max(g["faults"][f]["failed"] for f in rows)
    for i, f in enumerate(rows):
        d, y = g["faults"][f], 108 + i * 34
        body.append(text(190, y + 15, FAULTS[f][0], 13, INK, "end"))
        a, b = d["caught"] * scale, (d["failed"] - d["caught"]) * scale
        if a:
            body.append(
                f'<rect x="200" y="{y}" width="{a:.1f}" height="20" rx="3" fill="#00b894"/>'
            )
        if b:
            body.append(f'<rect x="{200 + a + 2 * (a > 0):.1f}" y="{y}" width="{b:.1f}" height="20" '
                        'rx="3" fill="#ec4647"/>')  # fmt: skip
        body.append(text(212 + a + b, y + 15, f"{d['caught']} of {d['failed']}", 13))
    save("gate.svg", 860, 108 + 34 * len(rows) + 14, "Failed results stopped by the gate", body)


def outline(image, labels, color):
    low, high = np.percentile(image, (1, 99.8))
    gray = np.clip((image.astype(float) - low) / max(high - low, 1) * 255, 0, 255).astype(np.uint8)
    big = cv2.cvtColor(cv2.resize(gray, None, fx=2, fy=2), cv2.COLOR_GRAY2BGR)
    lab = cv2.resize(labels.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    big[find_boundaries(lab.astype(int), mode="inner")] = color
    return big


def examples():
    """One real test image: untouched, blurred, and in weak light, with what was found."""
    name, image, truth = next(
        x for x in load_test() if x[1].shape == (256, 256) and x[2].max() > 25
    )
    tiles, notes = [outline(image, truth, (0, 200, 255))], ["Human annotation"]
    for fault, level, words in (("clean", 0, "Untouched"), ("defocus", 3, "Out of focus, level 3"),
                                ("few_photons", 4, "Too few photons, level 4")):  # fmt: skip
        spoiled = degrade(image, fault, level, 1)
        r = analyse(spoiled, name)
        go = r.record["decision"] == "RELEASE"
        tiles.append(outline(spoiled, r.labels, (148, 184, 0) if go else (71, 70, 236)))
        notes.append(f"{words}: {'released' if go else 'stopped'}")
    row = np.full((512 + 44, 4 * 512 + 3 * 12, 3), 255, np.uint8)
    for i, (tile, note) in enumerate(zip(tiles, notes, strict=True)):
        row[44:, i * 524 : i * 524 + 512] = tile
        cv2.putText(row, note, (i * 524 + 4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2,
                    cv2.LINE_AA)  # fmt: skip
    cv2.imwrite(str(OUT / "examples.png"), row)


if __name__ == "__main__":
    results = json.loads((ROOT / "results" / "results.json").read_text())
    robustness(results)
    gate(results)
    examples()
