"""Why is the area of drawn discs so wrong? Soften the edge step by step and watch.

python experiments/sharp_edges.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json

import cv2
import numpy as np

from vvlab.data import ROOT
from vvlab.phantom import draw_phantom
from vvlab.pipeline import analyse


def main():
    out = {}
    for blur in (0, 0.5, 1.0, 1.5, 2.0):
        errors, released, classic = [], 0, []
        for seed in range(20):
            image, truth = draw_phantom(seed)
            soft = cv2.GaussianBlur(image, (0, 0), blur) if blur else image
            r = analyse(soft)
            errors.append((r.labels > 0).sum() / (truth > 0).sum() - 1)
            classic.append((r.second > 0).sum() / (truth > 0).sum() - 1)
            released += r.record["decision"] == "RELEASE"
        out[str(blur)] = {"network_area_error": round(float(np.mean(errors)), 4),
                          "second_method_area_error": round(float(np.mean(classic)), 4),
                          "released": released, "images": 20}  # fmt: skip
    (ROOT / "results" / "sharp_edges.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
