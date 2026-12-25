"""Which nuclei does the network miss, and why is the count too low?

python experiments/missed_nuclei.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json

import numpy as np

from vvlab.data import ROOT, load_test
from vvlab.degrade import signal_range
from vvlab.metrics import overlap_table
from vvlab.unet import unet


def main():
    rows = []
    for _, image, truth in load_test():
        table = overlap_table(truth, unet(image)).astype(float)
        area, found = table[1:].sum(1), table[:, 1:].sum(0)
        shared = table[1:, 1:]
        iou = (shared / (area[:, None] + found[None] - shared)).max(1)
        dark = np.percentile(image, 1)
        for k, number in enumerate(np.unique(truth)[1:]):
            light = (image[truth == number].mean() - dark) / signal_range(image)
            rows.append(
                (iou[k] <= 0.5, table[k + 1, 0] / area[k] > 0.9, area[k] / np.median(area), light)
            )
    missed, unseen, size, light = np.array(rows, float).T
    missed, unseen = missed == 1, unseen == 1
    out = {
        "nuclei": len(rows), "missed": int(missed.sum()), "not_seen_at_all": int(unseen.sum()),
        "small_among_unseen": round(float((size[unseen] < 0.5).mean()), 3),
        "small_among_found": round(float((size[~missed] < 0.5).mean()), 3),
        "missed_by_brightness": {
            f"{low:.1f} to {high:.1f}": {
                "nuclei": int(here.sum()), "missed": round(float(missed[here].mean()), 3),
                "not_seen_at_all": round(float(unseen[here].mean()), 3)}
            for low, high in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 9))
            for here in [(light >= low) & (light < high)]
        },
    }  # fmt: skip
    (ROOT / "results" / "missed_nuclei.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
