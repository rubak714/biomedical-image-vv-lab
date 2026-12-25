"""Failed experiment: does it help to look at every image five times?

The idea: a good result should survive a small change. So the image is also mirrored,
shrunk, enlarged and given to the other network. If the answers differ, distrust it.

    python experiments/second_looks.py measure     about 12 minutes on four cores
    python experiments/second_looks.py judge       uses the stored measurements
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from vvlab import table, unet
from vvlab.data import ROOT, download, load_folder, split_train
from vvlab.degrade import FAULTS, LEVELS, degrade
from vvlab.gate import limit_for
from vvlab.metrics import score

STORE = ROOT / "results" / "second_looks.npz"


def resized(image, model, factor):
    """Segment a smaller or larger copy and bring the answer back to the old size."""
    h, w = image.shape
    how = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    back = cv2.INTER_LINEAR if factor < 1 else cv2.INTER_AREA
    copy = cv2.resize(image, (int(w * factor), int(h * factor)), interpolation=how)
    p = unet.predict(copy, model)
    return unet.to_labels(np.stack([cv2.resize(c, (w, h), interpolation=back) for c in p]))


def one_image(job):
    number, _, image, _ = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    main, other = (
        unet.load_model(str(unet.MODEL_DIR / f"unet_{k}.pt")) for k in ("robust", "clean")
    )
    lines = []
    for fault, level in [("clean", 0)] + [(f, v) for f in FAULTS for v in LEVELS]:
        x = degrade(image, fault, level, seed=number * 100 + level)
        first = unet.to_labels(unet.predict(x, main))
        looks = [
            unet.to_labels(unet.predict(x[:, ::-1].copy(), main))[:, ::-1],
            resized(x, main, 0.75),
            resized(x, main, 1.3),
            unet.to_labels(unet.predict(x, other)),
        ]
        scores = [score(look, first) for look in looks]
        lines.append([s["f1"] for s in scores] + [s["dice"] for s in scores])
    return lines


def main():
    if sys.argv[1:] == ["measure"]:
        items = split_train(load_folder(download() / "train"))[1]
        with ProcessPoolExecutor(4) as pool:
            jobs = [(i, *item) for i, item in enumerate(items)]
            looks = [line for part in pool.map(one_image, jobs) for line in part]
        np.savez_compressed(STORE, looks=np.array(looks, np.float32))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from tune import CATCH, out_of_fold, report

    looks = np.load(STORE)["looks"]
    mine, rows, failed = table.gate_rows(table.read("tuning"))
    f1, groups = np.array([x["f1"] for x in mine]), np.array([x["image"] for x in mine])
    out = {}
    for name, x in {"19 signs": rows, "second looks only": looks,
                    "19 signs and second looks": np.hstack([rows, looks])}.items():  # fmt: skip
        expected = out_of_fold(x, f1, groups)
        out[name] = report(expected, failed, limit_for(expected, failed, CATCH))
    (ROOT / "results" / "second_looks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
