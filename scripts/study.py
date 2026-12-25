"""Run every method on every spoiled image and store one line per result.

python scripts/study.py tuning     choose settings with these images
python scripts/study.py test       only after the settings are frozen
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import cv2
import torch

from vvlab import unet
from vvlab.data import ROOT, download, load_folder, load_test, split_train
from vvlab.degrade import FAULTS, LEVELS, degrade
from vvlab.gate import signs
from vvlab.metrics import score
from vvlab.segment import CLASSICAL

KEEP = ("f1", "dice", "count_true", "count_found", "count_error", "merged", "split")


def one_image(job):
    """All 33 versions of one image: clean, and eight faults in four levels."""
    number, name, image, truth = job
    # One thread per process. Otherwise four processes fight over the same four cores.
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    lines = []
    for fault, level in [("clean", 0)] + [(f, v) for f in FAULTS for v in LEVELS]:
        spoiled = degrade(image, fault, level, seed=number * 100 + level)
        found = {n: f(spoiled) for n, f in CLASSICAL.items()}
        maps = {}
        for kind in ("clean", "robust"):
            path = str(unet.MODEL_DIR / f"unet_{kind}.pt")
            maps[kind] = unet.predict(spoiled, unet.load_model(path))
            found[f"unet_{kind}"] = unet.to_labels(maps[kind])
        for method, labels in found.items():
            s = score(truth, labels)
            line = {"image": name[:12], "fault": fault, "level": level, "method": method,
                    **{k: round(s[k], 5) for k in KEEP}}  # fmt: skip
            if method == "unet_robust":
                marks = signs(spoiled, maps["robust"], labels, found["watershed"])
                line |= {k: round(v, 6) for k, v in marks.items()}
            lines.append(line)
    return lines


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("images", choices=["tuning", "test"])
    ask.add_argument("--workers", type=int, default=4)
    a = ask.parse_args()
    if a.images == "test":
        items = load_test()
    else:
        items = split_train(load_folder(download() / "train"))[1]
    jobs = [(i, *item) for i, item in enumerate(items)]
    with ProcessPoolExecutor(a.workers) as pool:
        lines = [line for part in pool.map(one_image, jobs) for line in part]
    fields = list(max(lines, key=len))
    with open(ROOT / "results" / f"{a.images}.csv", "w", newline="") as f:
        table = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        table.writeheader()
        table.writerows(lines)
    print(f"{len(lines)} results from {len(items)} images")


if __name__ == "__main__":
    main()
