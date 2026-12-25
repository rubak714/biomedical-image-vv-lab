"""Choose the gate and the drift limit. Uses tuning images only, never the test images.

python scripts/study.py tuning
python scripts/tune.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json

import numpy as np

from vvlab import table
from vvlab.data import ROOT, download, load_folder, split_train
from vvlab.degrade import FAULTS
from vvlab.driftstudy import measure_ageing, simulate
from vvlab.gate import IMAGE_SIGNS, SIGNS, fit, limit_for, risk

CATCH = 0.93  # a little above the required 0.90, because new images are always harder


def out_of_fold(rows, failed, groups, names):
    """Judge every image with a gate that has never seen that image."""
    chance = np.zeros(len(rows))
    folds = np.unique(groups, return_inverse=True)[1] % 5
    for k in range(5):
        gate = fit(rows[folds != k], failed[folds != k], names)
        chance[folds == k] = risk(gate, rows[folds == k])
    return chance


def report(chance, failed, limit):
    stop = chance >= limit
    return {
        "failures_caught": round(float(stop[failed].mean()), 4),
        "good_refused": round(float(stop[~failed].mean()), 4),
    }


def main():
    mine, rows, failed = table.gate_rows(table.read("tuning"))
    groups = np.array([x["image"] for x in mine])
    faults = np.array([x["fault"] for x in mine])
    names = list(SIGNS)
    out = {"results": len(mine), "failed": int(failed.sum()), "versions": {}}

    versions = {
        "image signs only": list(IMAGE_SIGNS),
        "network doubt only": ["unsure"],
        "second method only": ["disagree", "area_disagree"],
        "all ten signs": names,
    }
    for title, use in versions.items():
        x = rows[:, [names.index(n) for n in use]]
        chance = out_of_fold(x, failed, groups, use)
        out["versions"][title] = report(chance, failed, limit_for(chance, failed, CATCH))

    # A fault nobody thought of: leave one fault out of the training and meet it afterwards.
    out["unknown_fault"] = {}
    chance = out_of_fold(rows, failed, groups, names)
    limit = limit_for(chance, failed, CATCH)
    for fault in FAULTS:
        new = faults == fault
        guess = risk(fit(rows[~new], failed[~new], names), rows[new])
        out["unknown_fault"][fault] = {"failed": int(failed[new].sum())} | (
            {"caught_known": report(chance[new], failed[new], limit)["failures_caught"],
             "caught_unknown": report(guess, failed[new], limit)["failures_caught"]}
            if failed[new].any() else {}
        )  # fmt: skip

    gate = fit(rows, failed, names) | {"limit": limit, "catch_target": CATCH}
    (ROOT / "models" / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")

    ageing = measure_ageing(split_train(load_folder(download() / "train"))[1])
    out["drift"] = {}
    for test_limit in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        out["drift"][str(test_limit)] = simulate(ageing, test_limit, runs=400)
    # The most sensitive limit that raises a false alarm in at most 2% of the stable runs.
    quiet = [k for k, v in out["drift"].items() if v["false_alarm"] <= 0.02]
    out["drift_limit"] = float(min(quiet, key=float))
    (ROOT / "models" / "drift.json").write_text(
        json.dumps({"limit": out["drift_limit"]}, indent=2) + "\n"
    )
    (ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
