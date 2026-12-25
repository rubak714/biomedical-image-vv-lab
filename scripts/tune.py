"""Choose the gate and the drift limit. Uses tuning images only, never the test images.

python scripts/study.py tuning
python scripts/tune.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from vvlab import table
from vvlab.data import ROOT, download, load_folder, split_train
from vvlab.degrade import FAULTS
from vvlab.driftstudy import measure_ageing, simulate
from vvlab.gate import IMAGE_SIGNS, SIGNS, expected_f1, limit_for

CATCH = 0.90


def grow(rows, f1):
    """Fit the trees and keep them as plain number tables."""
    # Below 0.40 bad is bad, and above 0.95 good is good. The gate has to be precise in between.
    forest = ExtraTreesRegressor(
        300, min_samples_leaf=10, max_features=0.5, random_state=0, n_jobs=4
    )
    forest.fit(rows, np.clip(f1, 0.40, 0.95))
    trees = [t.tree_ for t in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    move = [np.where(t.children_left < 0, 0, r) for t, r in zip(trees, roots, strict=True)]
    return {
        "roots": roots.astype(np.int32),
        "left": np.concatenate([t.children_left + m for t, m in zip(trees, move, strict=True)]),
        "right": np.concatenate([t.children_right + m for t, m in zip(trees, move, strict=True)]),
        "sign": np.concatenate([np.maximum(t.feature, 0) for t in trees]),
        "cut": np.concatenate([t.threshold for t in trees]),
        "value": np.concatenate([t.value.ravel() for t in trees]),
    }


def out_of_fold(rows, f1, groups):
    """Judge every image with a gate that has never seen that image."""
    expected = np.zeros(len(rows))
    folds = np.unique(groups, return_inverse=True)[1] % 5
    for k in range(5):
        expected[folds == k] = expected_f1(grow(rows[folds != k], f1[folds != k]), rows[folds == k])
    return expected


def report(expected, failed, limit):
    stop = expected <= limit
    return {
        "failures_caught": round(float(stop[failed].mean()), 4),
        "good_refused": round(float(stop[~failed].mean()), 4),
    }


def main():
    mine, rows, failed = table.gate_rows(table.read("tuning"))
    groups = np.array([x["image"] for x in mine])
    faults = np.array([x["fault"] for x in mine])
    f1 = np.array([x["f1"] for x in mine])
    names = list(SIGNS)
    out = {"results": len(mine), "failed": int(failed.sum()), "versions": {}}

    versions = {
        "image signs only": list(IMAGE_SIGNS),
        "network doubt only": ["unsure", "sure", "worst_sure", "sure_inside"],
        "second method only": ["disagree", "area_disagree"],
        "shape and size only": names[8:14],
        "all 19 signs": names,
    }
    for title, use in versions.items():
        x = rows[:, [names.index(n) for n in use]]
        expected = out_of_fold(x, f1, groups)
        out["versions"][title] = report(expected, failed, limit_for(expected, failed, CATCH))

    # The price of safety: how many good results does each step cost?
    expected = out_of_fold(rows, f1, groups)
    out["price"] = {str(c): report(expected, failed, limit_for(expected, failed, c))
                    for c in (0.70, 0.80, 0.85, 0.90, 0.95, 0.99)}  # fmt: skip

    # A fault nobody thought of: leave one fault out of the training and meet it afterwards.
    out["unknown_fault"] = {}
    limit = limit_for(expected, failed, CATCH)
    for fault in FAULTS:
        new = faults == fault
        other = ~new
        folds = np.unique(groups, return_inverse=True)[1] % 5
        guess = np.zeros(new.sum())
        for k in range(5):  # the image must be new as well, not only the fault
            tree = grow(rows[other & (folds != k)],
                        f1[other & (folds != k)])  # fmt: skip
            guess[folds[new] == k] = expected_f1(tree, rows[new & (folds == k)])
        out["unknown_fault"][fault] = {"failed": int(failed[new].sum())} | (
            {"caught_known": report(expected[new], failed[new], limit)["failures_caught"],
             "caught_unknown": report(guess, failed[new], limit)["failures_caught"]}
            if failed[new].any() else {}
        )  # fmt: skip

    typical = np.median(rows[~failed], axis=0)
    np.savez_compressed(
        ROOT / "models" / "gate.npz", **grow(rows, f1), limit=limit, typical=typical
    )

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
