"""Measure every requirement, rate the risks and write all numbers in the documents.

    python scripts/study.py test
    python scripts/verify.py

Nobody types a result by hand. A failed requirement stays visible as failed.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json
import platform
import re

import numpy as np
import torch

from vvlab import table, unet
from vvlab.data import ROOT, load_test
from vvlab.degrade import FAULTS
from vvlab.driftstudy import measure_ageing, simulate
from vvlab.faults import BROKEN_INPUTS
from vvlab.gate import expected_f1, load_gate
from vvlab.inputs import InputRefused, check_image
from vvlab.metrics import wilson
from vvlab.phantom import draw_phantom
from vvlab.pipeline import RECORD_FIELDS, analyse

METHODS = {
    "otsu": "Otsu",
    "local": "Local threshold",
    "watershed": "Otsu and watershed",
    "unet_clean": "U-Net, clean training",
    "unet_robust": "U-Net, spoiled training",
}
OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}


def refused_inputs():
    right = 0
    for make, code in BROKEN_INPUTS.values():
        try:
            check_image(make())
        except InputRefused as refused:
            right += refused.code == code
    return right / len(BROKEN_INPUTS)


def live_runs(items):
    """Use the whole pipeline on real images: time, repeatability and records."""
    analyse(items[0][1])  # the first run also loads the model
    times, same, complete = [], 0, 0
    for name, image, _ in items:
        runs = [analyse(image, name) for _ in range(3)]
        times += [r.record["seconds"] for r in runs]
        same += all(np.array_equal(r.labels, runs[0].labels)
                    and r.record["expected_f1"] == runs[0].record["expected_f1"] for r in runs)  # fmt: skip
        complete += all(runs[0].record.get(f) is not None for f in RECORD_FIELDS)
    return {"time_p95_s": float(np.percentile(times, 95)), "time_median_s": float(np.median(times)),
            "repeat_identical": same / len(items), "records_complete": complete / len(items)}  # fmt: skip


def phantom_error():
    worst = 0.0
    for seed in range(20):
        image, truth = draw_phantom(seed)
        found = unet.unet(image)
        worst = max(worst, abs((found > 0).sum() / (truth > 0).sum() - 1))
    return float(worst)


def by_method(lines):
    out = {}
    for m in METHODS:
        clean = table.pick(lines, method=m, level=0)
        out[m] = {
            "clean_f1": table.mean(clean, "f1"),
            "clean_dice": table.mean(clean, "dice"),
            "clean_count_error": float(np.median([x["count_error"] for x in clean])),
            "merged": int(sum(x["merged"] for x in clean)),
            "split": int(sum(x["split"] for x in clean)),
            "f1": {f: [table.mean(clean, "f1")] + [
                table.mean(table.pick(lines, method=m, fault=f, level=v), "f1")
                for v in (1, 2, 3, 4)] for f in FAULTS},
        }  # fmt: skip
        out[m]["spoiled_f1"] = float(np.mean([v[1:] for v in out[m]["f1"].values()]))
    return out


def count_agreement(lines):
    """Bland and Altman: how far from the human count, on average and in the worst 5%?"""
    clean = table.pick(lines, method="unet_robust", level=0)
    gap = np.array([(x["count_found"] - x["count_true"]) / x["count_true"] for x in clean])
    return {"bias": float(gap.mean()), "low": float(gap.mean() - 1.96 * gap.std(ddof=1)),
            "high": float(gap.mean() + 1.96 * gap.std(ddof=1)),
            "nuclei_true": int(sum(x["count_true"] for x in clean)),
            "nuclei_found": int(sum(x["count_found"] for x in clean))}  # fmt: skip


def gate_result(lines):
    mine, rows, failed = table.gate_rows(lines)
    gate = load_gate()
    stop = expected_f1(gate, rows) <= gate["limit"]
    fault = np.array([x["fault"] for x in mine])
    level = np.array([x["level"] for x in mine])
    out = {
        "results": len(mine), "failed": int(failed.sum()), "good": int((~failed).sum()),
        "caught": int((failed & stop).sum()), "good_stopped": int((~failed & stop).sum()),
        "silent_before": float(failed.mean()), "silent_after": float((failed & ~stop).mean()),
        "wrong_among_released_before": float(failed.mean()),
        "wrong_among_released": float(failed[~stop].mean()), "faults": {},
    }  # fmt: skip
    out["caught_interval"] = wilson(out["caught"], out["failed"])
    out["good_stopped_interval"] = wilson(out["good_stopped"], out["good"])
    for f in ("clean", *FAULTS):
        here = fault == f
        out["faults"][f] = {
            "failed": int((failed & here).sum()), "caught": int((failed & here & stop).sum()),
            "good": int((~failed & here).sum()), "good_stopped": int((~failed & here & stop).sum()),
            "failed_share_1_to_3": float(failed[here & (level < 4)].mean()),
        }  # fmt: skip
    return out


def occurrence(share):
    steps = ((0.5, 9), (0.3, 8), (0.2, 7), (0.1, 6), (0.05, 4), (0.02, 3))
    return next((r for limit, r in steps if share > limit), 2)


def detection(share):
    steps = ((0.99, 2), (0.95, 3), (0.9, 4), (0.8, 5), (0.6, 6), (0.4, 7), (0.2, 8))
    return next((r for limit, r in steps if share >= limit), 9)


def rate_risks(lines, gate):
    """Occurrence and detection come from the measurements wherever there is one."""
    out = []
    for m in json.loads((ROOT / "risk" / "fmea.json").read_text())["modes"]:
        if "fault" in m:
            base = [x for x in table.pick(lines, method="otsu", fault=m["fault"]) if x["level"] < 4]
            g = gate["faults"][m["fault"]]
            before = [occurrence(np.mean([x["f1"] < 0.7 for x in base])), 10]
            # With no failure at all there is nothing the gate could have proven.
            seen = detection(g["caught"] / g["failed"]) if g["failed"] else 9
            after = [occurrence(g["failed_share_1_to_3"]), seen]
        else:
            before, after = m["judged_before"], m["judged_after"]
        out.append({**{k: m[k] for k in ("id", "mode", "severity", "control")},
                    "measured": "fault" in m, "before": before, "after": after,
                    "rpn_before": m["severity"] * before[0] * before[1],
                    "rpn_after": m["severity"] * after[0] * after[1]})  # fmt: skip
    return out


def linked_tests():
    """Which automatic test belongs to which requirement? Read it from the test files."""
    links = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        ids = []
        for line in path.read_text().splitlines():
            ids += re.findall(r'mark\.req\("(REQ-\d+)"\)', line)
            if name := re.match(r"def (test_\w+)", line):
                for i in ids:
                    links.setdefault(i, []).append(f"{path.name}::{name[1]}")
                ids = []
    return links


def main():
    torch.set_num_threads(2)
    lines, items = table.read("test"), load_test()
    methods, gate = by_method(lines), gate_result(lines)
    mine = methods["unet_robust"]
    losses = {f: mine["clean_f1"] - v[2] for f, v in mine["f1"].items()}
    limit = json.loads((ROOT / "models" / "drift.json").read_text())["limit"]
    drift = simulate(measure_ageing(items), limit)
    measured = {
        "input_faults_refused": refused_inputs(),
        **{k: mine[k] for k in ("clean_f1", "clean_dice", "clean_count_error")},
        "worst_f1_loss_level2": max(losses.values()),
        "gate_failures_caught": gate["caught"] / gate["failed"],
        "gate_good_refused": gate["good_stopped"] / gate["good"],
        **live_runs(items),
        "phantom_area_error": phantom_error(),
        "drift_warned_first": drift["warned_first"],
        "drift_false_alarm": drift["false_alarm"],
    }
    links = linked_tests()
    requirements = []
    for r in json.loads((ROOT / "requirements" / "requirements.json").read_text())["requirements"]:
        value = measured[r["measure"]]
        requirements.append(r | {"value": round(value, 4), "passed": bool(OPS[r["op"]](value, r["limit"])),
                                 "tests": links.get(r["id"], [])})  # fmt: skip
    out = {
        "computer": f"{platform.system()} {platform.machine()}, 2 threads, no graphics card",
        "model_sha256": unet.model_hash(str(unet.DEFAULT_MODEL)),
        "images": len(items), "worst_fault_level2": max(losses, key=losses.get),
        "requirements": requirements, "measured": measured, "methods": methods, "gate": gate,
        "count": count_agreement(lines), "drift": drift, "risks": rate_risks(lines, gate),
    }  # fmt: skip
    (ROOT / "results" / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in requirements:
        print(
            "PASS" if r["passed"] else "FAIL", r["id"], r["value"], r["op"], r["limit"], r["text"]
        )


if __name__ == "__main__":
    main()
