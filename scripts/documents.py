"""Write every number into the documents, straight from results/results.json."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json
import re

from vvlab.data import ROOT
from vvlab.degrade import FAULTS

NAMES = {
    "otsu": "Otsu",
    "local": "Local threshold",
    "watershed": "Otsu and watershed",
    "unet_clean": "U-Net, clean training",
    "unet_robust": "**U-Net, spoiled training**",
}
HEAD = "<!-- Written by scripts/documents.py. Do not edit by hand. -->\n\n"


def show(value, unit):
    return f"{value:.1%}" if unit == "share" else f"{value:.3f}" + (" s" if unit == "s" else "")


def limit(r):
    sign = {">=": "at least", "<=": "at most"}[r["op"]]
    return f"{sign} " + (f"{r['limit']:.0%}" if r["unit"] == "share" else f"{r['limit']:.2f}")


def mark(r):
    return "✅ met" if r["passed"] else "❌ not met"


def summary(o):
    g, passed = o["gate"], sum(r["passed"] for r in o["requirements"])
    m = o["methods"]
    rows = [
        ("Requirements met", f"**{passed} of {len(o['requirements'])}**"),
        ("Nuclei found one by one, F1 on untouched images",
         f"**{m['unet_robust']['clean_f1']:.3f}** (Otsu: {m['otsu']['clean_f1']:.3f})"),
        ("The same, average over all spoiled images",
         (f"**{m['unet_robust']['spoiled_f1']:.3f}** (Otsu: {m['otsu']['spoiled_f1']:.3f}, "
         f"U-Net with clean training: {m['unet_clean']['spoiled_f1']:.3f})")),
        ("Failed results stopped by the gate",
         f"**{g['caught']} of {g['failed']}** ({g['caught'] / g['failed']:.1%})"),
        ("Good results stopped by mistake",
         f"{g['good_stopped']} of {g['good']:,} ({g['good_stopped'] / g['good']:.1%})"),
        ("Wrong results among those that leave",
         f"**{g['wrong_among_released']:.1%}** instead of {g['wrong_among_released_before']:.1%}"),
        ("Broken inputs refused", f"{o['measured']['input_faults_refused']:.0%}"),
        ("Weak lamp noticed before the first wrong result",
         f"{o['drift']['warned_first']:.0%} of {o['drift']['runs_with_failure']} simulated runs"),
        ("Time per image on a CPU, 95th percentile", f"{o['measured']['time_p95_s']:.2f} s"),
    ]  # fmt: skip
    return "| Question | Result |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


WHY = {
    "REQ-04": "The network counts too few. Most missed nuclei are seen, but joined with a neighbour or "
    "badly outlined. The ones it does not see at all are mostly small",
    "REQ-06": "The limit was set on the tuning images, and new images were a little harder",
    "REQ-07": "The gate is safe but too strict. This is the biggest open problem",
    "REQ-10": "The network has only seen the soft edges of a microscope and shrinks drawn discs with "
    "razor-sharp edges. The gate stopped all 20 of them",
    "REQ-13": "With only 20 images to learn what is normal, chance looks like drift too often",
}


def honest(o):
    missed = [r for r in o["requirements"] if not r["passed"]]
    t = f"**{len(missed)} of {len(o['requirements'])} requirements are not met**, and I leave them "
    t += "in the table. Moving a limit after the test would be easy and worthless.\n\n"
    t += "| Not met | Limit | Measured | Why |\n|---|---|---|---|\n"
    for r in missed:
        t += (f"| {r['text']} | {limit(r)} | {show(r['value'], r['unit'])} | "
              f"{WHY.get(r['id'], 'not explained yet')} |\n")  # fmt: skip
    return t.rstrip()


def results(o):
    g, c, d = o["gate"], o["count"], o["drift"]
    t = "# 📊 Results\n\n" + HEAD
    t += (f"{o['images']} test images, 33 versions of each, {g['results']:,} results for every method. "
          f"Computer: {o['computer']}. Model `{o['model_sha256']}`.\n\n")  # fmt: skip
    t += "## Requirements\n\n| | Requirement | Limit | Measured |\n|---|---|---|---|\n"
    for r in o["requirements"]:
        t += f"| {r['id']} | {r['text']} | {limit(r)} | {show(r['value'], r['unit'])} {mark(r)} |\n"
    t += "\n## Five methods on untouched images\n\n"
    t += "| Method | Object F1 | Area, Dice | Count error, median | Merged | Split | F1 on spoiled images |\n"
    t += "|---|---|---|---|---|---|---|\n"
    for k, name in NAMES.items():
        m = o["methods"][k]
        t += (f"| {name} | {m['clean_f1']:.3f} | {m['clean_dice']:.3f} | {m['clean_count_error']:.1%} "
              f"| {m['merged']} | {m['split']} | {m['spoiled_f1']:.3f} |\n")  # fmt: skip
    t += (f"\n**Count against the human count:** {c['nuclei_found']:,} found, {c['nuclei_true']:,} "
          f"annotated. On average {c['bias']:+.1%} per image, and 95% of the images are expected "
          f"between {c['low']:+.1%} and {c['high']:+.1%}.\n\n")  # fmt: skip
    t += "## Damage\n\n![F1 against damage level](assets/robustness.svg)\n\n"
    t += "F1 of the main method:\n\n| Fault | Untouched | Level 1 | Level 2 | Level 3 | Level 4 |\n|---|---|---|---|---|---|\n"
    for f, (title, *_) in FAULTS.items():
        cells = " | ".join(f"{v:.3f}" for v in o["methods"]["unet_robust"]["f1"][f])
        t += f"| {title} | {cells} |\n"
    t += "\n## The quality gate\n\n![Failed results stopped by the gate](assets/gate.svg)\n\n"
    t += "| Images | Failed | Stopped | Good | Stopped by mistake |\n|---|---|---|---|---|\n"
    for f, x in g["faults"].items():
        title = "Untouched" if f == "clean" else FAULTS[f][0]
        t += f"| {title} | {x['failed']} | {x['caught']} | {x['good']} | {x['good_stopped']} |\n"
    a, b = g["caught_interval"], g["good_stopped_interval"]
    t += (f"\n95% intervals: {a[0]:.1%} to {a[1]:.1%} of the failed results are stopped, and "
          f"{b[0]:.1%} to {b[1]:.1%} of the good ones. The 33 versions of one image are related, so "
          "the true uncertainty is larger than these intervals.\n\n")  # fmt: skip
    t += (f"## The weak lamp\n\nIn {d['runs']} simulated runs of 80 images, {d['runs_with_failure']} "
          f"reached a wrong result. The warning came first in {d['warned_first']:.1%} of them, typically "
          f"{d['median_images_of_notice']:.0f} images earlier. False warnings with a stable lamp: "
          f"{d['false_alarm']:.1%}.\n")  # fmt: skip
    return t


def traceability(o):
    t = "# 🔗 Traceability\n\n" + HEAD
    t += ("From the need to the evidence. The test suite fails if a requirement has no test, or if a "
          "test names a requirement that does not exist.\n\n")  # fmt: skip
    t += "| ID | Need | Limit | Result | Automatic tests | Risks |\n|---|---|---|---|---|---|\n"
    for r in o["requirements"]:
        tests = "<br>".join(f"`{x}`" for x in r["tests"]) or "missing"
        t += (f"| {r['id']} | {r['need']} | {r['text']} {limit(r).capitalize()} | "
              f"{show(r['value'], r['unit'])} {mark(r)} | {tests} | {', '.join(r['risks'])} |\n")  # fmt: skip
    return t


def risks(o):
    base = json.loads((ROOT / "risk" / "fmea.json").read_text())
    t = "# ⚠️ What could possibly go wrong?\n\n" + HEAD
    t += (f"{base['note']}\n\nThe usual FMEA multiplies severity, occurrence and detection. Two of them "
          "are normally guessed. Here they come from the test wherever 📏 stands, and from judgement "
          "where 💭 stands.\n\n")  # fmt: skip
    t += "| ID | Failure mode | | S | O and D before | RPN before | O and D after | RPN after | Control |\n"
    t += "|---|---|---|---|---|---|---|---|---|\n"
    for r in sorted(o["risks"], key=lambda r: -r["rpn_after"]):
        t += (f"| {r['id']} | {r['mode']} | {'📏' if r['measured'] else '💭'} | {r['severity']} | "
              f"{r['before'][0]}, {r['before'][1]} | {r['rpn_before']} | {r['after'][0]}, {r['after'][1]} | "
              f"**{r['rpn_after']}** | {r['control']} |\n")  # fmt: skip
    t += "\n**Before** means plain Otsu without a gate. **After** means the trained network with the gate.\n\n"
    t += "## Scales\n\n" + "\n".join(
        f"- **{k.capitalize()}:** {v}" for k, v in base["scales"].items()
    )
    t += ("\n\nOccurrence counts how often a fault ruins the result once it is there. How often real "
          "microscopes have this fault is not known here.\n\n## What this exercise is not\n\n"
          "ISO 14971 asks for the probability and the severity of **harm to people**, and for a decision "
          "about the remaining risk against the benefit. An FMEA looks at failures of parts and at how "
          "easily they are detected. It can feed a risk file, but it does not replace one. "
          "A low RPN is also no permission: FM-16 and FM-17 stay open whatever the product says.\n")  # fmt: skip
    return t


def main():
    o = json.loads((ROOT / "results" / "results.json").read_text())
    docs = ROOT / "docs"
    (docs / "RESULTS.md").write_text(results(o))
    (docs / "TRACEABILITY.md").write_text(traceability(o))
    (docs / "FMEA.md").write_text(risks(o))
    readme = ROOT / "README.md"
    if readme.exists():
        page = readme.read_text()
        for name, words in (("results", summary(o)), ("honest", honest(o))):
            start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
            block = f"{start}\n{words}\n{end}"
            page = re.sub(f"{start}.*{end}", lambda _, new=block: new, page, flags=re.DOTALL)
        readme.write_text(page)


if __name__ == "__main__":
    main()
