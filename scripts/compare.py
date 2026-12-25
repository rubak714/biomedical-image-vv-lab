"""Did another computer measure the same? Compare results/test.csv with the stored summary.

python scripts/study.py test
python scripts/compare.py
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import json
import sys

from verify import by_method, gate_result

from vvlab import table
from vvlab.data import ROOT

ALLOWED = 0.01  # other processors round a little differently


def main():
    stored = json.loads((ROOT / "results" / "results.json").read_text())
    lines = table.read("test")
    now, gate = by_method(lines), gate_result(lines)
    pairs = [(f"{m} {k}", stored["methods"][m][k], now[m][k])
             for m in now for k in ("clean_f1", "clean_dice", "spoiled_f1")]  # fmt: skip
    for name, part, whole in (("gate, failures caught", "caught", "failed"),
                              ("gate, good stopped", "good_stopped", "good")):  # fmt: skip
        old = stored["gate"]
        pairs.append((name, old[part] / old[whole], gate[part] / gate[whole]))
    worst = 0.0
    for name, old, new in pairs:
        worst = max(worst, abs(old - new))
        print(f"{name:28} stored {old:.4f}   now {new:.4f}   difference {new - old:+.4f}")
    print(f"largest difference {worst:.4f}, allowed {ALLOWED}")
    sys.exit(worst > ALLOWED)


if __name__ == "__main__":
    main()
