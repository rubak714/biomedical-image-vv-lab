"""The command line: measure one image file, or show the state of the requirements."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

import argparse
import json
import sys

from vvlab.inputs import InputRefused, read_image


def main(arguments: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(prog="vvlab", description="Not a medical device.")
    jobs = ask.add_subparsers(dest="job", required=True)
    jobs.add_parser("analyse", help="measure one TIFF image").add_argument("file")
    jobs.add_parser("status", help="show the stored result for every requirement")
    a = ask.parse_args(arguments)
    if a.job == "status":
        from vvlab.data import ROOT

        for r in json.loads((ROOT / "results" / "results.json").read_text())["requirements"]:
            state = "PASS" if r["passed"] else "FAIL"
            print(f"{state}  {r['id']}  {r['value']:<8} limit {r['op']} {r['limit']}  {r['text']}")
        return 0
    try:
        image = read_image(a.file)
    except InputRefused as refused:
        print(f"REFUSED  {refused}", file=sys.stderr)
        return 2
    from vvlab.pipeline import analyse  # loads the network, so only when it is needed

    record = analyse(image, a.file).record
    print(json.dumps(record, indent=2))
    return 0 if record["decision"] == "RELEASE" else 1


if __name__ == "__main__":
    sys.exit(main())
