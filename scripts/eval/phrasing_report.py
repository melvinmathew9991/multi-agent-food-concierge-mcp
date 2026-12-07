"""How the query reader reads the phrasing sets (#142, #180); exits 1 on any miss or over-read in the in-sample set.

python scripts/eval/phrasing_report.py          # in-sample (gated) and held-out dev
python scripts/eval/phrasing_report.py --test   # also held-out test: measure it once, never tune on it

Held-out results are reported, not gated: a miss there is a finding, not a failure.
"""

from __future__ import annotations

import argparse
import sys

from food_concierge.config import REPO_ROOT
from food_concierge.evaluation.phrasings import in_split, load_phrasings, render, score_phrasings

DATASETS = REPO_ROOT / "eval" / "datasets"
DATASET = DATASETS / "query_constraints.yaml"
HELD_OUT = DATASETS / "query_constraints_held_out.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the held-out test split")
    args = parser.parse_args(argv)

    report = score_phrasings(load_phrasings(DATASET).phrasings)
    sys.stdout.write("In-sample\n" + render(report))
    held_out = load_phrasings(HELD_OUT).phrasings
    for split in ("dev", "test") if args.test else ("dev",):
        sys.stdout.write(f"\nHeld-out {split}\n" + render(score_phrasings(in_split(held_out, split))))
    return 1 if report.missed or report.over_read else 0


if __name__ == "__main__":
    sys.exit(main())
