"""Mean and spread across seeds, formatted for the report.

    python -m scripts.summarise --csv results/eval.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict

METRICS = ["validity", "atom_stability", "mol_stability", "uniqueness", "novelty"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/eval.csv")
    p.add_argument("--group-by", default="checkpoint")
    args = p.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{args.csv} is empty")

    groups = defaultdict(list)
    for r in rows:
        groups[r.get(args.group_by, "")].append(r)

    header = f"{'group':<34}{'n':>4}  " + "  ".join(f"{m[:12]:>14}" for m in METRICS)
    print(header)
    print("-" * len(header))

    for name, rs in groups.items():
        cells = []
        for m in METRICS:
            vals = []
            for r in rs:
                try:
                    v = float(r[m])
                    if v == v:          # skip NaN
                        vals.append(v)
                except (TypeError, ValueError):
                    pass
            if not vals:
                cells.append(f"{'-':>14}")
            elif len(vals) == 1:
                cells.append(f"{vals[0] * 100:>13.1f}%")
            else:
                mean = statistics.mean(vals) * 100
                sd = statistics.pstdev(vals) * 100
                cells.append(f"{mean:>7.1f}+-{sd:<4.1f}%")
        short = (name[-32:] if len(name) > 32 else name) or "(none)"
        print(f"{short:<34}{len(rs):>4}  " + "  ".join(cells))

    print("\nReport the spread, not a single run. One seed is not a measurement.")


if __name__ == "__main__":
    main()
