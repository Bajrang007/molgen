"""Strong and weak scaling, measured against the ideal.

Two panels, because the two studies answer different questions:

  strong  fixed total work split across GPUs -> does WALL TIME fall?
  weak    fixed work per GPU, total grows    -> does THROUGHPUT rise
                                                while wall time stays flat?

The ideal is drawn on both. The gap to it is the parallel overhead, and
showing that gap is the whole point - a bar chart without the ideal line
lets any speedup look like a good one.

    python -m scripts.plot_scaling --csv benchmarks/scaling.csv \
        --out figures/scaling.png
"""

from __future__ import annotations

import argparse
import csv

MEAS, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"


def load(path: str) -> dict:
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        out[(r["mode"], int(r["gpus"]))] = {
            "mol_per_s": float(r["mol_per_s"]),
            "wall_s": float(r["wall_s"]),
            "final_loss": float(r["final_loss"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="2x Tesla T4, fp16, 1500 steps")
    args = ap.parse_args()

    d = load(args.csv)
    s1, s2 = d[("strong", 1)], d[("strong", 2)]
    w1, w2 = d[("weak", 1)], d[("weak", 2)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for a in ax:
        a.set_facecolor("white")
        a.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=9, length=0)
        a.set_xticks([0, 1], ["1 GPU", "2 GPUs"])

    # --- strong scaling: wall time should HALVE -----------------------------
    meas = [s1["wall_s"], s2["wall_s"]]
    ideal2 = s1["wall_s"] / 2
    ax[0].bar([0, 1], meas, 0.5, color=MEAS, zorder=3)
    ax[0].hlines(ideal2, 0.62, 1.38, color=INK, lw=2, ls=(0, (4, 3)), zorder=4)
    ax[0].annotate(f"ideal {ideal2:.0f} s", xy=(1.0, ideal2), xytext=(0, -16),
                   textcoords="offset points", ha="center", color=INK,
                   fontsize=9, fontweight="bold")
    for x, v in zip([0, 1], meas):
        ax[0].text(x, v + max(meas) * 0.025, f"{v:.1f} s", ha="center",
                   color=INK, fontsize=9.5, fontweight="bold")
    sp = s1["wall_s"] / s2["wall_s"]
    ax[0].set_title("Strong scaling: fixed total work", color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[0].set_ylabel("wall time (s), lower is better", color=INK2, fontsize=9)
    ax[0].set_ylim(0, max(meas) * 1.2)
    ax[0].annotate(f"{sp:.2f}\u00d7 speedup\n{100 * sp / 2:.0f}% efficiency",
                   xy=(0.97, 0.80), xycoords="axes fraction", ha="right",
                   color=INK, fontsize=10, fontweight="bold")

    # --- weak scaling: throughput should DOUBLE -----------------------------
    meas = [w1["mol_per_s"], w2["mol_per_s"]]
    ideal2 = w1["mol_per_s"] * 2
    ax[1].bar([0, 1], meas, 0.5, color=MEAS, zorder=3)
    ax[1].hlines(ideal2, 0.62, 1.38, color=INK, lw=2, ls=(0, (4, 3)), zorder=4)
    ax[1].annotate(f"ideal {ideal2:.0f}", xy=(1.0, ideal2), xytext=(0, 6),
                   textcoords="offset points", ha="center", color=INK,
                   fontsize=9, fontweight="bold")
    for x, v in zip([0, 1], meas):
        # value sits INSIDE the bar: at 2 GPUs it is close enough to the
        # ideal line that an outside label would collide with it
        ax[1].text(x, v - ideal2 * 0.045, f"{v:.0f}", ha="center", va="top",
                   color="white", fontsize=9.5, fontweight="bold")
    sp = w2["mol_per_s"] / w1["mol_per_s"]
    ax[1].set_title("Weak scaling: fixed work per GPU", color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[1].set_ylabel("throughput (molecules/s), higher is better",
                     color=INK2, fontsize=9)
    ax[1].set_ylim(0, ideal2 * 1.22)
    ax[1].annotate(f"{sp:.2f}\u00d7 throughput\n{100 * sp / 2:.0f}% efficiency",
                   xy=(0.40, 0.80), xycoords="axes fraction", ha="right",
                   color=INK, fontsize=10, fontweight="bold")
    ax[1].annotate(f"wall time {w1['wall_s']:.0f} s \u2192 {w2['wall_s']:.0f} s",
                   xy=(0.97, 0.04), xycoords="axes fraction", ha="right",
                   color=INK2, fontsize=8.5)

    fig.suptitle(f"DDP scaling  \u00b7  {args.device}", color=INK2, fontsize=9,
                 x=0.013, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
