"""Training curve and quality-vs-step, from the logs a run already writes.

Two panels:
  loss vs step          did optimisation converge?
  quality vs step       did it converge in the way that MATTERS?

Those are different questions, and plotting them side by side is the point:
a loss curve that has flattened while validity is still climbing means the
loss is no longer the thing to watch.

    python -m scripts.plot_training --run runs/qm9_main --out figures/training.png
"""

from __future__ import annotations

import argparse
import csv
import os

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def read(path: str) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty")
    out = {k: [] for k in rows[0]}
    for r in rows:
        for k, v in r.items():
            try:
                out[k].append(float(v))
            except (TypeError, ValueError):
                out[k].append(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="directory holding the logs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth", type=int, default=5,
                    help="moving-average window on the loss curve")
    args = ap.parse_args()

    tr = read(os.path.join(args.run, "train_log.csv"))
    ev = read(os.path.join(args.run, "eval_log.csv"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for a in ax:
        a.set_facecolor("white")
        a.grid(color=GRID, lw=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=9, length=0)
        a.set_xlabel("training step", color=INK2, fontsize=9)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v/1000:.0f}k" if v >= 1000 else f"{v:.0f}"))

    # --- A: loss ------------------------------------------------------------
    step, loss = np.array(tr["step"]), np.array(tr["loss"])
    ax[0].plot(step, loss, color=C1, lw=1, alpha=0.35, zorder=2)
    if args.smooth > 1 and len(loss) > args.smooth:
        k = np.ones(args.smooth) / args.smooth
        sm = np.convolve(loss, k, mode="valid")
        ax[0].plot(step[args.smooth - 1:], sm, color=C1, lw=2, zorder=3)
    ax[0].set_title("Training loss", color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[0].set_ylabel("loss", color=INK2, fontsize=9)
    ax[0].annotate(f"final {loss[-1]:.4f}", xy=(0.97, 0.88),
                   xycoords="axes fraction", ha="right", color=INK2, fontsize=9)

    # --- B: quality ---------------------------------------------------------
    es = np.array(ev["step"])
    series = [("validity", C1, "Valid"),
              ("validity_connected", C2, "Connected"),
              ("mol_stability", C3, "Stable")]
    last = []
    for key, c, lab in series:
        if key not in ev:
            continue
        y = np.array(ev[key]) * 100
        ax[1].plot(es, y, color=c, lw=2, marker="o", ms=4, label=lab, zorder=3)
        last.append((y[-1], c, lab))
    # end labels: relief for the low-contrast hues, nudged apart if close
    last.sort(key=lambda t: t[0])
    prev = -99.0
    span = max(v for v, _, _ in last) if last else 100
    for v, c, _ in last:
        yy = max(v, prev + span * 0.055)
        ax[1].annotate(f"{v:.1f}%", xy=(es[-1], yy), xytext=(7, -3),
                       textcoords="offset points", color=c, fontsize=9,
                       fontweight="bold", va="center")
        prev = yy
    ax[1].set_title("Quality vs training step", color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[1].set_ylabel("percent of samples", color=INK2, fontsize=9)
    ax[1].set_ylim(0, 100)
    ax[1].set_xlim(0, es[-1] * 1.13)
    leg = ax[1].legend(frameon=False, fontsize=9, loc="lower right",
                       labelcolor=INK)
    leg.set_zorder(5)

    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
