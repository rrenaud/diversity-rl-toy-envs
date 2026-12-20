"""Matched-pass@1 view: is a diversity method above the KL frontier?

    python3 scripts/plot_kl_frontier.py [--split heldout] [--k 256] [--out results/sts/kl_frontier.png]

Per StS rung: the KL grid (plain GRPO = KL 0, then every kl<v>) traces a curve of pass@1 vs pass@k (top)
and vs coverage of minimal solutions (bottom). Methods without KL are hollow markers, methods on top
of the tuned KL are filled. A method only beats the KL baseline if it sits above the curve at its pass@1.
Points are means over RL seeds; whiskers are +-1 SE over seeds.
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNGS = [("lo", 750), ("mid", 2000), ("hi", 8000)]
METHODS = [("novelty", "Novelty"), ("eigbase", "LOO-Eigen (base)"), ("eiggrad", "LOO-Eigen (grad)"),
           ("unlikely", "Unlikeliness"), ("fake", "Fake reward"), ("gdw", "Grad-distance weight")]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"


def load(d, split, k):
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(d, "*_s[0-9].json")):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        sm = json.load(open(f))["rl"][split]["summary"]
        runs[m][int(s)] = (sm["passk"]["1"], sm["passk"][str(k)], sm["coverage"])
    return runs


def stat(seeds):
    v = np.array(list(seeds.values()))
    se = v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.zeros(v.shape[1])
    return v.mean(0), se, len(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="heldout")
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--out", default="results/sts/kl_frontier.png")
    a = p.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for col, (r, n) in enumerate(RUNGS):
        d, dk = f"results/sts/lethal_{r}", f"results/sts/lethal_{r}_kl"
        plain, onkl = load(d, a.split, a.k), load(dk, a.split, a.k)
        tuned = json.load(open(os.path.join(d, "tuned_kl.json")))["kl"]
        be = json.load(open(f"checkpoints/sts/lethal_s{n}.pt.eval_n512_m400_heldout+rl.json"))[a.split]["summary"]
        base = (be["passk"]["1"], be["passk"][str(a.k)], be["coverage"])
        grid = sorted([(0.0, plain["grpo"])] + [(float(m[2:]), v) for m, v in plain.items() if re.fullmatch(r"kl[\d.]+", m)])
        for row, yi, ylab in [(0, 1, f"pass@{a.k}"), (1, 2, "coverage of minimal solutions")]:
            ax = axes[row, col]
            pts = [(kl,) + tuple(stat(v)) for kl, v in grid]
            xs = [m[0] for _, m, _, _ in pts]; ys = [m[yi] for _, m, _, _ in pts]
            ax.plot(xs, ys, color=INK, lw=1.6, zorder=2, label="GRPO + KL grid (KL 0 → 1)")
            for kl, m, se, nn in pts:
                big = kl == tuned
                ax.errorbar(m[0], m[yi], xerr=se[0], yerr=se[yi], fmt="s" if big else "o", ms=8 if big else 4.5,
                            color=INK, mfc=INK if big else "white", mew=1.4, elinewidth=0.8, zorder=3)
                ax.annotate(f"{kl:g}" + (f" (n={nn})" if nn < 3 else ""), (m[0], m[yi]), xytext=(4, -10),
                            textcoords="offset points", fontsize=7.5, color=INK2)
            ax.scatter([base[0]], [base[yi]], marker="*", s=140, color=NEUTRAL, zorder=3, label="SFT base")
            for (mname, lab), c in zip(METHODS, SERIES):
                for src, filled in [(plain, False), (onkl, True)]:
                    if mname not in src:
                        continue
                    m, se, nn = stat(src[mname])
                    ax.errorbar(m[0], m[yi], xerr=se[0], yerr=se[yi], fmt="o", ms=7.5, color=c,
                                mfc=c if filled else "white", mew=1.8, elinewidth=0.8, zorder=4,
                                label=(lab if filled else None))
            if col == 0:
                ax.set_ylabel(f"{ylab} ({a.split})", color=INK2)
            if row == 0:
                ax.set_title(f"{r} rung ({n} SFT steps), tuned KL {tuned:g}", loc="left", fontsize=11, color=INK)
            if row == 1:
                ax.set_xlabel("pass@1", color=INK2)
            ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=9, length=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="o", ls="", color=INK2, mfc="white", mew=1.6, ms=7),
          Line2D([], [], marker="o", ls="", color=INK2, ms=7),
          Line2D([], [], marker="s", ls="", color=INK, ms=8)]
    l += ["hollow: method, no KL", "filled: method + tuned KL", "square: tuned KL (baseline)"]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"StS lethal, {a.split}: diversity methods vs the KL frontier at matched pass@1 "
                 "(above the black curve = better than just adding KL)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out, dpi=140, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
