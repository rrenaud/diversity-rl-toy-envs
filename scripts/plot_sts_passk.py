"""pass@k vs k for the StS lethal rungs, with GRPO + tuned KL as the baseline.

    python3 scripts/plot_sts_passk.py [--split heldout] [--out results/sts/passk_tunedkl.png]

Top row: absolute pass@k of the SFT base, plain GRPO and GRPO + tuned KL (mean over RL seeds).
Bottom row: each diversity method run on top of the tuned KL, as delta pass@k vs GRPO + tuned KL,
paired by RL seed; band = +-1 SE over seeds. Uses whatever seeds exist (n shown in the legend).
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
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # categorical slots 1-5, fixed order
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"


def load(d, split):
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(d, "*_s[0-9].json")):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        pk = json.load(open(f))["rl"][split]["summary"]["passk"]
        runs[m][int(s)] = np.array([pk[k] for k in sorted(pk, key=int)])
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="heldout")
    p.add_argument("--out", default="results/sts/passk_tunedkl.png")
    a = p.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.25]))
    for col, (r, n) in enumerate(RUNGS):
        base_dir, kl_dir = f"results/sts/lethal_{r}", f"results/sts/lethal_{r}_kl"
        kl = json.load(open(os.path.join(base_dir, "tuned_kl.json")))["kl"]
        plain, onkl = load(base_dir, a.split), load(kl_dir, a.split)
        be = json.load(open(f"checkpoints/sts/lethal_s{n}.pt.eval_n512_m400_heldout+rl.json"))[a.split]["passk"]
        ks = np.array(sorted(map(int, be)))
        ref = onkl["grpo"]
        # top: absolute curves
        ax = axes[0, col]
        for lab, y, c, ls in [("SFT base", np.array([be[str(k)] for k in ks]), NEUTRAL, "--"),
                              ("GRPO", np.mean(list(plain["grpo"].values()), 0), INK2, ":"),
                              (f"GRPO + KL {kl:g}", np.mean(list(ref.values()), 0), INK, "-")]:
            ax.plot(ks, y, color=c, lw=2, ls=ls, label=lab)
        ax.set_title(f"{r} rung ({n} SFT steps)", loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 1.02)
        if col == 0:
            ax.set_ylabel(f"pass@k ({a.split})", color=INK2)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK)
        # bottom: deltas vs GRPO + tuned KL
        ax = axes[1, col]
        ax.axhline(0, color=AXIS, lw=1)
        for (m, lab), c in zip(METHODS, SERIES):
            seeds = sorted(s for s in onkl.get(m, {}) if s in ref)
            if not seeds:
                continue
            d = np.array([onkl[m][s] - ref[s] for s in seeds])
            mu = d.mean(0)
            se = d.std(0, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.zeros_like(mu)
            ax.fill_between(ks, mu - se, mu + se, color=c, alpha=0.15, lw=0)
            ax.plot(ks, mu, color=c, lw=2, marker="o", ms=3.5, label=f"{lab} (n={len(seeds)})")
        if col == 0:
            ax.set_ylabel(f"Δ pass@k vs GRPO + tuned KL", color=INK2)
        ax.set_xlabel("k (samples per puzzle)", color=INK2)
        ax.legend(frameon=False, fontsize=8, loc="best", labelcolor=INK)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64, 256]); ax.set_xticklabels(["1", "4", "16", "64", "256"])
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
    fig.suptitle(f"StS lethal puzzles, {a.split}: diversity methods on top of GRPO + tuned KL "
                 "(KL picked on the RL split; band ±1 SE over RL seeds)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=140, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
