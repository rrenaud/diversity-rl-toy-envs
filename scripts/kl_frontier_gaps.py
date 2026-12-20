"""Gap of each method above the Pareto KL frontier at its own pass@1, per StS rung (held-out).

Frontier = Pareto-efficient (pass@1, y) points of the KL grid (GRPO = KL 0; seed means), linearly
interpolated; outside the grid's pass@1 range the end value is used. Each seed of a method is compared
with that curve; mean ± SE over seeds, * = |mean| >= 2 SE. y = pass@256 and minimal-solution coverage.
"""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np

def load(d, split):
    R = defaultdict(dict)
    for f in glob.glob(d + "/*_s[0-9].json"):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        sm = json.load(open(f))["rl"][split]["summary"]
        R[m][int(s)] = np.array((sm["passk"]["1"], sm["passk"]["256"], sm["coverage"]))
    return R

def frontier(pts, yi):
    P = sorted(pts, key=lambda p: p[0])
    eff = [p for p in P if not any((q[0] >= p[0] and q[yi] > p[yi]) or (q[0] > p[0] and q[yi] >= p[yi]) for q in P)]
    xs, ys = np.array([p[0] for p in eff]), np.array([p[yi] for p in eff])
    return lambda x: float(np.interp(x, xs, ys))

split = sys.argv[1] if len(sys.argv) > 1 else "heldout"
methods = ["novelty", "novelty_core", "eigbase", "eiggrad", "unlikely", "fake", "gdw"]
for r in ["lo", "mid", "hi"]:
    P, K = load(f"results/sts/lethal_{r}", split), load(f"results/sts/lethal_{r}_kl", split)
    grid = [np.mean(list(P["grpo"].values()), 0)] + [np.mean(list(v.values()), 0) for m, v in P.items() if re.fullmatch(r"kl[\d.]+", m)]
    f = {1: frontier(grid, 1), 2: frontier(grid, 2)}
    print(f"== {r} rung ({split}); tuned KL {json.load(open(f'results/sts/lethal_{r}/tuned_kl.json'))['kl']:g}")
    for m in methods:
        for tag, src in [("no KL", P), ("+ KL", K)]:
            if m not in src:
                continue
            g = np.array([[v[i] - f[i](v[0]) for i in (1, 2)] for v in src[m].values()])
            mu, se = g.mean(0), g.std(0, ddof=1) / np.sqrt(len(g))
            cell = lambda i: f"{mu[i]:+.3f} ± {se[i]:.3f}" + (" *" if abs(mu[i]) >= 2 * se[i] else "  ")
            print(f"  {m:12s} {tag:5s} pass@1 {np.mean([v[0] for v in src[m].values()]):.3f} | Δpass@256 {cell(0)} | Δcoverage {cell(1)}")
