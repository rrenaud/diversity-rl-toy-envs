"""Matched-pass@1 test for every base: gap in coverage (and pass@n) above the Pareto KL frontier at the
method's own pass@1. Frontier = KL grid seed means (GRPO = KL 0); end value used outside its pass@1 range.
Methods on the tuned KL (<dir>_kl). mean ± SE over seeds; ** >= 3 SE, * >= 2 SE.
    python3 scripts/frontier_all.py [heldout] > results/frontier_all.md
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
split = sys.argv[1] if len(sys.argv) > 1 else "heldout"
sys.argv = sys.argv[:1]
import sweep
METHODS = ["novelty", "eigbase", "eiggrad", "unlikely", "fake", "gdw"]

def load(d):
    R = {}
    for f in glob.glob(os.path.join(d, "*_s[0-9].json")):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        r = json.load(open(f)); sm = r["rl"][split]["summary"]; n = r["args"]["n_eval"]
        R.setdefault(m, {})[int(s)] = np.array([sm["passk"]["1"], sm["coverage"], sm["passk"][str(n)]])
    return R

def frontier(pts, yi):
    P = sorted(pts, key=lambda p: p[0])
    eff = [p for p in P if not any((q[0] >= p[0] and q[yi] > p[yi]) or (q[0] > p[0] and q[yi] >= p[yi]) for q in P)]
    xs, ys = np.array([p[0] for p in eff]), np.array([p[yi] for p in eff])
    return lambda x: float(np.interp(x, xs, ys))

print(f"Coverage gap above the KL frontier at matched pass@1 ({split}); methods run on the tuned KL. ** ≥ 3 SE, * ≥ 2 SE\n")
print("| base | tuned KL | " + " | ".join(METHODS) + " |")
print("|---|---|" + "---|" * len(METHODS))
for name, _, d in sweep.SUITE_ORDERED:
    if not os.path.exists(os.path.join(d, "tuned_kl.json")):
        continue
    P, K = load(d), load(d + "_kl")
    grid = [np.mean(list(P["grpo"].values()), 0)] + [np.mean(list(v.values()), 0) for m, v in P.items() if re.fullmatch(r"kl[\d.]+", m)]
    fc = frontier(grid, 1)
    cells = []
    for m in METHODS:
        if m not in K:
            cells.append("—"); continue
        g = np.array([v[1] - fc(v[0]) for v in K[m].values()])
        mu, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
        star = "**" if se > 0 and abs(mu) >= 3 * se else ("*" if se > 0 and abs(mu) >= 2 * se else "")
        cells.append(f"{mu:+.3f}{star}")
    print(f"| {sweep.suite_label(name)} | {json.load(open(os.path.join(d, 'tuned_kl.json')))['kl']:g} | " + " | ".join(cells) + " |")
