"""Project-wide table: each diversity method on the tuned KL vs GRPO + tuned KL (held-out), per base.

    python3 scripts/tunedkl_table.py [--split heldout] > results/tunedkl_table.md

Cell: Δcoverage / Δpass@1 / Δpass@n, mean over 3 paired RL seeds; ** = |Δcoverage| >= 3 SE, * >= 2 SE.
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, split = sys.argv[:1], (sys.argv[2] if len(sys.argv) > 2 else "heldout")
import sweep

METHODS = ["novelty", "eigbase", "eiggrad", "unlikely", "fake", "gdw"]

def load(d):
    R = {}
    for f in glob.glob(os.path.join(d, "*_s[0-9].json")):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        r = json.load(open(f)); sm = r["rl"][split]["summary"]; n = r["args"]["n_eval"]
        R.setdefault(m, {})[int(s)] = np.array([sm["coverage"], sm["passk"]["1"], sm["passk"][str(n)]])
    return R

print(f"Δ vs GRPO + tuned KL ({split}); cell = Δcoverage / Δpass@1 / Δpass@n (n = 512); ** ≥ 3 SE, * ≥ 2 SE on Δcoverage\n")
print("| base | tuned KL | ref cov / p@1 / p@n | " + " | ".join(METHODS) + " |")
print("|---|---|---|" + "---|" * len(METHODS))
for name, _, d in sweep.SUITE_ORDERED:
    if not os.path.exists(os.path.join(d, "tuned_kl.json")):
        continue
    kl = json.load(open(os.path.join(d, "tuned_kl.json")))["kl"]
    R = load(d + "_kl"); ref = R["grpo"]
    rm = np.mean(list(ref.values()), 0)
    cells = []
    for m in METHODS:
        if m not in R:
            cells.append("—"); continue
        dd = np.array([R[m][s] - ref[s] for s in R[m] if s in ref])
        mu = dd.mean(0); se = dd.std(0, ddof=1) / np.sqrt(len(dd))
        star = "**" if abs(mu[0]) >= 3 * se[0] else ("*" if abs(mu[0]) >= 2 * se[0] else "")
        cells.append(f"{mu[0]:+.3f}{star} / {mu[1]:+.3f} / {mu[2]:+.3f}")
    print(f"| {sweep.suite_label(name)} | {kl:g} | {rm[0]:.2f} / {rm[1]:.2f} / {rm[2]:.2f} | " + " | ".join(cells) + " |")
