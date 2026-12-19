"""Summarize results/thicket/<env>/*.json: mean +- SE over seeds per env x arm x budget, and paired
(same-seed) differences thicket - single and thicket - clones.

    python3 scripts/thicket_summary.py [--root results/thicket] [--json out.json]
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np

KEYS = ["vote", "pass1", "cov", "distinct", "rho", "eff_mem", "eff_mix", "jsd"]


def load(root):
    D = defaultdict(dict)   # (env, arm, steps) -> seed -> summary
    for f in glob.glob(os.path.join(root, "*", "*.json")):
        env = os.path.basename(os.path.dirname(f))
        m = re.match(r"(base|single|thicket|clones)(?:_st(\d+))?_s(\d+)\.json$", os.path.basename(f))
        if not m:
            continue
        arm, st, seed = m.group(1), int(m.group(2) or 0), int(m.group(3))
        D[(env, arm, st)][seed] = json.load(open(f))["summary"]
    return D


def ms(xs):
    xs = np.array(xs, float)
    return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float("nan"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/thicket")
    p.add_argument("--json", default="")
    a = p.parse_args()
    D = load(a.root)
    out = {"cells": [], "diffs": []}
    envs = sorted({k[0] for k in D})
    budgets = sorted({k[2] for k in D if k[2]})
    hdr = f"{'env':12s} {'arm':8s} {'steps':>5s} {'n':>2s} " + " ".join(f"{k:>13s}" for k in KEYS)
    print(hdr)
    for e in envs:
        for arm, st in [("base", 0)] + [(a_, b) for b in budgets for a_ in ("single", "thicket", "clones")]:
            c = D.get((e, arm, st))
            if not c:
                continue
            row = {"env": e, "arm": arm, "steps": st, "n": len(c)}
            cells = []
            for k in KEYS:
                m, s = ms([c[sd][k] for sd in c])
                row[k] = [m, s]
                cells.append(f"{m:7.3f}±{s:5.3f}")
            out["cells"].append(row)
            print(f"{e:12s} {arm:8s} {st:5d} {len(c):2d} " + " ".join(cells))
        print()
    print("paired differences (same seed), mean ± SE; * = |mean| > 2 SE")
    for e in envs:
        for st in budgets:
            for other, ost in (("single", st), ("single", st // 8), ("clones", st)):
                t, o = D.get((e, "thicket", st), {}), D.get((e, other, ost), {})
                seeds = sorted(set(t) & set(o))
                if len(seeds) < 2:
                    continue
                row = {"env": e, "steps": st, "vs": f"{other}_st{ost}", "n": len(seeds)}
                cells = []
                for k in ("vote", "pass1", "cov", "distinct", "rho"):
                    m, s = ms([t[sd][k] - o[sd][k] for sd in seeds])
                    row[k] = [m, s]
                    cells.append(f"{k} {m:+.3f}±{s:.3f}{'*' if abs(m) > 2 * s else ' '}")
                out["diffs"].append(row)
                print(f"{e:12s} st{st:<5d} thicket-{other}@{ost:<5d} n={len(seeds)}  " + "  ".join(cells))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
