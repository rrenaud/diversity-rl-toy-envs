"""Compare base / GRPO / Q / novelty-GRPO runs that share the same base model.
usage: python3 compare.py name=file.json ...   (first file's 'base' is used as the base)"""
import json, sys
import numpy as np

def pk(c, n, k):
    c = np.asarray(c); o = np.ones(len(c))
    for i in np.flatnonzero(n - c >= k):
        o[i] = 1 - np.prod(1 - k / np.arange(n - c[i] + 1, n + 1))
    return o

runs = [a.split("=") for a in sys.argv[1:]]
data = {name: json.load(open(f)) for name, f in runs}
first = data[runs[0][0]]
n = first["args"]["n_eval"]
models = [("base", first["base"])] + [(name, d["rl"]) for name, d in data.items()]
ref = runs[0][0]  # paired comparisons against the first RL run
for split in ["C_heldout", "B_rltrain"]:
    print(f"\n== {split} ==")
    C = {m: np.array(r[split]["correct"]) for m, r in models}
    D = {m: np.array(r[split]["distinct"]) for m, r in models}
    mask = np.all([C[m] >= 32 for m in C], axis=0)
    print(f"{'model':10s} {'p@1':>6s} {'p@8':>6s} {'p@64':>6s} {'p@128':>6s} {'distinct':>8s} {'distinct|acc':>12s}  (matched-acc N={mask.sum()})")
    for m in C:
        line = f"{m:10s} " + " ".join(f"{pk(C[m], n, k).mean():6.3f}" for k in [1, 8, 64, 128])
        line += f" {D[m].mean():8.2f} {D[m][mask].mean():12.2f}"
        if m not in ("base", ref):
            d1 = pk(C[m], n, 1) - pk(C[ref], n, 1)
            d128 = pk(C[m], n, 128) - pk(C[ref], n, 128)
            dd = (D[m] - D[ref])[mask]
            se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
            line += (f"   vs {ref}: p@1 {d1.mean():+.3f}±{se(d1):.3f}  p@128 {d128.mean():+.3f}±{se(d128):.3f}"
                     f"  distinct|acc {dd.mean():+.2f}±{se(dd):.2f}")
        print(line)
