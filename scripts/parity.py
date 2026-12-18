"""Phase 0 check: a run through the new code vs the saved legacy (passk_graph.py) result.

    python3 scripts/parity.py results/v2/parity_grpo.json results/run1.json

Same base checkpoint and problems, so differences are eval noise plus RL-run randomness (the legacy and
new code draw different random numbers). Paired by problem; ± is SE over problems.
"""
import json, sys
import numpy as np

sys.path.insert(0, ".")
from core.eval import pass_at_k

new, old = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
n = new["args"]["n_eval"]; assert n == old["args"]["n_eval"]
for ns, os_ in [("heldout", "C_heldout"), ("rl", "B_rltrain")]:
    for stage in ["base", "rl"]:
        a, b = new[stage][ns], old[stage][os_]
        L = min(len(a["correct"]), len(b["correct"]))
        line = f"{ns:8s} {stage:4s}"
        for name, f in [("p@1", lambda c: pass_at_k(c, n, 1)), (f"p@{n}", lambda c: pass_at_k(c, n, n))]:
            x, y = f(np.array(a["correct"][:L])), f(np.array(b["correct"][:L]))
            d = x - y
            line += f" | {name} new {x.mean():.3f} old {y.mean():.3f} Δ {d.mean():+.3f}±{d.std(ddof=1)/np.sqrt(L):.3f}"
        x, y = np.array(a["distinct"][:L]), np.array(b["distinct"][:L]); d = x - y
        line += f" | distinct new {x.mean():.2f} old {y.mean():.2f} Δ {d.mean():+.2f}±{d.std(ddof=1)/np.sqrt(L):.2f}"
        print(line)
