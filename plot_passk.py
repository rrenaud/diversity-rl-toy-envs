"""Plot base vs RL pass@k with a paired-difference panel (SE over problems)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")

def pass_at_k(c, n, k):
    c = np.asarray(c); out = np.ones(len(c))
    for i in np.flatnonzero(n - c >= k):
        out[i] = 1.0 - np.prod(1.0 - k / np.arange(n - c[i] + 1, n + 1))
    return out

res = json.load(open(sys.argv[1])); out = sys.argv[2]
n = res["args"]["n_eval"]; ks = res["ks"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
for col, split in enumerate(["C_heldout", "B_rltrain"]):
    cb = np.array(res["base"][split]["correct"]); cr = np.array(res["rl"][split]["correct"])
    pb = np.array([pass_at_k(cb, n, k) for k in ks]); pr = np.array([pass_at_k(cr, n, k) for k in ks])
    ax = axes[0, col]
    ax.plot(ks, pb.mean(1), "o-", color="#4C72B0", label="base (SFT)")
    ax.plot(ks, pr.mean(1), "o-", color="#C44E52", label="after GRPO")
    ax.set_xscale("log", base=2); ax.set_ylabel("pass@k"); ax.grid(alpha=.3)
    db = np.mean(res["base"][split]["distinct"]); dr = np.mean(res["rl"][split]["distinct"])
    ax.set_title(f"{'held-out pairs' if col == 0 else 'RL-train pairs'} (N={len(cb)})\n"
                 f"distinct correct paths/problem: {db:.2f} → {dr:.2f}", fontsize=10)
    ax.legend(loc="lower right")
    d = pr - pb  # paired per-problem difference
    m = d.mean(1); se = d.std(1, ddof=1) / np.sqrt(d.shape[1])
    ax = axes[1, col]
    ax.axhline(0, color="k", lw=.8)
    ax.errorbar(ks, m, yerr=2 * se, fmt="o-", color="#55A868", capsize=3)
    ax.set_ylabel("RL − base (±2 SE)"); ax.set_xlabel("k"); ax.grid(alpha=.3)
    for k, mm, s in zip(ks, m, se): print(f"{split} k={k:4d} diff={mm:+.4f} se={s:.4f}")
fig.tight_layout(); fig.savefig(out, dpi=130)
print("saved", out)
