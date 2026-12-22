"""Table of program-synthesis results: base, then each run, with paired deltas vs a reference run.

  python3 compare_progsyn.py REF=results/progsyn_grpo.json NAME=results/x.json ...

The first NAME=path is the reference. ± is one standard error over held-out problems (one RL seed, so
it covers eval noise only, not seed-to-seed variance).
"""
import json, sys
import numpy as np

runs = [a.split("=", 1) for a in sys.argv[1:]]
R = {n: json.load(open(p)) for n, p in runs}
ref = runs[0][0]

def per_problem(res, which):
    r = res[which]; pp = r["per_problem"]; n = res["args"]["n_eval"]
    c, g = np.array(pp["correct"]), np.array(pp["gen"])
    def pk(cnt, k):
        out = np.ones(len(cnt))
        for i in np.flatnonzero(n - cnt >= k):
            out[i] = 1 - np.prod(1 - k / np.arange(n - cnt[i] + 1, n + 1))
        return out
    return {
        "pass@1": c / n * 100, "pass@64": pk(c, 64) * 100,
        "gen pass@1": g / n * 100, "gen pass@64": pk(g, 64) * 100, "gen pass@512": pk(g, 512) * 100,
        "syn cov": np.array(pp["syn_distinct"]) / np.array(pp["syn_n"]),
        "sem cov": np.array(pp["sem_distinct"]) / np.array(pp["sem_n"]),
        "spell/func": np.array([a / b if b else np.nan for a, b in zip(pp["syn_distinct"], pp["sem_distinct"])]),
        "syn KL": np.array(r["per_problem_kl"]["syn"]), "sem KL": np.array(r["per_problem_kl"]["sem"]),
    }

cols = ["pass@1", "pass@64", "gen pass@1", "gen pass@64", "gen pass@512", "syn cov", "sem cov", "spell/func", "syn KL", "sem KL"]
fmt = lambda c, v: f"{v:.1f}" if "pass" in c else f"{v:.2f}" if c in ("spell/func", "syn KL", "sem KL") else f"{v:.3f}"
base = per_problem(R[ref], "base")
refm = per_problem(R[ref], "rl")
print("| run | " + " | ".join(cols) + " |")
print("|---|" + "---|" * len(cols))
print("| base | " + " | ".join(fmt(c, np.nanmean(base[c])) for c in cols) + " |")
print(f"| {ref} | " + " | ".join(fmt(c, np.nanmean(refm[c])) for c in cols) + " |")
for name, _ in runs[1:]:
    m = per_problem(R[name], "rl")
    cells = []
    for c in cols:
        d = m[c] - refm[c]; d = d[np.isfinite(d)]
        se = d.std(ddof=1) / np.sqrt(len(d))
        cells.append(f"{'+' if d.mean() >= 0 else '−'}{fmt(c, abs(d.mean()))} ±{fmt(c, se)}")
    print(f"| Δ {name} | " + " | ".join(cells) + " |")
print("\npass columns in percent; gen = computes the hidden target on all of Z_P; spell/func = distinct correct "
      "programs per distinct correct function (problems with ≥1 correct); KL = KL(uniform ‖ model) on valid solutions.")
