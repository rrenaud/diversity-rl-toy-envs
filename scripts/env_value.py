"""How useful is each environment (base) as a benchmark for diversity methods, and what does it cost?

    python3 scripts/env_value.py [--split heldout] [--metric coverage|p1|p64|pn] > results/env_value.md

Per base, on the tuned-KL method sweep (<dir>_kl: grpo = GRPO + tuned KL, plus 6 methods, 3 paired seeds):
  F        two-way ANOVA (method + seed block) F for the method effect. ~1 = methods indistinguishable.
  spread   SD of method means / residual SD (effect size of the method factor, seeds-free).
  pairs    method pairs (of 21) separated at 3 SE on the paired difference.
  vsref    methods separated from the reference (GRPO + tuned KL) at 3 SE.
  W        Kendall's W: agreement of the 3 seeds' method rankings (1 = every seed ranks methods identically).
  seeds*   paired seeds needed to separate the median method from ref at 3 SE (18·2·MSE / d², d = median |Δ|, min 2).
  sec/run  GPU wall seconds per run (rl + eval), measured under the sweep's own --parallel contention.
  GPU-min* seeds* × 7 arms × sec/run: cost of a decisive 7-arm comparison on this base.
  dup      max Pearson r of this base's 6 Δ-vs-ref vector with a base from another env family (redundancy).
"""
import argparse, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="heldout")
ap.add_argument("--metric", default="coverage", choices=["coverage", "p1", "p64", "pn"])
a = ap.parse_args(); sys.argv = sys.argv[:1]
import sweep

ARMS = ["grpo", "novelty", "eigbase", "eiggrad", "unlikely", "fake", "gdw"]

def metric(r):
    sm = r["rl"][a.split]["summary"]
    if a.metric == "coverage": return sm["coverage"]
    if a.metric == "p1": return sm["passk"]["1"]
    if a.metric == "p64": return sm["passk"]["64"]
    return sm["passk"][str(r["args"]["n_eval"])]

def load(d):
    X, T = {}, []
    for f in glob.glob(os.path.join(d, "*_s[0-9].json")):
        m, s = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        r = json.load(open(f))
        if m in ARMS:
            X[(m, int(s))] = metric(r)
            t = r.get("timing", {}); T.append((t.get("rl", np.nan), t.get("eval", np.nan)))
    return X, np.array(T)

def family(n): return n.split("_")[0]

rows, deltas = [], {}
for name, _, d in sweep.SUITE_ORDERED:
    X, T = load(d + "_kl")
    seeds = sorted({s for (_, s) in X})
    seeds = [s for s in seeds if all((m, s) in X for m in ARMS)]
    if len(seeds) < 2: continue
    Y = np.array([[X[(m, s)] for s in seeds] for m in ARMS])  # arms × seeds
    k, n = Y.shape
    gm = Y.mean(); mm = Y.mean(1); sm = Y.mean(0)
    resid = Y - mm[:, None] - sm[None, :] + gm
    df_e = (k - 1) * (n - 1); mse = (resid ** 2).sum() / df_e
    F = n * ((mm - gm) ** 2).sum() / (k - 1) / mse
    spread = mm.std(ddof=1) / np.sqrt(mse)
    pairs = 0
    for i in range(k):
        for j in range(i + 1, k):
            dd = Y[i] - Y[j]; se = dd.std(ddof=1) / np.sqrt(n)
            pairs += abs(dd.mean()) >= 3 * se and se > 0
    dref = Y[1:] - Y[0]; mu = dref.mean(1); sd = dref.std(1, ddof=1)
    vsref = int(((np.abs(mu) >= 3 * sd / np.sqrt(n)) & (sd > 0)).sum())
    d_med = np.median(np.abs(mu))  # pooled paired-difference variance = 2 * residual MSE
    seeds_needed = max(2, int(np.ceil(18 * 2 * mse / max(d_med ** 2, 1e-12))))
    ranks = np.argsort(np.argsort(-Y, 0), 0) + 1  # arms × seeds
    Rs = ranks.sum(1); W = 12 * ((Rs - Rs.mean()) ** 2).sum() / (n ** 2 * (k ** 3 - k))
    sec = np.nanmean(T.sum(1)); rl_s, ev_s = np.nanmean(T, 0)
    deltas[name] = mu
    rows.append(dict(name=name, ref=mm[0], best=ARMS[1 + int(np.argmax(mu))], bestd=mu.max(), F=F, spread=spread,
                     pairs=pairs, vsref=vsref, W=W, seeds=seeds_needed, rl=rl_s, ev=ev_s, sec=sec,
                     gpumin=min(seeds_needed, 1e4) * k * sec / 60, nseed=n))

for r in rows:
    others = [np.corrcoef(deltas[r["name"]], v)[0, 1] for o, v in deltas.items() if family(o) != family(r["name"])]
    r["dup"] = np.nanmax(others) if others else np.nan

print(f"Environment value: {a.metric} on {a.split}, tuned-KL sweep (7 arms × {rows[0]['nseed']} paired seeds)\n")
print("| base | ref | best Δ (method) | F | spread | pairs/21 | vs ref/6 | W | seeds* | rl s | eval s | GPU-min* | dup r |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    s = f"{r['seeds']:.0f}" if r["seeds"] < 1e3 else ">1k"
    g = f"{r['gpumin']:.1f}" if r["seeds"] < 1e3 else "—"
    print(f"| {sweep.suite_label(r['name'])} | {r['ref']:.3f} | {r['bestd']:+.3f} ({r['best']}) | {r['F']:.1f} | {r['spread']:.1f} | "
          f"{r['pairs']} | {r['vsref']} | {r['W']:.2f} | {s} | {r['rl']:.0f} | {r['ev']:.0f} | {g} | {r['dup']:+.2f} |")

core = [r for r in rows if r["name"] in sweep.CORE_BASES]
print(f"\nCore suite ({', '.join(sweep.CORE_BASES)}): one decisive 7-arm comparison on all four ≈ "
      f"{sum(r['gpumin'] for r in core):.0f} GPU-min at the seeds* above; {sum(r['sec'] for r in core) * 7 * 3 / 60:.0f} GPU-min at 3 seeds.")
fams = sorted({family(n) for n in deltas})
print("\nCross-family agreement of method effects (mean Pearson r of Δ-vs-ref vectors, bases averaged per family):\n")
fv = {f: np.mean([v for n, v in deltas.items() if family(n) == f], 0) for f in fams}
print("| | " + " | ".join(fams) + " |\n|---|" + "---|" * len(fams))
for f in fams:
    print(f"| {f} | " + " | ".join(f"{np.corrcoef(fv[f], fv[g])[0, 1]:+.2f}" for g in fams) + " |")
