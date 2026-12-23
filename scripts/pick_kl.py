"""Pick the baseline KL for one base: GRPO + KL-to-base is the default reference for every comparison.

    python3 scripts/pick_kl.py results/sts/lethal_mid [--split val]

Candidates: grpo (KL 0) and every kl<v>_s*.json in the dir with all seeds. Rule (standing, Dec 19): the KL
with the best mean pass@k (mean over k = 1, 2, 4, ..., n) among those whose pass@1 is at most --max_drop
(default 2 points) below plain GRPO's, measured on --split. Use val where the runs evaluated it: the RL split (the
default, for older runs) rewards memorization (PLAN_memorization.md). Held-out is never used.
Writes <dir>/tuned_kl.json (with the pick the rule would make on each non-held-out split, "picks") and copies the winner's runs to <dir>_kl/grpo_s*.json as that dir's reference.
"""
import argparse, glob, json, os, re, shutil
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--split", default="rl")
p.add_argument("--max_drop", type=float, default=0.02, help="max pass@1 drop vs plain GRPO (absolute)")
a = p.parse_args()
cands, passk = {}, {}
for f in glob.glob(os.path.join(a.dir, "*_s[0-9].json")):
    m = re.fullmatch(r"(grpo|kl([\d.]+))_s(\d)\.json", os.path.basename(f))
    if not m:
        continue
    kl = float(m.group(2)) if m.group(2) else 0.0
    ev = json.load(open(f))["rl"]
    for sp in ev:
        if sp != "heldout":
            passk.setdefault(sp, {}).setdefault(kl, []).append(ev[sp]["summary"]["passk"])
    s = ev[a.split]["summary"]["passk"]
    cands.setdefault(kl, {})[int(m.group(3))] = (float(np.mean(list(s.values()))), f, s["1"])
p1_grpo = np.mean([x[2] for x in cands[0.0].values()])
rows = []
for kl, seeds in sorted(cands.items()):
    v = np.array([x[0] for x in seeds.values()])
    p1 = float(np.mean([x[2] for x in seeds.values()]))
    rows.append((v.mean(), kl, len(v), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan"), p1))
    ok = p1 >= p1_grpo - a.max_drop - 1e-9
    print(f"kl {kl:<5g} seeds {len(v)}  pass@1 {p1:.4f} ({p1 - p1_grpo:+.4f}{'' if ok else ', over the limit'})  "
          f"mean pass@k ({a.split}) {v.mean():.4f} ± {rows[-1][3]:.4f}")
full = [r for r in rows if r[2] >= 3 and r[4] >= p1_grpo - a.max_drop - 1e-9] or [r for r in rows if r[1] == 0.0]
best = max(full)
print(f"tuned KL: {best[1]:g}")


def rule(by_kl):
    """The same rule on another split, for the record."""
    sc = {kl: (np.mean([np.mean(list(p.values())) for p in ps]), np.mean([p["1"] for p in ps])) for kl, ps in by_kl.items()
          if len(ps) >= 3 or kl == 0.0}
    return max((v[0], kl) for kl, v in sc.items() if v[1] >= sc[0.0][1] - a.max_drop - 1e-9)[1]


picks = {sp: rule(v) for sp, v in passk.items()}
assert picks[a.split] == best[1]
print("pick by split:", picks)
out = a.dir.rstrip("/") + "_kl"
prev = os.path.join(a.dir, "tuned_kl.json")
if os.path.exists(prev) and json.load(open(prev))["kl"] != best[1] and os.path.isdir(out):
    old = json.load(open(prev))["kl"]
    stale = f"{out}_stale_kl{old:g}"
    shutil.rmtree(stale, ignore_errors=True)
    os.rename(out, stale)   # runs made with the old KL must not mix with the new reference
    print(f"tuned KL changed {old:g} -> {best[1]:g}: moved {out} to {stale}")
json.dump({"kl": best[1], "picks": picks, "criterion": f"max mean pass@k (k=1..n) s.t. pass@1 >= GRPO - {a.max_drop:g}; {a.split} split, mean over seeds",
           "table": [dict(kl=r[1], score=r[0], seeds=r[2], se=r[3], pass1=r[4]) for r in rows]},
          open(os.path.join(a.dir, "tuned_kl.json"), "w"), indent=1)
os.makedirs(out, exist_ok=True)
for s, (_, f, _) in cands[best[1]].items():
    shutil.copy(f, os.path.join(out, f"grpo_s{s}.json"))
