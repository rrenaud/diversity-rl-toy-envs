"""Collect every sweep run into one long-format table for the benchmarks page: results/report/bench.json.

One row per (task, base, method, RL seed) with held-out metrics, plus one entry per base model.

    python3 results/report/build_bench.py
"""
import datetime, glob, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# Each base dir <d> holds plain-GRPO runs plus the KL grid (kl<v>); <d>_kl holds every method rerun on top of the
# tuned KL (scripts/pick_kl.py), with grpo_s*.json = the winning KL run. *_kl_stale_* dirs are superseded picks.
DIRS = ["results/phase1_graph_weak", "results/phase1_graph_weak_kl", "results/phase3_*", "results/phase4/*", "results/phase6/*", "results/sts/*"]
TASK = {"graph_paths": "Graph paths", "graph_paths_easy": "Graph paths, easier pairs", "sat": "3-SAT", "subset": "Subset sum", "latin": "Latin square",
        "queens": "10-queens", "sts_puzzles": "StS2 lethal puzzles"}
FAMILY = {"grpo": "GRPO", "novelty": "Novelty", "eigbase": "LOO-Eigen (base states)",
          "eiggrad": "LOO-Eigen (gradients)", "unlikely": "Unlikeliness", "fake": "Fake reward",
          "gdw": "Grad-distance weight", "novelty_core": "Novelty (core-reduced distance)", "kl": "GRPO + KL to base", "softq": "Soft Q"}


def method_of(stem):
    """'novelty_x2' -> (novelty, 2); 'kl0.05' -> (kl, 0.05); 'grpo' -> (grpo, 1)."""
    m = re.fullmatch(r"kl([\d.]+)", stem)
    if m:
        return "kl", float(m.group(1))
    if stem.startswith("softq"):
        return "softq", 1
    m = re.fullmatch(r"(.+)_x(\d+)", stem)
    return (m.group(1), int(m.group(2))) if m else (stem, 1)


def task_of(d):
    """Graph runs on the strong base use another task setup (min_dist 3, sft_frac 0.25): a separate task."""
    t = d["args"]["env"]
    return "graph_paths_easy" if t == "graph_paths" and d["env_cfg"].get("min_dist") == 3 else t


def base_of(args):
    p = os.path.basename(args["base_ckpt"])
    if args["env"] == "graph_paths":
        if p.startswith("base1"):
            return "strong"
        m = re.search(r"_s(\d+)", p)
        return f"sft{m.group(1) if m else 1500}"      # weak0.pt = 1500 SFT steps
    if args["env"] == "sts_puzzles":
        return "sft" + re.search(r"_s(\d+)", p).group(1)
    return "p" + re.search(r"pass(\d+)", p).group(1)


def metrics(s, ks):
    return {"passk": [s["passk"][str(k)] for k in ks], "coverage": s["coverage"], "kl": s["kl_uniform"],
            "distinct": s["distinct"], "eff": s["eff_solutions"], "exact_pass1": s["exact_pass1"]}


ks, bases, runs, tuned, plain_dirs = None, {}, [], {}, {}
for pat in DIRS:
    for dd in sorted(glob.glob(os.path.join(ROOT, pat))):
        if not os.path.isdir(dd) or "_stale" in dd or dd.endswith("/probe"):
            continue
        regime = "tkl" if dd.endswith("_kl") else "plain"
        for f in sorted(glob.glob(os.path.join(dd, "*_s[0-9].json"))):
            stem, seed = re.fullmatch(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
            d = json.load(open(f))
            if d["args"]["n_eval"] != 512:
                continue
            ks = ks or d["ks"]
            task, base = task_of(d), base_of(d["args"])
            key = f"{task}/{base}"
            if key not in bases:
                bases[key] = {"task": task, "task_label": TASK[task], "base": base,
                              **metrics(d["base"]["heldout"]["summary"], ks)}
            if regime == "plain":
                plain_dirs[key] = dd
            elif key not in tuned:
                tuned[key] = json.load(open(os.path.join(dd[:-3], "tuned_kl.json")))["kl"]
            fam, w = method_of(stem)
            runs.append({"task": task, "base": base, "regime": regime, "method": stem, "family": fam, "family_label": FAMILY[fam],
                         "weight": w, "seed": int(seed), **metrics(d["rl"]["heldout"]["summary"], ks),
                         "curve": [[c[0], c[2]] for c in d.get("rl_curve", [])]})
for key, v in tuned.items():
    bases[key]["tuned_kl"] = v

# Benchmark suite of each base (scripts/sweep.py CORE_BASES): "core" bases lead every table on the page.
import shlex, sys
sys.path.insert(0, os.path.join(ROOT, "scripts")); _argv, sys.argv = sys.argv, sys.argv[:1]
import sweep
sys.argv = _argv
for name, common, _ in sweep.TUNEDKL_BASES:
    a = dict(zip(*[iter(shlex.split(common))] * 2))
    key = f"{a['--env']}/{base_of({'env': a['--env'], 'base_ckpt': a['--base_ckpt']})}"
    if key == "graph_paths/strong": key = "graph_paths_easy/strong"
    if key in bases:
        bases[key]["suite"] = "core" if name in sweep.CORE_BASES else "backup"
        bases[key]["suite_order"] = sweep.CORE_BASES.index(name) if name in sweep.CORE_BASES else None


# Matched-pass@1 test (same as scripts/frontier_all.py): coverage gap of each method-on-tuned-KL seed above the
# Pareto frontier of the KL grid's seed means (GRPO = KL 0), interpolated at that seed's pass@1, end value outside.
def frontier_fn(pts):
    eff = sorted(p for p in pts if not any((q[0] >= p[0] and q[1] > p[1]) or (q[0] > p[0] and q[1] >= p[1]) for q in pts))
    xs, ys = [p[0] for p in eff], [p[1] for p in eff]
    def f(x):
        if x <= xs[0]: return ys[0]
        if x >= xs[-1]: return ys[-1]
        i = next(j for j in range(1, len(xs)) if xs[j] >= x)
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return f, eff


frontier = []
for key in tuned:
    task, base = key.split("/")
    grid = {}
    for r in runs:
        if r["task"] == task and r["base"] == base and r["regime"] == "plain" and r["family"] in ("grpo", "kl"):
            grid.setdefault(0.0 if r["family"] == "grpo" else r["weight"], []).append((r["passk"][0], r["coverage"]))
    pts = [(sum(p for p, _ in v) / len(v), sum(c for _, c in v) / len(v)) for v in grid.values()]
    f, eff = frontier_fn(pts)
    by = {}
    for r in runs:
        if r["task"] == task and r["base"] == base and r["regime"] == "tkl" and r["family"] not in ("grpo", "softq"):
            by.setdefault(r["method"], []).append(r["coverage"] - f(r["passk"][0]))
    frontier.append({"task": task, "base": base, "tuned_kl": tuned[key],
                     "grid": sorted([k, *p] for k, p in zip(grid, pts)), "eff": eff,
                     "gaps": {m: g for m, g in by.items()}})

json.dump({"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "ks": ks, "bases": bases, "runs": runs, "frontier": frontier, "tasks": TASK, "families": FAMILY},
          open(os.path.join(HERE, "bench.json"), "w"))
from collections import Counter
print(len(runs), "runs;", len(bases), "bases:", sorted(bases))
print(Counter((r["task"], r["base"], r["regime"]) for r in runs))
