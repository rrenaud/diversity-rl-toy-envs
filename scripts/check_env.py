"""Memorization gate for a new environment or base, before any diversity bonus is run on it (PLAN_memorization.md).

    python3 scripts/check_env.py --base latin_p60 queens_p23            # bases registered in sweep.py ("all" = every one)
    python3 scripts/check_env.py --name myenv --bigger "--rl_pool 8000" -- --env myenv --base_ckpt x.pt --rl_lr 3e-4
    python3 scripts/check_env.py --base all --stages 1 --device cpu     # paper checks only, no model

Stage 1, paper:  draws per RL prompt (steps x prompts per step / pool) <= 1; RL / held-out / val disjoint, val present;
                 how often the env's own SFT sampler emits RL or unseen (held-out + val) prompts.
Stage 2, base:   exact pass@1 on RL prompts minus unseen prompts <= 0.03 before any RL (SFT leakage).
Stage 3, pilot:  plain GRPO x 3 seeds at the planned pool and at a second pool, no bonuses.
                 gap: how much RL widens the RL-minus-unseen pass@1 gap, planned pool, <= 0.05
                 collapse: coverage lost on unseen problems at the pool with fewer repeats >= 0.10. That pool must itself have
                 <= 2 draws per prompt, or memorization can't be ruled out as the cause.
                 share: 1 - (loss with few repeats / loss with many) <= 0.5, else most of the collapse is memorization.
The second pool: planned pool with few repeats -> a small one (~13 draws per prompt, --rl_subset); planned pool with many
repeats -> a larger one, which only the env can supply (--bigger, extra env flags). Without it collapse stays "unclear".

A value over a limit FAILS only if it is also more than 2 SE from 0, otherwise it is "unclear". The limits are judgment calls
from the Phase 1/2 runs. GRPO runs with identical settings in results/mem and results/progsyn_mem are reused; new ones go to
results/env_check. Writes report.md and report.json there. Exit code: 0 all pass, 1 a check failed or is unclear, 2 a run crashed.
"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import numpy as np
import torch

import sweep
from core import rl as core_rl
from core.eval import exact_metrics
from core.model import GPT, load_checkpoint
from envs.base import make_env

LIM = dict(draws=1.0, sft_hits=0.001, base_gap=0.03, growth=0.05, loss=0.10, low_draws=2.0, share=0.5)
SMALL_DRAWS = 12.8           # repeats in the small contrast pool (latin_p60's 1,000-prompt cell)
POOL_KEYS = {"n_rl", "rl_pool"}   # env options that set the pool: runs are matched on the resulting pool size instead
RUN_KEYS = {"rl_seed", "device", "threads", "out", "save_model", "rl_subset"}
SEEDS = (0, 1, 2)
PASS, FAIL, UNCLEAR = "pass", "FAIL", "unclear"


def registry():
    """name -> (flags, flags for a larger pool, dirs with older runs)."""
    out = {n: (c, "", f"results/mem/{n}") for n, (c, _) in sweep.MEM2_BASES.items()}
    out.update({n: (c + sweep.MEM_EVAL, "--rl_pool 8000", f"results/progsyn_mem/{n}") for n, c in sweep.MEM_BASES.items()})
    return out


def parse_flags(flags):
    """train.py's own parser on a flag string -> (args, env options)."""
    old, sys.argv = sys.argv, ["train.py", *flags.split()]
    try:
        return core_rl.parse()
    finally:
        sys.argv = old


def limit(v, se, lim):
    """Status of an 'at most lim' check."""
    return PASS if v <= lim else FAIL if v > 2 * se else UNCLEAR


# ---------------- stage 1 ----------------
def paper(env, a, n_sft):
    S = env.splits
    key = lambda q: tuple(env.prompt(q))
    rl, held, val = ({key(q) for q in S.get(s, [])} for s in ("rl", "heldout", "val"))
    unseen, need = held | val, a.rl_steps * a.rl_prompts
    draws = need / len(S["rl"])
    rng = __import__("random").Random(0)
    sft = [tuple(env.sft_sequence(rng)[0]) for _ in range(n_sft)]
    hit_rl, hit_un = (float(np.mean([p in s for p in sft])) for s in (rl, unseen))
    overlap = len(rl & unseen) + len(held & val)
    checks = [("draws per prompt", draws, None, PASS if draws <= LIM["draws"] else FAIL,
               "" if draws <= LIM["draws"] else f"pool {len(S['rl']):,}; needs {need:,}"),
              ("splits disjoint", overlap, None, PASS if overlap == 0 and val else FAIL,
               "" if val else "no val split"),
              ("SFT sampler hits RL prompts", hit_rl, None, PASS if hit_rl <= LIM["sft_hits"] else UNCLEAR,
               "" if hit_rl <= LIM["sft_hits"] else "stage 2 measures the effect"),
              ("SFT sampler hits unseen prompts", hit_un, None, PASS if hit_un <= LIM["sft_hits"] else FAIL,
               "" if hit_un <= LIM["sft_hits"] else "a base trained with this sampler sees the test prompts")]
    return draws, checks


# ---------------- stage 2 ----------------
def exact_p1(model, env, problems, chunk=100):
    out = []
    for i in range(0, len(problems), chunk):   # chunks bound memory when a problem has thousands of solution strings
        out += exact_metrics(model, env, problems[i:i + chunk])[0]["logp_valid"]
    return np.exp(np.array(out))


def base_gap(env, a, device, cap):
    default = dict(vocab=env.vocab, max_len=env.max_len, d=a.d, h=a.heads, L=a.layers)   # older checkpoints lack a config
    cfg, sd = load_checkpoint(os.path.join(ROOT, a.base_ckpt), device, default)
    m = GPT(**cfg).to(device); m.load_state_dict(sd)
    un = (env.splits["heldout"] + env.splits.get("val", []))[:cap]
    x, y = exact_p1(m, env, env.splits["rl"][:cap]), exact_p1(m, env, un)
    del m, sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # the pilots share this GPU with the parent process
    gap, se = x.mean() - y.mean(), float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)))
    return [("base gap", float(gap), se, limit(gap, se, LIM["base_gap"]),
             f"pass@1 {x.mean():.3f} on {len(x)} RL, {y.mean():.3f} on {len(y)} unseen")]


# ---------------- stage 3 ----------------
def matches(path, a, env_cfg, pool, seed):
    """Is the run at path plain training with exactly these settings (pool compared by size)?"""
    d = json.load(open(path))
    strip = lambda c: {k: v for k, v in c.items() if k not in POOL_KEYS}
    return (d["rl_pool"] == pool and d["args"]["rl_seed"] == seed and strip(d["env_cfg"]) == strip(env_cfg)
            and all(d["args"].get(k, v) == v for k, v in vars(a).items() if k not in RUN_KEYS))


def pilot_runs(name, flags, pool, old_dir, out_root):
    """[(path, command or None if the run exists)] for the 3 seeds of one cell."""
    a, env_cfg = parse_flags(flags)
    runs = []
    for s in SEEDS:
        new = f"{out_root}/{name}/p{pool}/grpo_s{s}.json"
        cand = [new] + [os.path.relpath(p, ROOT) for p in sorted(glob.glob(f"{ROOT}/{old_dir}/*/grpo_s{s}.json"))] if old_dir else [new]
        cand = [c for c in cand if not os.path.dirname(c).endswith("_kl") and os.path.exists(os.path.join(ROOT, c))]
        hit = next((c for c in cand if matches(os.path.join(ROOT, c), a, env_cfg, pool, s)), None)
        runs.append((hit, None) if hit else (new, f"{flags} --rl_seed {s} --out {new}"))
    return runs


def cell(paths):
    """Gap growth and coverage loss of one pool, over seeds; unseen = held-out + val."""
    D = [json.load(open(os.path.join(ROOT, p))) for p in paths]
    n = D[0]["args"]["n_eval"]
    un = [s for s in ("heldout", "val") if s in D[0]["rl"]]
    col = lambda ev, splits, k: np.concatenate([np.array(ev[s][k], float) for s in splits])
    d = {g: np.stack([(col(x["rl"], sp, "correct") - col(x["base"], sp, "correct")) / n for x in D])   # seeds x problems
         for g, sp in (("rl", ["rl"]), ("un", un))}
    by_seed = d["rl"].mean(1) - d["un"].mean(1)
    se = np.sqrt(by_seed.var(ddof=1) / len(D) + sum(v.mean(0).var(ddof=1) / v.shape[1] for v in d.values()))
    p1 = lambda sp, w: float(np.mean([col(x[w], sp, "correct").mean() / n for x in D]))
    cov = lambda w: np.stack([col(x[w], un, "coverage") for x in D])
    lost = np.nanmean(cov("base") - cov("rl"), 1)
    lp = np.nanmean(cov("base") - cov("rl"), 0)
    return dict(growth=float(by_seed.mean()), growth_se=float(se), p1_rl=p1(["rl"], "rl"), p1_unseen=p1(un, "rl"),
                cov_base=float(np.nanmean(cov("base"))), cov=float(np.nanmean(cov("rl"))), loss=float(lost.mean()),
                loss_se=float(np.sqrt(lost.var(ddof=1) / len(D) + np.nanvar(lp, ddof=1) / np.isfinite(lp).sum())))


def judge_pilot(cells):
    """cells: [(role, pool, draws, stats)], planned first."""
    c = cells[0][3]
    checks = [("gap added by RL", c["growth"], c["growth_se"], limit(c["growth"], c["growth_se"], LIM["growth"]),
               f"pass@1 {c['p1_rl']:.3f} RL, {c['p1_unseen']:.3f} unseen")]
    low = min(cells, key=lambda x: x[2])
    L = low[3]
    note = f"coverage {L['cov_base']:.3f} -> {L['cov']:.3f} at pool {low[1]:,} ({low[2]:.1f} draws)"
    if L["loss"] < LIM["loss"]:
        st = FAIL if L["loss"] + 2 * L["loss_se"] < LIM["loss"] else UNCLEAR
        note += "; too little to test bonuses on"
    elif low[2] > LIM["low_draws"]:
        st, note = UNCLEAR, note + "; no low-repeat pool to rule out memorization"
    else:
        st = PASS if L["loss"] - 2 * L["loss_se"] > 0 else UNCLEAR
    checks.append(("coverage lost with few repeats", L["loss"], L["loss_se"], st, note))
    high = max(cells, key=lambda x: x[2])
    if high is not low and high[3]["loss"] >= LIM["loss"]:
        sh = 1 - L["loss"] / high[3]["loss"]
        checks.append(("share of loss from repeats", sh, None, PASS if sh <= LIM["share"] else FAIL,
                       f"loss {high[3]['loss']:.3f} at {high[2]:.1f} draws"))
    return checks


# ---------------- driver ----------------
def run_all(jobs, a):
    t0, bad = time.time(), []

    def one(job):
        out, flags = job
        log = os.path.join(ROOT, os.path.splitext(out)[0] + ".log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "train.py", *flags.split(), "--device", a.device, "--threads", str(a.threads)],
                                cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"[{time.time() - t0:5.0f}s] {out} exit {rc}", flush=True)
        if rc:
            bad.append(out)
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(one, jobs))
    return bad


def fmt(v, se):
    return ("0" if v == 0 else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}") + (f" ±{se:.3f}" if se is not None else "")


def main():
    argv, extra = sys.argv[1:], ""
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], " ".join(argv[i + 1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", nargs="+", default=[], help="names from sweep.py, or 'all'; flags after -- are added to each")
    p.add_argument("--name", default="", help="label for an unregistered env, whose train.py flags follow --")
    p.add_argument("--bigger", default="", help="env flags giving a larger RL pool, for --name")
    p.add_argument("--stages", default="1,2,3")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--n_sft", type=int, default=20000, help="SFT sequences sampled in stage 1")
    p.add_argument("--n_base", type=int, default=1000, help="problems per side in stage 2")
    p.add_argument("--no_reuse", action="store_true", help="ignore older runs")
    p.add_argument("--out", default="results/env_check")
    a = p.parse_args(argv)
    stages, reg = set(a.stages.split(",")), registry()
    if a.name:
        todo = {a.name: (extra, a.bigger, "")}
    else:
        names = list(reg) if a.base == ["all"] else a.base
        if not names or set(names) - set(reg):
            p.error(f"--base must name registered bases: {' '.join(reg)}")
        todo = {n: (f"{reg[n][0]} {extra}".strip(), reg[n][1], reg[n][2]) for n in names}
    torch.set_num_threads(a.threads)
    res, jobs, crashed = {}, [], []
    for n, (flags, bigger, old) in todo.items():
        have = parse_flags(flags)[0]
        if "--eval_splits" not in flags: flags += " --eval_splits heldout,rl,val"
        if "--n_eval" not in flags: flags += " --n_eval 512"
        ar, cfg = parse_flags(flags)
        env = make_env(ar.env, ar.seed, **cfg)
        if ar.rl_subset:
            env.splits["rl"] = env.splits["rl"][: ar.rl_subset]
        pool, need = len(env.splits["rl"]), ar.rl_steps * ar.rl_prompts
        r = res[n] = dict(pool=pool, draws=need / pool, checks=[], flags=flags)
        if "1" in stages:
            r["checks"] += paper(env, ar, a.n_sft)[1]
        if stages & {"2", "3"}:
            assert have.base_ckpt, "stages 2 and 3 need --base_ckpt (trained by train.py's SFT if the file is missing)"
            # trains the base if needed and caches its eval, so parallel runs don't each repeat it
            bad = run_all([(f"{a.out}/{n}/base", f"{flags} --sft_only")], a)
            if bad:
                crashed += bad; continue
        if "2" in stages:
            r["checks"] += base_gap(env, ar, a.device, a.n_base)
        if "3" in stages:
            r["cells"] = [("planned", pool, flags)]
            if r["draws"] <= LIM["draws"]:
                small = max(ar.max_eval_problems, ar.rl_prompts, round(need / SMALL_DRAWS))
                if small <= pool / 2:   # otherwise the pools are too alike to compare
                    r["cells"].append(("small", small, f"{flags} --rl_subset {small}"))
            elif bigger:
                f2 = f"{flags} {bigger}"
                big = len(make_env(ar.env, ar.seed, **parse_flags(f2)[1]).splits["rl"])
                if big > pool:
                    r["cells"].append(("large", big, f2))
            r["runs"] = [pilot_runs(n, f, sz, "" if a.no_reuse else old, a.out) for _, sz, f in r["cells"]]
            jobs += [j for c in r["runs"] for j in c if j[1]]
        print(f"{n}: pool {pool:,}, {r['draws']:.1f} draws; stages 1-2: "
              + (", ".join(f"{c[0]} {fmt(c[1], c[2])} {c[3]}" for c in r["checks"]) or "skipped"), flush=True)
    if "3" in stages:
        print(f"{len(jobs)} pilot runs to do, {a.parallel} at a time", flush=True)
        crashed += run_all(jobs, a)
        for n, r in res.items():
            if "runs" not in r or any(p in crashed for c in r["runs"] for p, _ in c):
                r["checks"].append(("pilot", 0, None, UNCLEAR, "a run crashed, see its .log")); continue
            need = r["draws"] * r["pool"]
            r["cells"] = [(role, sz, need / sz, cell([p for p, _ in c])) for (role, sz, _), c in zip(r["cells"], r["runs"])]
            r["checks"] += judge_pilot(r["cells"])
    for r in res.values():
        st = [c[3] for c in r["checks"]]
        r["verdict"] = FAIL if FAIL in st else UNCLEAR if UNCLEAR in st else PASS
    write_report(res, os.path.join(ROOT, a.out), a.stages)
    if crashed:
        print("CRASHED:", crashed); sys.exit(2)
    sys.exit(0 if all(r["verdict"] == PASS for r in res.values()) else 1)


def write_report(res, out, stages):
    os.makedirs(out, exist_ok=True)
    L = ["# Environment check: memorization", "", f"Generated by scripts/check_env.py, stages {stages}. Limits: "
         + ", ".join(f"{k} {v:g}" for k, v in LIM.items()) + ".", "",
         "| base | pool | draws | verdict | not passed |", "|---|---|---|---|---|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['pool']:,} | {r['draws']:.1f} | {r['verdict']} | "
                 + "; ".join(f"{c[0]} {fmt(c[1], c[2])}" + (" (unclear)" if c[3] == UNCLEAR else "") for c in r["checks"] if c[3] != PASS) + " |")
    for n, r in res.items():
        L += ["", f"## {n}", "", "| check | value | status | detail |", "|---|---|---|---|"]
        L += [f"| {c[0]} | {fmt(c[1], c[2])} | {c[3]} | {c[4]} |" for c in r["checks"]]
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "report.md"), "w").write(text)
    json.dump(res, open(os.path.join(out, "report.json"), "w"), indent=1)
    print("\n" + text.split("\n## ")[0], f"\nwrote {os.path.relpath(out, ROOT)}/report.md", flush=True)


if __name__ == "__main__":
    main()
