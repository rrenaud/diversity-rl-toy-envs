"""Run scripts/thicket.py over envs x arms x budgets x seeds as a pool of parallel processes (like sweep.py).

    python3 scripts/thicket_sweep.py --device cuda --parallel 6 [--only_env latin_p17] [--smoke] [--dry_run]

Outputs: results/thicket/<env>/<arm>_st<steps>_s<seed>.json (base: base_s<seed>.json). Existing outputs are
skipped, so a sweep resumes. Exits non-zero if any run failed.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
COMMON = "--rl_lr 3e-4 --max_eval_problems 400 --K 8 --n_voter 16"
ENVS = {
    "latin_p17": "--env latin --base_ckpt checkpoints/tiny/latin/pass17.pt",
    "latin_p40": "--env latin --base_ckpt checkpoints/tiny/latin/pass40.pt",
    "sat_p15": "--env sat --base_ckpt checkpoints/tiny/sat/pass15.pt",
    "subset_p14": "--env subset --base_ckpt checkpoints/tiny/subset/pass14.pt",
    "queens_p15": "--env queens --base_ckpt checkpoints/tiny/queens/pass15.pt",
    "graph_weak": "--env graph_paths --n_nodes 200 --edge_p 0.03 --sft_frac 0.1 --min_dist 4 --base_ckpt checkpoints/weak0.pt",
}
# Breadth: more base-quality levels of the tiny tasks, and the StS lethal-puzzle rungs (held-out pass@1 0.155/0.294/0.489).
ENVS_BREADTH = {
    **{f"latin_p{q}": f"--env latin --base_ckpt checkpoints/tiny/latin/pass{q}.pt" for q in (25, 50, 60)},
    "subset_p25": "--env subset --base_ckpt checkpoints/tiny/subset/pass25.pt",
    **{f"queens_p{q}": f"--env queens --base_ckpt checkpoints/tiny/queens/pass{q}.pt" for q in (23, 41)},
    **{f"sts_{r}": f"--env sts_puzzles --data envs/sts_puzzles/data/lethal_v1 --base_ckpt checkpoints/sts/lethal_s{n}.pt"
       for r, n in {"lo": 750, "mid": 2000, "hi": 8000}.items()},
}
ENVS_ALL = {**ENVS, **ENVS_BREADTH}
BUDGETS = [400, 1600]
EARLY = [b // 8 for b in BUDGETS]   # single stopped at one member's budget (K=8): the early-stopping control
SEEDS = [0, 1, 2, 3, 4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only_env", default="")
    p.add_argument("--seeds", default="")
    p.add_argument("--breadth", action="store_true", help="run ENVS_BREADTH instead of ENVS")
    p.add_argument("--smoke", action="store_true", help="one tiny run per env x arm, into results/thicket_smoke")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    pool = ENVS_BREADTH if a.breadth else ENVS
    envs = {k: v for k, v in (ENVS_ALL if a.only_env else pool).items() if not a.only_env or k in a.only_env.split(",")}
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else ([0] if a.smoke else SEEDS)
    budgets = [BUDGETS[0]] if a.smoke else BUDGETS
    top = "results/thicket_smoke" if a.smoke else "results/thicket"
    jobs = []
    for seed in seeds:
        for e, ecfg in envs.items():
            os.makedirs(os.path.join(ROOT, top, e, "logs"), exist_ok=True)
            for arm in ["base", "single", "thicket", "clones"]:
                sts = [budgets[0]] if arm == "base" else budgets + (EARLY[:len(budgets)] if arm == "single" else [])
                for st in sts:
                    name = f"base_s{seed}" if arm == "base" else f"{arm}_st{st}_s{seed}"
                    out = os.path.join(top, e, name + ".json")
                    if os.path.exists(os.path.join(ROOT, out)):
                        continue
                    cmd = (f"{PY} scripts/thicket.py --arm {arm} --steps {st} {COMMON} {ecfg} --rl_seed {seed} "
                           f"--device {a.device} --threads {a.threads} --out {out}" + (" --smoke" if a.smoke else "")).split()
                    jobs.append((f"{e}/{name}", cmd, os.path.join(ROOT, top, e, "logs", name + ".log")))
    print(f"{len(jobs)} runs to do, {a.parallel} at a time", flush=True)
    if a.dry_run:
        for n, c, _ in jobs: print(n, " ".join(c))
        return
    progress = os.environ.get("CW_JOB_PROGRESS")
    running, failed, done, t0 = {}, [], 0, time.time()
    while jobs or running:
        while jobs and len(running) < a.parallel:
            n, c, log = jobs.pop(0)
            pr = subprocess.Popen(c, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
            running[pr.pid] = (n, pr)
        pid, status = os.wait()
        if pid not in running:
            continue
        n, pr = running.pop(pid)
        rc = os.waitstatus_to_exitcode(status); pr.returncode = rc
        done += 1
        if rc != 0: failed.append(n)
        print(f"[{time.time() - t0:6.0f}s] {n} exit {rc} ({done} done, {len(running)} running, {len(jobs)} queued)", flush=True)
        if progress:
            with open(progress, "a") as f:
                f.write(json.dumps({"t": time.time(), "step": done, "total": done + len(running) + len(jobs),
                                    "msg": f"{n} exit {rc}"}) + "\n")
    if failed:
        print("FAILED:", failed, flush=True); sys.exit(1)


if __name__ == "__main__":
    main()
