"""Adapter-thickets analogue on the toy envs: K policies RL-trained on disjoint shards and combined by voting,
vs one policy given the whole budget (Adapter Thickets, arXiv 2610.00991; small-scale LLM repro in
~/projects/adapter-thickets).

Members are full copies of the tiny base GPT (no LoRA: the model has 0.8M parameters), trained with the
plain GRPO of core/rl.py.

  single   one policy, --steps steps on the whole pool; sampled K*n times, split into K "voters"
  thicket  K policies, policy k trains --steps/K steps on shard k (pool[k::K])
  clones   K policies, all on shard 0, --steps/K steps each, different RL seeds
  base     the base model, sampled like single

Equal budget: every arm makes --steps * --rl_prompts * --group rollouts in total.

Per-problem metrics on the held-out split (n samples per voter, K voters):
  pass1     mean sample accuracy
  vote      plurality over all K*n canonical outputs; ties = expected accuracy of a uniform tie-break
  cov       any of the K*n samples correct
  distinct  distinct correct solutions among the K*n samples; solfrac = distinct / |solution set|
  rho       mean pairwise correlation across voters of per-problem error rates (as adapter-thickets/analyze.py)
Exact, from teacher-forced probabilities of every valid solution (no sampling noise):
  xpass1    mean over voters of P(valid)
  eff_mem   mean over voters of exp(H) of P(. | valid);  eff_mix  same for the voters' mixture
  jsd       H(mixture) - mean H(voter), on P(. | valid): how far apart the voters' solution distributions are
            (0 for single and base, whose voters are one model)

usage: python3 scripts/thicket.py --arm thicket --env latin --base_ckpt checkpoints/tiny/latin/pass17.pt \
           --rl_seed 0 --out results/thicket/x.json [--K 8 --steps 400 --pool 2048 --n_voter 16 ...]
Other flags go to core/rl.py's parser (e.g. --rl_lr, --rl_prompts, --group, --max_eval_problems).
"""
import argparse, copy, json, os, random, sys, time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import rl as R
from core.eval import gens_to_lists, rewards, sample, seq_logprob
from core.model import GPT, load_checkpoint
from envs.base import make_env


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["base", "single", "thicket", "clones"])
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--steps", type=int, default=400, help="single's steps; members get steps // K")
    p.add_argument("--pool", type=int, default=2048, help="RL problems shared out (rounded down to a multiple of K)")
    p.add_argument("--n_voter", type=int, default=16, help="eval samples per voter")
    p.add_argument("--smoke", action="store_true")
    a, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args, env_cfg = R.parse()
    if a.smoke:
        a.steps, a.pool, a.n_voter = 2 * a.K, 64 * a.K, 4
        args.max_eval_problems, args.rl_prompts = 16, 8
    return a, args, env_cfg


@torch.no_grad()
def voter_samples(model, env, problems, n, chunk_tokens=1 << 18):
    """Per problem: n (canonical, correct) pairs."""
    model.eval()
    seq_len = max(len(env.prompt(q)) for q in problems) + env.max_new
    per_chunk = max(1, chunk_tokens // (n * seq_len))
    out = []
    for i in range(0, len(problems), per_chunk):
        probs = problems[i:i + per_chunk]
        flat = [q for q in probs for _ in range(n)]
        p, g = sample(model, env, flat)
        gl = gens_to_lists(env, g)
        r = rewards(env, flat, p, g, gl).cpu().numpy()
        for j, q in enumerate(probs):
            out.append([(env.canonical(q, gl[j * n + k]), bool(r[j * n + k] > 0)) for k in range(n)])
    return out


def solution_logp(model, env, problems, sols):
    """Per problem: array of log P(solution) over env.solutions(problem)."""
    prompts, toks, owner = [], [], []
    for i, (q, S) in enumerate(zip(problems, sols)):
        for j, s in enumerate(S):
            for g in env.solution_tokens(q, s):
                prompts.append(env.prompt(q)); toks.append(g); owner.append((i, j))
    lp = seq_logprob(model, env, prompts, toks)
    per = [np.full(len(S), -np.inf) for S in sols]
    for (i, j), v in zip(owner, lp):
        per[i][j] = np.logaddexp(per[i][j], v)
    return per


def vote_score(comps):
    cnt, ok = Counter(), {}
    for c, y in comps:
        cnt[c] += 1; ok[c] = ok.get(c, False) or y
    top = max(cnt.values())
    win = [c for c, v in cnt.items() if v == top]
    return sum(ok[c] for c in win) / len(win)


def rho(E):
    cs = [np.corrcoef(E[:, i], E[:, j])[0, 1] for i in range(E.shape[1]) for j in range(i + 1, E.shape[1])
          if E[:, i].std() > 0 and E[:, j].std() > 0]
    return float(np.mean(cs)) if cs else float("nan")


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def evaluate(models, env, problems, K, n):
    """models: K policies, or one policy that stands in for all K voters."""
    sols = [env.solutions(q) for q in problems]
    if len(models) == 1:
        s = voter_samples(models[0], env, problems, K * n)
        samples = [[row[k * n:(k + 1) * n] for row in s] for k in range(K)]
        lps = solution_logp(models[0], env, problems, sols)
        lps = [lps] * K
    else:
        samples = [voter_samples(m, env, problems, n) for m in models]
        lps = [solution_logp(m, env, problems, sols) for m in models]
    rows = []
    for i, (q, S) in enumerate(zip(problems, sols)):
        comps = [c for k in range(K) for c in samples[k][i]]
        ok = {c for c, y in comps if y}
        P = np.array([np.exp(lps[k][i]) for k in range(K)])          # K x |S|
        pv = P.sum(1)
        cond = P / np.maximum(pv[:, None], 1e-300)
        mix = cond.mean(0)
        rows.append(dict(
            voter_acc=[float(np.mean([y for _, y in samples[k][i]])) for k in range(K)],
            vote=vote_score(comps), cov=float(len(ok) > 0), distinct=len(ok),
            solfrac=len(ok & set(S)) / len(S) if S else float("nan"),
            xpass1=float(pv.mean()), eff_mem=float(np.mean([np.exp(entropy(c)) for c in cond])),
            eff_mix=float(np.exp(entropy(mix))),
            jsd=float(entropy(mix) - np.mean([entropy(c) for c in cond]))))
    E = 1 - np.array([r["voter_acc"] for r in rows])
    summ = {k: float(np.nanmean([r[k] for r in rows])) for k in
            ["vote", "cov", "distinct", "solfrac", "xpass1", "eff_mem", "eff_mix", "jsd"]}
    summ["pass1"] = float(1 - E.mean())
    summ["rho"] = rho(E)
    summ["voter_pass1"] = (1 - E.mean(0)).tolist()
    return summ, rows


def main():
    a, args, env_cfg = parse()
    torch.set_num_threads(args.threads)
    R.seed_all(args.seed)
    env = make_env(args.env, args.seed, **env_cfg)
    cfg, sd = load_checkpoint(args.base_ckpt, args.device, {})
    base = GPT(**cfg).to(args.device); base.load_state_dict(sd); base.eval()
    K = a.K
    rl_all = list(env.splits["rl"])
    pool_n = min(a.pool, len(rl_all)) // K * K
    pool = random.Random(1000 + args.rl_seed).sample(rl_all, pool_n)   # partition varies with the seed
    member_steps = a.steps // K
    if a.arm == "single":
        plan = [(pool, a.steps, args.rl_seed)]
    elif a.arm == "thicket":
        plan = [(pool[k::K], member_steps, 100 * args.rl_seed + k) for k in range(K)]
    elif a.arm == "clones":
        plan = [(pool[0::K], member_steps, 100 * args.rl_seed + k) for k in range(K)]
    else:
        plan = []
    for shard, _, _ in plan:
        assert len(shard) >= args.rl_prompts, (len(shard), args.rl_prompts)
    print(f"arm {a.arm} env {args.env} K {K} pool {pool_n} plan {[(len(s), st, sd_) for s, st, sd_ in plan]}",
          flush=True)
    t0 = time.time()
    models, curves = [], []
    prog = os.environ.get("CW_JOB_PROGRESS")
    for mi, (shard, steps, seed) in enumerate(plan):
        senv = copy.copy(env)
        senv.splits = {**env.splits, "rl": shard}
        model = copy.deepcopy(base).train()
        R.seed_all(seed)
        args.rl_steps = steps
        rl = R.RL(model, base, senv, args)
        for step in range(steps):
            rl.step(step)
        curves.append(rl.log["rl_curve"])
        models.append(model.eval())
        if prog:
            with open(prog, "a") as f:
                f.write(json.dumps({"t": time.time(), "step": mi + 1, "total": len(plan), "msg": "member trained"}) + "\n")
    t1 = time.time()
    R.seed_all(10_000 + args.rl_seed)
    problems = env.splits["heldout"][: args.max_eval_problems]
    summ, rows = evaluate(models or [base], env, problems, K, a.n_voter)
    t2 = time.time()
    print(f"[{a.arm}] " + " ".join(f"{k}={v:.3f}" for k, v in summ.items() if not isinstance(v, list))
          + f" | train {t1 - t0:.0f}s eval {t2 - t1:.0f}s", flush=True)
    res = {"arm": a.arm, "K": K, "steps": a.steps, "member_steps": member_steps if a.arm in ("thicket", "clones") else a.steps,
           "pool": pool_n, "n_voter": a.n_voter, "args": vars(args), "env_cfg": env_cfg,
           "summary": summ, "rows": rows, "rl_curves": curves, "timing": {"train": t1 - t0, "eval": t2 - t1}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    json.dump(res, open(tmp, "w")); os.replace(tmp, args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
