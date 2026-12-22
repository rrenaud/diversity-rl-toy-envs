"""Sanity checks for envs/progsyn and run_progsyn.py's exact metrics.

1. Enumerator vs an independent recursive evaluator (random programs) and brute-force solution sets.
2. Teacher-forced probability mass vs sampling, for a trained checkpoint: the summed probability of all
   programs that satisfy a spec should match the fraction of samples that do, and likewise per function.

  python3 envs/progsyn/legacy/check_progsyn.py checkpoints/progsyn_base_s8k.pt
"""
import os, random, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch

sys.argv = [sys.argv[0], "--base_ckpt", sys.argv[1] if len(sys.argv) > 1 else "checkpoints/progsyn_base_s8k.pt"]
src = open("envs/progsyn/legacy/run_progsyn.py").read().split("# ---------------- stage 1: SFT")[0]
exec(src)   # env, GPT, sample, seq_logprob
from envs.progsyn.legacy.env import OPS

P = env.P
def ev(toks, x):
    it = iter(toks)
    def go():
        t = next(it)
        if t == env.X: return x
        if t < env.C: return t
        a, b = go(), go()
        return {"+": (a + b) % P, "-": (a - b) % P, "*": (a * b) % P, "max": max(a, b)}[OPS[t - env.OP0]]
    return go()

bad = sum([ev(env.programs[i], x) for x in range(P)] != list(env.prog_vec[i])
          for i in random.Random(0).sample(range(len(env.programs)), 20000))
print(f"1. enumerator mismatches on 20000 random programs: {bad}")
for pb in env.heldout[:3]:
    pid, _ = env.solutions(pb)
    bf = {i for i, t in enumerate(env.programs) if all(ev(t, x) == y for x, y in zip(pb.xs, pb.ys))}
    print(f"   brute-force solution set matches: {bf == set(pid.tolist())} ({len(bf)} programs)")

model = GPT(d=args.d, L=args.layers)
model.load_state_dict(torch.load(args.base_ckpt, weights_only=False)["model"])
torch.manual_seed(0)
n = 8192
for pb in env.heldout[:4]:
    pid, fid = env.solutions(pb)
    lp = seq_logprob(model, [env.prompt(pb)] * len(pid), [list(env.programs[q]) + [EOS] for q in pid])
    mass = np.exp(lp).sum()
    gens = sample(model, [pb] * n)
    ids = [env.program_id(g) for g in gens]
    ok = [q for q in ids if q is not None and env.verify(pb, list(env.programs[q]) + [EOS])]
    frac = len(ok) / n
    se = np.sqrt(frac * (1 - frac) / n)
    # per-function: probability mass vs sample frequency for the most likely function
    fl = env.prog_func[pid]
    fm = {int(f): np.exp(lp[fl == f]).sum() for f in fid}
    top = max(fm, key=fm.get)
    ftop = sum(env.prog_func[q] == top for q in ok) / n
    print(f"2. spec {pb.xs}->{pb.ys}: teacher-forced mass {mass:.4f} vs sampled {frac:.4f} ±{se:.4f} | "
          f"top function mass {fm[top]:.4f} vs sampled {ftop:.4f}")
