"""Phase 2 check: the shipped tiny-passk-tasks bases, evaluated through envs/tiny_tasks + core/eval, vs the
package's own summary.json (same 1024 held-out prompts x 16 samples at T=1).

    python3 scripts/check_tiny_bases.py [--device cuda] [--pkg tiny-passk-tasks]
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch

from core.eval import eval_split
from core.model import GPT, load_checkpoint
from envs.base import make_env

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu")
p.add_argument("--pkg", default="tiny-passk-tasks")
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
for task in ["sat", "subset", "latin", "queens"]:
    env = make_env(task, 0)
    summ = json.load(open(f"{a.pkg}/checkpoints/{task}/summary.json"))
    for rec in summ["selected"]:
        path = f"{a.pkg}/checkpoints/{task}/{rec['file']}"
        cfg, sd = load_checkpoint(path, a.device)
        m = GPT(**cfg).to(a.device); m.load_state_dict(sd)
        d = eval_split(m, env, env.splits["heldout"] + env.splits["val"], 16)
        c, nd = np.array(d["correct"]), np.array(d["distinct"])
        ns = np.array(d["n_solutions"])
        p1 = c / 16
        print(f"{task:7s} {rec['file']:18s} pass@1 {p1.mean():.3f}±{p1.std(ddof=1)/np.sqrt(len(p1)):.3f} "
              f"(pkg {rec['pass1']:.3f}±{rec['pass1_se']:.3f})  exact {np.mean(np.exp(d['logp_valid'])):.3f}  "
              f"pass@16 {(c > 0).mean():.3f} (pkg {rec['pass_at_16']:.3f})  distinct/16 {nd.mean():.2f} "
              f"(pkg {rec['distinct_correct_of16']:.2f})  coverage {(nd / ns).mean():.3f} (pkg {rec['coverage']:.3f})  "
              f"median sols {np.median(ns):.0f} (pkg {rec['median_solutions']:.0f})", flush=True)
