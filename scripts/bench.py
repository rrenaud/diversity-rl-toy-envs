"""Time the parts of an RL step and of eval on a device, for the graph env on the strong base.

    python3 scripts/bench.py --device cuda
    python3 scripts/bench.py --device cpu --threads 2
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import torch.nn.functional as F

from core.eval import eval_split, gens_to_lists, prompts_tensor
from core.model import GPT
from envs.base import make_env

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--threads", type=int, default=2)
a = p.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device(a.device)
env = make_env("graph_paths", 0, n_nodes=200, edge_p=0.03, sft_frac=0.25, min_dist=3)
m = GPT(env.vocab, env.max_len).to(dev)
m.load_state_dict(torch.load("checkpoints/base1.pt", weights_only=False, map_location=dev)["model"])
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)


def tm(f, reps=5):
    f(); sync(); t = time.perf_counter()
    for _ in range(reps): out = f()
    sync(); return (time.perf_counter() - t) / reps * 1000, out


print(f"device {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else f'{a.threads} threads'}")
for B in [256, 4096, 65536]:
    probs = (env.splits["rl"] * (B // len(env.splits["rl"]) + 1))[:B]
    pr, stop = prompts_tensor(env, probs, dev)
    t_s, g = tm(lambda: m.sample(pr, stop, env.EOS, env.PAD, env.max_new), reps=3 if B > 4096 else 5)
    t_v, _ = tm(lambda: env.verify_tensor(pr, g))
    t_l, gl = tm(lambda: gens_to_lists(env, g))
    print(f"B={B:6d}: sample {t_s:8.1f} ms ({t_s / B * 1e3:.2f} us/seq) | verify {t_v:6.1f} ms | to-lists {t_l:6.1f} ms")
    if B == 256:
        x = torch.cat([pr, g], 1)
        def upd():
            m.train(); lg = m(x[:, :-1]); F.log_softmax(lg, -1).sum().backward(); m.zero_grad()
        t_u, _ = tm(upd)
        print(f"         train fwd+bwd {t_u:.1f} ms  -> RL step ~{t_s + t_u + t_l:.0f} ms + bonuses")
probs = env.splits["heldout"][:300]
t0 = time.perf_counter(); eval_split(m, env, probs, 512); sync()
print(f"eval 300 problems x 512 samples: {time.perf_counter() - t0:.1f} s")
sys.stdout.flush(); os._exit(0)
