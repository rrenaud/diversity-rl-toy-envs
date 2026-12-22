"""Distill the big progsyn SFT model (d256/L6) into a small d128/L3 student.

Same optimizer / LR / batch / init seed as train.py's sft() (AdamW lr 1e-3 wd 0.01, constant LR, batch 128,
seed_all(seed) before the env and model are built), so it is directly comparable to the ground-truth ladder.

--mode
  seqkd     cross-entropy on fresh teacher samples (temperature 1, incorrect ones included)
  tokkd     per-position KL(teacher || student) on teacher-forced fresh teacher samples (temperature 1)
  tokkd_gt  per-position KL(teacher || student) on ground-truth sequences (env.sft_sequence, as in SFT)
--pool
  all       prompts from env.splits["sft"] with sft_pool=all (the 8,826 specs ground-truth SFT uses)
  all+rl    the same plus the RL-split specs (never held-out): distillation on unlabeled prompts

Checkpoints are written in train.py's base format (+ a "distill" metadata key), so
`train.py --env progsyn --sft_pool all --base_ckpt <ckpt> --sft_only` loads and evaluates them.
  python scripts/progsyn_distill.py --mode tokkd --stem checkpoints/progsyn/distill/tokkd --steps 64000 \
      --save_at 8000,16000,24000,32000,48000
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from core.eval import prompts_tensor
from core.model import GPT, load_checkpoint
from envs.base import make_env


def seed_all(s):
    torch.manual_seed(s); random.seed(s); np.random.seed(s)


def gen_mask(gens, eos, pad):
    """1 for generated positions up to and including the first EOS; 0 for the PAD tail."""
    is_eos = (gens == eos).long()
    eos_before = torch.cumsum(is_eos, 1) - is_eos
    return ((eos_before == 0) & (gens != pad)).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["seqkd", "tokkd", "tokkd_gt"], required=True)
    p.add_argument("--pool", choices=["all", "all+rl"], default="all")
    p.add_argument("--teacher", default="checkpoints/progsyn/big_s96000.pt")
    p.add_argument("--stem", required=True, help="checkpoints at <stem>_s<step>.pt")
    p.add_argument("--steps", type=int, default=64000)
    p.add_argument("--save_at", default="8000,16000,24000,32000,48000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    env_cfg = {"sft_pool": "all"}
    seed_all(a.seed)                                         # same order as train.py: seed, env, model
    env = make_env("progsyn", a.seed, **env_cfg)
    student = GPT(vocab=env.vocab, max_len=env.max_len, d=a.d, h=a.heads, L=a.layers).to(a.device)
    tcfg, tsd = load_checkpoint(a.teacher, a.device)
    teacher = GPT(**tcfg).to(a.device); teacher.load_state_dict(tsd); teacher.eval()
    for q in teacher.parameters():
        q.requires_grad_(False)

    pool = list(env.splits["sft"])
    if a.pool == "all+rl":
        held = {(q.xs, q.ys) for q in env.splits["heldout"]}
        assert not any((q.xs, q.ys) in held for q in pool + env.splits["rl"])
        pool += env.splits["rl"]
    prompts_all, stop_all = prompts_tensor(env, pool, a.device)
    print(f"mode {a.mode} pool {a.pool} ({len(pool)} specs) student {sum(q.numel() for q in student.parameters())/1e6:.2f}M "
          f"teacher {tcfg['d']}/L{tcfg['L']} device {a.device}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(a.seed)
    gen = torch.Generator(device=a.device); gen.manual_seed(a.seed + 1)
    P = env.prompt_len
    save_at = {int(s) for s in a.save_at.split(",") if s} | {a.steps}
    os.makedirs(os.path.dirname(a.stem) or ".", exist_ok=True)
    t0 = time.time()
    for step in range(a.steps):
        student.train()
        if a.mode == "tokkd_gt":
            seqs = [env.sft_sequence(rng) for _ in range(a.bs)]
            L = max(len(t) for _, t in seqs)
            x = torch.tensor([q + t + [env.PAD] * (L - len(t)) for q, t in seqs], device=a.device)
            m = (x[:, P:] != env.PAD).float()
        else:
            idx = torch.randint(len(pool), (a.bs,), device=a.device, generator=gen)
            pr, st = prompts_all[idx], stop_all[idx]
            gens = teacher.sample(pr, st, env.EOS, env.PAD, env.max_new, temp=a.temp, generator=gen)
            m = gen_mask(gens, env.EOS, env.PAD)
            T = int(m.sum(1).max().item())
            x = torch.cat([pr, gens[:, :T]], 1)
            m = m[:, :T]
        logits = student(x[:, :-1])[:, P - 1:]
        tgt = x[:, P:]
        if a.mode == "seqkd":
            tok_loss = F.cross_entropy(logits.reshape(-1, env.vocab), tgt.reshape(-1), reduction="none").view_as(m)
        else:
            with torch.no_grad():
                tl = F.log_softmax(teacher(x[:, :-1])[:, P - 1:].float(), -1)
            sl = F.log_softmax(logits.float(), -1)
            tok_loss = (tl.exp() * (tl - sl)).sum(-1)          # KL(teacher || student) per position
        loss = (tok_loss * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % a.log_every == 0 or step == a.steps - 1:
            print(f"distill {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step + 1 in save_at:
            path = f"{a.stem}_s{step + 1}.pt"
            torch.save({"model": student.state_dict(), "model_cfg": student.cfg, "env": "progsyn",
                        "env_cfg": env_cfg, "seed": a.seed, "sft_steps": step + 1,
                        "distill": {"mode": a.mode, "pool": a.pool, "pool_size": len(pool), "teacher": a.teacher,
                                    "temp": a.temp, "lr": a.lr, "bs": a.bs}}, path)
            print(f"saved {path}", flush=True)
    print(f"DISTILL DONE {a.steps} steps {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
