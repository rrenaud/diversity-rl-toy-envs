"""SFT base model + RL (GRPO and diversity variants) + evaluation, for any env in envs/.

usage: python3 train.py --env graph_paths [env options, e.g. --n_nodes 200 --sft_frac 0.25]
                        [--base_ckpt checkpoints/x.pt] [method flags] --rl_seed 0 --out results/x.json

--seed       builds the environment (problems, graph) and seeds SFT of the base model.
--rl_seed    seeds RL sampling and problem order; also the final eval's sampling.
Unknown --key value pairs are passed to the env constructor (values parsed as Python literals).
"""
import argparse, ast, copy, json, math, os, random, time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from core import bonuses as B
from core.eval import eval_split, gens_to_lists, prompts_tensor, rewards, summarize_split
from core.model import GPT, load_checkpoint
from envs.base import make_env

KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="graph_paths")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rl_seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    # model / SFT
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--sft_bs", type=int, default=128)
    p.add_argument("--sft_steps", type=int, default=3000)
    p.add_argument("--sft_lr", type=float, default=1e-3)
    p.add_argument("--base_ckpt", default="")
    p.add_argument("--sft_save_at", default="", help="comma-separated SFT steps: also save <base_ckpt stem>_s<step>.pt")
    p.add_argument("--sft_log_every", type=int, default=500)
    # RL
    p.add_argument("--rl_steps", type=int, default=400)
    p.add_argument("--rl_lr", type=float, default=1e-4)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--rl_prompts", type=int, default=32)
    p.add_argument("--rl_subset", type=int, default=0, help="train on only the first N RL prompts (0: all); works for any env")
    p.add_argument("--clip_grad", type=float, default=0.0)
    p.add_argument("--kl_base", type=float, default=0.0, help="per-token KL(policy || base) penalty (k3 estimator)")
    # eval
    p.add_argument("--n_eval", type=int, default=128)
    p.add_argument("--max_eval_problems", type=int, default=400)
    p.add_argument("--eval_splits", default="heldout,rl")
    p.add_argument("--out", default="results.json")
    p.add_argument("--save_model", default="")
    p.add_argument("--sft_only", action="store_true", help="train/load the base, cache its eval, exit")
    # methods
    p.add_argument("--algo", choices=["pg", "q"], default="pg")
    p.add_argument("--q_reward", type=float, default=1.0)
    p.add_argument("--soft_q", action="store_true")
    p.add_argument("--offpolicy", action="store_true")
    p.add_argument("--grad_div", type=float, default=0.0)
    p.add_argument("--grad_div_add", action="store_true")
    p.add_argument("--eigen", type=float, default=0.0)
    p.add_argument("--eigen_alpha", type=float, default=1e-2)
    p.add_argument("--eigen_src", choices=["base", "policy", "grad"], default="base")
    p.add_argument("--pkpo_k", type=int, default=0)
    p.add_argument("--pkpo_anneal", action="store_true")
    p.add_argument("--unlikely", type=float, default=0.0)
    p.add_argument("--nsr", type=float, default=-1.0)
    p.add_argument("--ucb", type=float, default=0.0)
    p.add_argument("--fake", type=float, default=0.0)
    p.add_argument("--novelty", type=float, default=0.0)
    args, rest = p.parse_known_args()
    env_cfg = {}
    it = iter(rest)
    for k in it:
        assert k.startswith("--"), f"bad arg {k}"
        v = next(it)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        env_cfg[k[2:]] = v
    return args, env_cfg


def seed_all(s):
    torch.manual_seed(s); random.seed(s); np.random.seed(s)


def save_base(model, args, env_cfg, path, steps):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "model_cfg": model.cfg, "env": args.env,
                "env_cfg": env_cfg, "seed": args.seed, "sft_steps": steps}, path)


def sft(model, env, args, rng, env_cfg=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
    P = env.prompt_len
    t0 = time.time()
    save_at = {int(s) for s in args.sft_save_at.split(",") if s}
    prog = os.environ.get("CW_JOB_PROGRESS")
    for step in range(args.sft_steps):
        model.train()
        seqs = [env.sft_sequence(rng) for _ in range(args.sft_bs)]
        L = max(len(t) for _, t in seqs)
        x = torch.tensor([p + t + [env.PAD] * (L - len(t)) for p, t in seqs], device=model.device)
        logits = model(x[:, :-1])[:, P - 1:]
        loss = F.cross_entropy(logits.reshape(-1, env.vocab), x[:, P:].reshape(-1), ignore_index=env.PAD)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % args.sft_log_every == 0 or step == args.sft_steps - 1:
            print(f"sft {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            if prog:
                with open(prog, "a") as f:
                    f.write(json.dumps({"t": time.time(), "step": step + 1, "total": args.sft_steps,
                                        "msg": f"sft loss {loss.item():.3f}"}) + "\n")
        if step + 1 in save_at and args.base_ckpt:
            save_base(model, args, env_cfg, args.base_ckpt.replace(".pt", f"_s{step + 1}.pt"), step + 1)


def full_eval(model, env, args, tag):
    out = {}
    for split in args.eval_splits.split(","):
        probs = env.splits[split][: args.max_eval_problems]
        d = eval_split(model, env, probs, args.n_eval)
        s = summarize_split(d, args.n_eval, [k for k in KS if k <= args.n_eval])
        out[split] = {**d, "passk": s["passk"], "summary": s}   # per-problem lists + means
        print(f"[{tag}] {split}: " + " ".join(f"p@{k}={v:.3f}" for k, v in s["passk"].items())
              + f" | distinct={s['distinct']:.2f} coverage={s['coverage']:.3f} KL(U||P)={s['kl_uniform']:.3f}"
              + f" eff_sols={s['eff_solutions']:.2f} exact_p@1={s['exact_pass1']:.3f}"
              + "".join(f" {k}={s[k]:.3f}" for k in d.get("extra_keys", [])), flush=True)
    return out


def base_eval_cached(model, env, args):
    """Base-model eval is shared by every RL run on a checkpoint: cache it next to the checkpoint."""
    if not args.base_ckpt:
        seed_all(12345)
        return full_eval(model, env, args, "base")
    path = f"{args.base_ckpt}.eval_n{args.n_eval}_m{args.max_eval_problems}_{args.eval_splits.replace(',', '+')}.json"
    if os.path.exists(path):
        return json.load(open(path))
    seed_all(12345)
    res = full_eval(model, env, args, "base")
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(res, open(tmp, "w")); os.replace(tmp, path)
    return res


class RL:
    def __init__(self, model, base_model, env, args):
        self.model, self.base_model, self.env, self.a = model, base_model, env, args
        self.opt = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, weight_decay=0.0)
        self.hist = defaultdict(Counter)   # UCB: per-problem solution visit counts
        self.emb_mu = None
        self.log = {"rl_curve": [], "frac_all_correct": [], "timing": Counter()}
        self.draws = Counter()             # times each RL problem was drawn (memorization diagnostics)

    @staticmethod
    def group_norm(r):
        return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)

    def embed(self, x, m):
        """Mean-pooled final hidden states over the generated span (plus the last prompt token)."""
        a = self.a
        enc = self.model if a.eigen_src == "policy" else self.base_model
        was = enc.training; enc.eval()
        with torch.no_grad():
            _, hid = enc(x, return_hidden=True)
        enc.train(was)
        z = B.mean_pool(hid, m)
        if a.eigen_src == "policy":
            return F.normalize(z - z.mean(0, keepdim=True), dim=-1)   # policy drifts: re-center every batch
        if self.emb_mu is None:
            self.emb_mu = z.mean(0, keepdim=True)                     # fixed after the first batch
        return F.normalize(z - self.emb_mu, dim=-1)

    def q_loss(self, problems, gl):
        env, a = self.env, self.a
        P = env.prompt_len
        rew = [env.step_rewards(q, g, a.q_reward) for q, g in zip(problems, gl)]
        T = max(len(r) for r in rew)
        # an empty gen (PAD sampled first) still has one terminal reward: its action is that PAD
        x = torch.tensor([env.prompt(q) + (g + [env.PAD] * T)[:len(r)] + [env.PAD] * (T - len(r))
                          for q, g, r in zip(problems, gl, rew)], device=self.model.device)
        logits = self.model(x)
        act = x[:, P:P + T]
        q_taken = logits[:, P - 1:P - 1 + T].gather(-1, act[..., None]).squeeze(-1)
        with torch.no_grad():
            nl = logits[:, P:P + T]
            nxt = nl.logsumexp(-1) if a.soft_q else nl.max(-1).values
        target = torch.zeros_like(q_taken); m = torch.zeros_like(q_taken)
        for i, rs in enumerate(rew):
            L = len(rs)
            m[i, :L] = 1.0
            target[i, :L] = torch.tensor(rs, device=x.device) + nxt[i, :L]
            if rs[-1] != 0.0:
                target[i, L - 1] = rs[-1]   # terminal: no bootstrap
        return (((q_taken - target) ** 2) * m).sum() / m.sum()

    def step(self, step):
        env, a, model = self.env, self.a, self.model
        G, tm = a.group, self.log["timing"]
        t0 = time.time()
        probs = random.sample(env.splits["rl"], a.rl_prompts)
        self.draws.update(probs)
        problems = [q for q in probs for _ in range(G)]
        prompts, stop = prompts_tensor(env, problems, model.device)
        sampler = self.base_model if (a.algo == "q" and a.offpolicy) else model
        gens = sampler.sample(prompts, stop, env.EOS, env.PAD, env.max_new)
        if model.device.type == "cuda": torch.cuda.synchronize()
        t1 = time.time(); tm["sample"] += t1 - t0
        gl = gens_to_lists(env, gens)
        r = rewards(env, problems, prompts, gens, gl).float().view(-1, G)
        all_ok = r.min(1).values > 0
        self.log["frac_all_correct"].append(all_ok.float().mean().item())
        r_task = r.clone()

        if a.algo == "q":
            model.train()
            loss = self.q_loss(problems, gl)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        else:
            # token-level tensors; generated span is cut at the first PAD
            lens = torch.tensor([len(g) for g in gl], device=model.device)
            T = int(lens.max())
            x = torch.cat([prompts, gens[:, :T]], 1)
            P = env.prompt_len
            m = (torch.arange(T, device=x.device)[None] < lens[:, None]).float()
            if a.novelty > 0:
                r = r + a.novelty * B.novelty_bonus(env, problems, gl, r)
            if a.eigen > 0 and a.eigen_src != "grad":
                mp = torch.cat([torch.zeros(len(gl), P - 1, device=x.device),
                                torch.ones(len(gl), 1, device=x.device), m], 1)   # last prompt token + gen
                z = self.embed(x, mp).view(-1, G, model.cfg["d"])
                r = r + a.eigen * B.loo_eigen_bonus(z, r, a.eigen_alpha)
            if a.ucb > 0:
                rc = r.cpu()
                for gi, q in enumerate(probs):
                    for j in range(G):
                        if rc[gi, j] > 0:
                            rc[gi, j] += a.ucb / math.sqrt(1 + self.hist[q][env.canonical(q, gl[gi * G + j])])
                r = rc.to(r.device)
            if a.pkpo_k > 0:
                k = a.pkpo_k
                if a.pkpo_anneal:
                    k = max(1, round(a.pkpo_k - (a.pkpo_k - 1) * step / max(1, a.rl_steps - 1)))
                r = B.pkpo(r, k)
            adv = self.group_norm(r)

            model.train()
            logits, hid = model(x[:, :-1], return_hidden=True)
            logits, hid = logits[:, P - 1:], hid[:, P - 1:]
            lsm = F.log_softmax(logits, -1)
            tgt = x[:, P:]
            logp = lsm.gather(-1, tgt[..., None]).squeeze(-1)
            need_g = a.grad_div > 0 or (a.eigen > 0 and a.eigen_src == "grad") or a.fake > 0
            gvec = B.head_grads(lsm.detach(), hid.detach(), tgt, m).view(len(probs), G, -1) if need_g else None
            with torch.no_grad():
                if a.grad_div > 0:
                    w = B.grad_div(gvec, r, a.grad_div, a.grad_div_add)
                    if a.grad_div_add:
                        r = r + w; adv = self.group_norm(r)
                    else:
                        adv = torch.where(adv > 0, adv * w.view(-1), adv)
                if a.unlikely > 0:
                    r = B.unlikeliness(r, (logp * m).sum(1).view(-1, G), a.unlikely)
                    adv = self.group_norm(r)
                if a.nsr >= 0:
                    adv = torch.where(r.view(-1) > 0, torch.full_like(adv, a.nsr), torch.full_like(adv, -1.0))
                if a.eigen > 0 and a.eigen_src == "grad":
                    r = r + a.eigen * B.loo_eigen_bonus(F.normalize(gvec, dim=-1), r, a.eigen_alpha)
                    adv = self.group_norm(r)
                if a.fake > 0 and all_ok.any():
                    adv = (adv.view(-1, G) + a.fake * B.fake_reward_adv(gvec, all_ok)).view(-1)
            loss = -((logp * m).sum(1) * adv).sum() / m.sum()
            if a.kl_base > 0:   # k3 estimator of KL(policy || base) on the sampled tokens
                with torch.no_grad():
                    lb = F.log_softmax(self.base_model(x[:, :-1])[:, P - 1:], -1).gather(-1, tgt[..., None]).squeeze(-1)
                d = lb - logp
                loss = loss + a.kl_base * ((d.exp() - d - 1) * m).sum() / m.sum()
            self.opt.zero_grad(); loss.backward()
            if a.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad)
            self.opt.step()
            if a.ucb > 0:
                for gi, q in enumerate(probs):
                    for j in range(G):
                        self.hist[q][env.canonical(q, gl[gi * G + j])] += 1
        if model.device.type == "cuda": torch.cuda.synchronize()
        tm["update"] += time.time() - t1

        if step % 25 == 0 or step == a.rl_steps - 1:
            rc = r_task.cpu()
            dc = np.mean([len({env.canonical(probs[gi], gl[gi * G + j]) for j in range(G) if rc[gi, j] > 0})
                          for gi in range(len(probs))])
            fa = np.mean(self.log["frac_all_correct"][-25:])
            print(f"rl {step} reward {r.mean().item():.3f} task_reward {r_task.mean().item():.3f} "
                  f"distinct_correct/group {dc:.2f} all_correct_groups {fa:.2f}", flush=True)
            self.log["rl_curve"].append((step, r_task.mean().item(), float(dc)))


def main():
    args, env_cfg = parse()
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    env = make_env(args.env, args.seed, **env_cfg)
    if args.rl_subset:   # a prefix, so the "rl" eval problems stay the same as long as N >= --max_eval_problems
        env.splits["rl"] = env.splits["rl"][: args.rl_subset]
    default_cfg = dict(vocab=env.vocab, max_len=env.max_len, d=args.d, h=args.heads, L=args.layers)
    loaded = args.base_ckpt and os.path.exists(args.base_ckpt)
    if loaded:
        cfg, sd = load_checkpoint(args.base_ckpt, args.device, default_cfg)
        assert cfg["vocab"] == env.vocab and cfg["max_len"] == env.max_len, (cfg, env.vocab, env.max_len)
        model = GPT(**cfg).to(args.device)
        model.load_state_dict(sd)
    else:
        model = GPT(**default_cfg).to(args.device)
    print(f"env {args.env} {env_cfg} splits {env.describe()} params "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M device {args.device}", flush=True)
    t_start = time.time()
    if loaded:
        print("loaded base", args.base_ckpt, model.cfg, flush=True)
    else:
        sft(model, env, args, random.Random(args.seed), env_cfg)
        if args.base_ckpt:
            save_base(model, args, env_cfg, args.base_ckpt, args.sft_steps)
    results = {"args": vars(args), "env_cfg": env_cfg, "ks": [k for k in KS if k <= args.n_eval]}
    t0 = time.time()
    results["base"] = base_eval_cached(model, env, args)
    if args.sft_only:
        print("sft_only: base ready", flush=True)
        return
    base_model = copy.deepcopy(model).eval()

    seed_all(args.rl_seed)
    rl = RL(model, base_model, env, args)
    t1 = time.time()
    for step in range(args.rl_steps):
        rl.step(step)
    t2 = time.time()
    seed_all(10_000 + args.rl_seed)
    results["rl"] = full_eval(model, env, args, "rl")
    t3 = time.time()
    results.update({k: v for k, v in rl.log.items() if k != "timing"})
    # draws per problem of the "rl" eval split (its first max_eval_problems), aligned with results["rl"]["rl"]
    results["rl_draws"] = [rl.draws[q] for q in env.splits["rl"][: args.max_eval_problems]]
    results["rl_pool"] = len(env.splits["rl"])
    results["timing"] = {"base_eval": t1 - t0, "rl": t2 - t1, "eval": t3 - t2, "total": t3 - t_start,
                         **{f"rl_{k}": v for k, v in rl.log["timing"].items()}}
    print("timing " + " ".join(f"{k}={v:.1f}s" for k, v in results["timing"].items()), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f)
    os.replace(tmp, args.out)
    if args.save_model:
        torch.save({"model": model.state_dict(), "model_cfg": model.cfg}, args.save_model)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
