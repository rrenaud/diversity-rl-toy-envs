"""SFT + RL + exact diversity eval on the tiny program-synthesis env (envs/progsyn).

Every diversity number is reported twice:
  syn_*  over programs (token strings)          -- what a string-level novelty bonus can inflate
  sem_*  over functions (outputs on all of Z_P) -- what actually differs in behavior
plus gen_pass@k: a sample counts only if it computes the hidden target function everywhere, so covering
more of the functions that fit the spec pays off here and nowhere else.

Examples:
  python3 envs/progsyn/legacy/run_progsyn.py --base_ckpt checkpoints/progsyn_base.pt --out results/progsyn_grpo.json
  python3 envs/progsyn/legacy/run_progsyn.py --base_ckpt checkpoints/progsyn_base.pt --novelty 0.5 --nov_level syn --out ...
  python3 envs/progsyn/legacy/run_progsyn.py --base_ckpt checkpoints/progsyn_base.pt --novelty 0.5 --nov_level sem --out ...
"""
import argparse, copy, json, math, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))   # repo root
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from envs.progsyn.legacy.env import Env

p = argparse.ArgumentParser()
# env
p.add_argument("--P", type=int, default=7)
p.add_argument("--n_examples", type=int, default=3)
p.add_argument("--max_ops", type=int, default=3)
p.add_argument("--max_programs", type=int, default=3000)   # drop specs with more solutions than this
p.add_argument("--seed", type=int, default=0)              # env split + base model
p.add_argument("--rl_seed", type=int, default=0)
# SFT
p.add_argument("--base_ckpt", type=str, default="")
p.add_argument("--sft_steps", type=int, default=6000)
p.add_argument("--sft_bs", type=int, default=128)
p.add_argument("--sft_lr", type=float, default=1e-3)
p.add_argument("--sft_dist", choices=["program", "function"], default="program")
p.add_argument("--sft_eval_every", type=int, default=1000)
p.add_argument("--d", type=int, default=128)
p.add_argument("--layers", type=int, default=3)
# RL
p.add_argument("--rl_steps", type=int, default=400)
p.add_argument("--rl_lr", type=float, default=3e-4)
p.add_argument("--group", type=int, default=8)
p.add_argument("--rl_prompts", type=int, default=32)
p.add_argument("--novelty", type=float, default=0.0)
p.add_argument("--nov_level", choices=["syn", "sem"], default="syn")
p.add_argument("--unlikely", type=float, default=0.0)
p.add_argument("--eigen", type=float, default=0.0)
p.add_argument("--eigen_src", choices=["base", "grad"], default="base")
p.add_argument("--eigen_alpha", type=float, default=1e-2)
p.add_argument("--kl", type=float, default=0.0)            # k3 per-token KL penalty to the base model
# eval
p.add_argument("--n_eval", type=int, default=512)
p.add_argument("--max_eval", type=int, default=400)
p.add_argument("--no_rl", action="store_true")            # just build/eval the base
p.add_argument("--out", type=str, default="")
args = p.parse_args()
torch.set_num_threads(2)

env = Env(P=args.P, C=4, max_ops=args.max_ops, n_examples=args.n_examples, seed=args.seed,
          max_programs=args.max_programs, max_eval=args.max_eval)
V, PAD, EOS, PL = env.V, env.PAD, env.EOS, env.prompt_len
MAXNEW = env.max_prog + 1
MAXLEN = PL + MAXNEW
KS = [k for k in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] if k <= args.n_eval]


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, d=128, h=4, L=3):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(MAXLEN + 1, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(self, idx, return_hidden=False):
        T = idx.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks: x = b(x, mask)
        h = self.ln(x)
        return (self.head(h), h) if return_hidden else self.head(h)

def pad(seqs):
    L = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])

@torch.no_grad()
def sample(model, probs, temp=1.0):
    """probs: list of Problem (repeat for multiple samples). Returns generated token lists incl. EOS."""
    model.eval()
    x = torch.tensor([env.prompt(pb) for pb in probs])
    done = torch.zeros(len(probs), dtype=torch.bool)
    for _ in range(MAXNEW):
        logits = model(x)[:, -1] / temp
        nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        x = torch.cat([x, nxt[:, None]], 1)
        done |= nxt == EOS
        if done.all(): break
    out = []
    for row in x[:, PL:].tolist():
        g = []
        for v in row:
            if v == PAD: break
            g.append(v)
            if v == EOS: break
        out.append(g)
    return out

@torch.no_grad()
def seq_logprob(model, prompts, gens, bs=4096):
    """Sum of log p over generated tokens (incl. EOS), teacher-forced."""
    model.eval()
    out = []
    for i in range(0, len(gens), bs):
        P_, G_ = prompts[i:i + bs], gens[i:i + bs]
        x = pad([pr + g for pr, g in zip(P_, G_)])
        lsm = F.log_softmax(model(x[:, :-1]), -1)
        lp = lsm.gather(-1, x[:, 1:, None]).squeeze(-1)
        m = torch.zeros_like(lp)
        for j, g in enumerate(G_): m[j, PL - 1:PL - 1 + len(g)] = 1
        out.append((lp * m).sum(1))
    return torch.cat(out).double().numpy()

def pass_at_k(c, n, k):
    c = np.asarray(c); out = np.ones(len(c))
    for idx in np.flatnonzero(n - c >= k):
        out[idx] = 1.0 - np.prod(1.0 - k / np.arange(n - c[idx] + 1, n + 1))
    return out


# ---------------- eval ----------------
def evaluate(model, probs, n, tag, exact_kl=True):
    bs = max(1, 8192 // n)
    rec = {k: [] for k in ["correct", "gen", "syn_distinct", "sem_distinct", "syn_n", "sem_n", "len"]}
    for i in range(0, len(probs), bs):
        chunk = probs[i:i + bs]
        gens = sample(model, [pb for pb in chunk for _ in range(n)])
        for j, pb in enumerate(chunk):
            ids = [env.program_id(g) for g in gens[j * n:(j + 1) * n]]
            ok = [q for q in ids if q is not None and env.verify(pb, list(env.programs[q]) + [EOS])]
            pid, fid = env.solutions(pb)
            rec["correct"].append(len(ok))
            rec["gen"].append(sum(env.prog_func[q] == pb.target for q in ok))
            rec["syn_distinct"].append(len(set(ok)))
            rec["sem_distinct"].append(len({int(env.prog_func[q]) for q in ok}))
            rec["syn_n"].append(len(pid)); rec["sem_n"].append(len(fid))
            rec["len"].append(float(np.mean([len(env.programs[q]) for q in ok])) if ok else float("nan"))
    r = {k: np.array(v) for k, v in rec.items()}
    ks = [k for k in KS if k <= n]
    out = {"per_problem": {k: v.tolist() for k, v in r.items()}, "ks": ks,
           "passk": [float(pass_at_k(r["correct"], n, k).mean()) for k in ks],
           "gen_passk": [float(pass_at_k(r["gen"], n, k).mean()) for k in ks],
           "syn_coverage": float((r["syn_distinct"] / r["syn_n"]).mean()),
           "sem_coverage": float((r["sem_distinct"] / r["sem_n"]).mean()),
           "syn_distinct": float(r["syn_distinct"].mean()), "sem_distinct": float(r["sem_distinct"].mean()),
           # spellings per function among a problem's distinct correct samples: >1 means redundant rewrites
           "spellings_per_func": float(np.mean([a / b for a, b in zip(r["syn_distinct"], r["sem_distinct"]) if b])),
           "mean_len": float(np.nanmean(r["len"]))}
    if exact_kl:
        out.update(exact_kls(model, probs))
    print(f"[{tag}] pass@1 {out['passk'][0]:.3f} pass@{ks[-1]} {out['passk'][-1]:.3f} | gen pass@1 {out['gen_passk'][0]:.3f} "
          f"gen pass@{ks[-1]} {out['gen_passk'][-1]:.3f} | cov syn {out['syn_coverage']:.3f} sem {out['sem_coverage']:.3f} | "
          f"KL syn {out.get('syn_kl', float('nan')):.2f} sem {out.get('sem_kl', float('nan')):.2f} | "
          f"spellings/func {out['spellings_per_func']:.2f} len {out['mean_len']:.2f}", flush=True)
    return out

def exact_kls(model, probs):
    """KL(U || P renormalized on valid solutions), over programs and over functions, by teacher forcing."""
    prompts, gens, owner = [], [], []
    for i, pb in enumerate(probs):
        pid, _ = env.solutions(pb)
        for q in pid:
            prompts.append(env.prompt(pb)); gens.append(list(env.programs[q]) + [EOS]); owner.append(i)
    lp = seq_logprob(model, prompts, gens)
    owner = np.array(owner); syn, sem = [], []
    for i, pb in enumerate(probs):
        pid, fid = env.solutions(pb)
        l = lp[owner == i]
        logZ = np.logaddexp.reduce(l)
        syn.append(-math.log(len(l)) - (l - logZ).mean())
        fl = env.prog_func[pid]
        lq = np.array([np.logaddexp.reduce(l[fl == f]) - logZ for f in fid])
        sem.append(-math.log(len(fid)) - lq.mean())
    return {"syn_kl": float(np.mean(syn)), "sem_kl": float(np.mean(sem)),
            "per_problem_kl": {"syn": syn, "sem": sem}}


# ---------------- stage 1: SFT ----------------
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
model = GPT(d=args.d, L=args.layers)
print(f"env: P={env.P} K={env.K} programs={len(env.programs)} functions={len(env.funcs)} "
      f"problems sft/rl/heldout={len(env.sft)}/{len(env.rl)}/{len(env.heldout)} "
      f"params={sum(q.numel() for q in model.parameters())/1e6:.2f}M", flush=True)
results = {"args": vars(args), "ks": KS}
cached = bool(args.base_ckpt) and os.path.exists(args.base_ckpt)
if cached:
    ck = torch.load(args.base_ckpt, weights_only=False)
    model.load_state_dict(ck["model"]); results["base"] = ck["base"]; results["sft_curve"] = ck.get("sft_curve")
    print("loaded base", args.base_ckpt, flush=True)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / args.sft_steps)))
    t0, curve = time.time(), []
    for step in range(args.sft_steps):
        model.train()
        batch = pad([env.sft_example(random.choice(env.sft), dist=args.sft_dist) for _ in range(args.sft_bs)])
        tgt = batch[:, 1:].clone(); tgt[:, :PL - 1] = PAD          # train only on the program + EOS
        loss = F.cross_entropy(model(batch[:, :-1]).reshape(-1, V), tgt.reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (step + 1) % args.sft_eval_every == 0 or step == args.sft_steps - 1:
            q = evaluate(model, env.heldout[:200], 64, f"sft {step+1} loss {loss.item():.3f} {time.time()-t0:.0f}s", exact_kl=False)
            curve.append((step + 1, q["passk"][0], q["gen_passk"][0], q["sem_coverage"]))
    results["sft_curve"] = curve
    results["base"] = {k: v for k, v in evaluate(model, env.heldout, args.n_eval, "base").items()}
    if args.base_ckpt:
        os.makedirs(os.path.dirname(args.base_ckpt) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "base": results["base"], "sft_curve": curve, "args": vars(args)}, args.base_ckpt)

def save():
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f: json.dump(results, f)
        print("saved", args.out, flush=True)

if args.no_rl:
    save(); raise SystemExit


# ---------------- stage 2: RL ----------------
random.seed(args.rl_seed); torch.manual_seed(args.rl_seed)
base_model = copy.deepcopy(model).eval()
for q in base_model.parameters(): q.requires_grad_(False)

EMB_MU = None
@torch.no_grad()
def base_embed(x, gens):
    global EMB_MU
    _, hid = base_model(x, return_hidden=True)
    m = torch.zeros(x.shape)
    for i, g in enumerate(gens): m[i, PL - 1:PL + len(g)] = 1.0   # SEP + generated tokens
    z = (hid * m[..., None]).sum(1) / m.sum(1, keepdim=True)
    if EMB_MU is None: EMB_MU = z.mean(0, keepdim=True)
    return F.normalize(z - EMB_MU, dim=-1)

def loo_eigen_bonus(r, z):
    """Marginal log-det of each correct rollout's embedding vs the other correct ones, rescaled to [0, 1]."""
    a = args.eigen_alpha; bonus = torch.zeros_like(r)
    for gi in range(r.shape[0]):
        ok = (r[gi] > 0).nonzero().flatten()
        if len(ok) == 0: continue
        Z = z[gi, ok]; K = Z @ Z.T + a * torch.eye(len(ok)); full = torch.logdet(K)
        for jj, j in enumerate(ok.tolist()):
            keep = [q for q in range(len(ok)) if q != jj]
            sub = torch.logdet(K[keep][:, keep]) if keep else torch.tensor(0.0)
            bonus[gi, j] = ((full - sub - math.log(a)) / (math.log(1 + a) - math.log(a))).clamp(0, 1)
    return bonus

def novelty_bonus(probs, ids, r):
    """Mean task distance (syntactic edit distance or semantic output Hamming) to the other correct rollouts."""
    bonus = torch.zeros_like(r)
    for gi in range(r.shape[0]):
        ok = [j for j in range(r.shape[1]) if r[gi, j] > 0]
        for j in ok:
            others = [k for k in ok if k != j]
            bonus[gi, j] = 1.0 if not others else float(np.mean(
                [env.distance(ids[gi][j], ids[gi][k], args.nov_level, probs[gi]) for k in others]))
    return bonus

def norm_adv(r):
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)

opt = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, weight_decay=0.0)
G = args.group
results["rl_curve"] = []
t0 = time.time()
for step in range(args.rl_steps):
    probs = random.sample(env.rl, args.rl_prompts)
    flat = [pb for pb in probs for _ in range(G)]
    gens = sample(model, flat)
    ids_flat = [env.program_id(g) for g in gens]
    r = torch.tensor([env.verify(pb, g) for pb, g in zip(flat, gens)]).view(-1, G)
    raw = r.clone()
    ids = [ids_flat[gi * G:(gi + 1) * G] for gi in range(len(probs))]
    x = pad([env.prompt(pb) + g for pb, g in zip(flat, gens)])
    if args.novelty > 0: r = r + args.novelty * novelty_bonus(probs, ids, raw)
    if args.eigen > 0 and args.eigen_src == "base":
        r = r + args.eigen * loo_eigen_bonus(raw, base_embed(x, gens).view(len(probs), G, -1))
    model.train()
    logits, hid = model(x[:, :-1], return_hidden=True)
    lsm = F.log_softmax(logits, -1)
    logp = lsm.gather(-1, x[:, 1:, None]).squeeze(-1)
    m = torch.zeros_like(logp)
    for i, g in enumerate(gens): m[i, PL - 1:PL - 1 + len(g)] = 1.0
    if args.eigen > 0 and args.eigen_src == "grad":
        with torch.no_grad():
            resid = F.one_hot(x[:, 1:].clamp(max=V - 1), V).float() - lsm.exp()
            gvec = torch.einsum("btv,btd->bvd", resid * m[..., None], hid).reshape(len(probs), G, -1)
            r = r + args.eigen * loo_eigen_bonus(raw, F.normalize(gvec, dim=-1))
    if args.unlikely > 0:
        with torch.no_grad():
            seq_lp = (logp * m).sum(1).view(-1, G)
            for gi in range(r.shape[0]):
                ok = (raw[gi] > 0).nonzero().flatten()
                if len(ok) < 2: continue
                lp = seq_lp[gi, ok]
                frac = (lp[None, :] < lp[:, None]).sum(1).float() / (len(ok) - 1)
                r[gi, ok] = r[gi, ok] * (1 - args.unlikely * frac)
    adv = norm_adv(r)
    loss = -((logp * m).sum(1) * adv).sum() / m.sum()
    if args.kl > 0:
        with torch.no_grad():
            lb = F.log_softmax(base_model(x[:, :-1]), -1).gather(-1, x[:, 1:, None]).squeeze(-1)
        d = lb - logp
        loss = loss + args.kl * ((d.exp() - d - 1) * m).sum() / m.sum()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 25 == 0 or step == args.rl_steps - 1:
        ok = [[q for q, rr in zip(ids[gi], raw[gi]) if rr > 0] for gi in range(len(probs))]
        dsyn = np.mean([len(set(o)) for o in ok]); dsem = np.mean([len({int(env.prog_func[q]) for q in o}) for o in ok])
        allok = (raw.min(1).values > 0).float().mean().item()
        print(f"rl {step} reward {raw.mean().item():.3f} distinct/group syn {dsyn:.2f} sem {dsem:.2f} "
              f"all_correct {allok:.2f} ({time.time()-t0:.0f}s)", flush=True)
        results["rl_curve"].append((step, raw.mean().item(), float(dsyn), float(dsem), allok))

results["rl"] = evaluate(model, env.heldout, args.n_eval, "rl")
save()
