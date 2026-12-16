"""Pass@1 vs pass@k tradeoff on a toy graph path-finding task (CPU-friendly).

Setup (ALPINE-style, Wang et al. 2024): a random DAG is memorized in the weights.
Prompt = [s, t, s]; the model emits nodes until it hits t, EOS, or max length.
Verifier: every hop is an edge of the DAG and the last node is t.

Stages:
  1. "Pretrain" (SFT) on diverse random s->t paths for pairs in split A, plus all edges.
  2. RL (GRPO-style group-normalized REINFORCE, no KL) on pairs in split B.
  3. Evaluate pass@k (unbiased estimator) on held-out pairs C (and on B) for base vs RL.
"""
import argparse, json, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--n_nodes", type=int, default=100)
p.add_argument("--edge_p", type=float, default=0.06)
p.add_argument("--sft_frac", type=float, default=0.5)
p.add_argument("--min_dist", type=int, default=2)
p.add_argument("--sft_bs", type=int, default=128)
p.add_argument("--sft_steps", type=int, default=3000)
p.add_argument("--rl_steps", type=int, default=400)
p.add_argument("--rl_lr", type=float, default=1e-4)
p.add_argument("--group", type=int, default=8)
p.add_argument("--rl_prompts", type=int, default=32)
p.add_argument("--n_eval", type=int, default=128)  # samples per problem
p.add_argument("--max_eval_problems", type=int, default=400)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", type=str, default="results.json")
p.add_argument("--algo", choices=["pg", "q"], default="pg")
p.add_argument("--q_reward", type=float, default=1.0)  # +R at target, -R on a non-edge
p.add_argument("--offpolicy", action="store_true")      # Q-learning: sample from frozen base
p.add_argument("--base_ckpt", type=str, default="")     # cache SFT model + base eval
p.add_argument("--grad_div", type=float, default=0.0)   # GRPO: upweight successful rollouts whose head-gradient differs from the LOO mean
p.add_argument("--grad_div_add", action="store_true")  # use grad distance as an additive reward bonus instead
p.add_argument("--eigen", type=float, default=0.0)      # GRPO: LOO-EigenScore bonus from frozen base-model hidden states
p.add_argument("--eigen_alpha", type=float, default=1e-2)
p.add_argument("--eigen_src", choices=["base", "policy", "grad"], default="base")  # whose hidden states embed rollouts
p.add_argument("--soft_q", action="store_true")         # alg 1: soft Q / PCL-style target, logsumexp instead of max
p.add_argument("--pkpo_k", type=int, default=0)         # alg 2: PKPO pass@k reward transform (0 = off)
p.add_argument("--pkpo_anneal", action="store_true")    #        linearly anneal k from pkpo_k down to 1
p.add_argument("--unlikely", type=float, default=0.0)   # alg 3: unlikeliness reward beta (most-likely correct gets 1-beta)
p.add_argument("--nsr", type=float, default=-1.0)       # alg 4: W-REINFORCE: +lambda for correct, -1 for wrong, no baseline (<0 = off)
p.add_argument("--ucb", type=float, default=0.0)        # alg 5: historical count bonus c/sqrt(1+N(problem, path)) on correct rollouts
p.add_argument("--clip_grad", type=float, default=0.0)  # max grad norm for the RL update (0 = off)
p.add_argument("--fake", type=float, default=0.0)       # all-correct groups: positive-only push toward rollouts with large ||g_i - gbar||
p.add_argument("--novelty", type=float, default=0.0)    # GRPO: bonus * (1 - mean edge-Jaccard vs other correct paths)
args = p.parse_args()

torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(2)

# ---------------- graph ----------------
N = args.n_nodes
rng = np.random.default_rng(args.seed)
perm = rng.permutation(N)  # topological order -> token id (hide order from token ids)
adj = np.zeros((N, N), dtype=bool)
for i in range(N):
    for j in range(i + 1, N):
        if rng.random() < args.edge_p:
            adj[perm[i], perm[j]] = True
reach = adj.copy()
for k in range(N):  # transitive closure (Floyd-Warshall style)
    reach |= reach[:, [k]] & reach[[k], :]
succ = [np.flatnonzero(adj[u]) for u in range(N)]

def bfs_dist(s):
    d = {s: 0}; q = [s]
    for u in q:
        for v in succ[u]:
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d
dist = [bfs_dist(s) for s in range(N)]
pairs = [(s, t) for s in range(N) for t in range(N)
         if reach[s, t] and dist[s].get(t, 0) >= args.min_dist]
random.shuffle(pairs)
nA = int(len(pairs) * args.sft_frac)
rest = pairs[nA:]
A, B, C = pairs[:nA], rest[: len(rest) // 2], rest[len(rest) // 2:]
C = C[: args.max_eval_problems]

EOS, PAD = N, N + 1
V = N + 2
MAXLEN = 3 + 24  # prompt + generated

def random_path(s, t):
    """Uniform-ish random walk restricted to nodes that can still reach t (ALPINE Alg. 1)."""
    path, u = [s], s
    while u != t:
        cand = [v for v in succ[u] if v == t or reach[v, t]]
        u = random.choice(cand); path.append(u)
    return path

def sft_example():
    if random.random() < 0.3:  # edge example
        u = random.randrange(N)
        while len(succ[u]) == 0: u = random.randrange(N)
        v = int(random.choice(succ[u])); s, t, path = u, v, [u, v]
    else:
        s, t = random.choice(A); path = random_path(s, t)
    return [s, t] + path + [EOS]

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
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(MAXLEN + 2, d)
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

# ---------------- sampling + verifier ----------------
@torch.no_grad()
def sample(model, prompts, temp=1.0, max_new=24):
    """prompts: list of (s,t). Returns list of generated node lists (after the leading s)."""
    model.eval()
    x = torch.tensor([[s, t, s] for s, t in prompts])
    tgt = torch.tensor([t for _, t in prompts])
    done = torch.zeros(len(prompts), dtype=torch.bool)
    for _ in range(max_new):
        logits = model(x)[:, -1] / temp
        nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        x = torch.cat([x, nxt[:, None]], 1)
        done |= (nxt == tgt) | (nxt == EOS)
        if done.all(): break
    out = []
    for row in x[:, 3:].tolist():
        gen = []
        for v in row:
            if v == PAD: break
            gen.append(v)
            if v == EOS: break
        out.append(gen)
    return out

def verify(s, t, gen):
    u = s
    for v in gen:
        if v >= N or not adj[u, v]: return 0.0
        u = v
        if u == t: return 1.0
    return 0.0

def eval_counts(model, probs, n):
    """Return per-problem number correct out of n, and #distinct correct paths."""
    correct, distinct = [], []
    bs = max(1, 4096 // n)
    for i in range(0, len(probs), bs):
        chunk = probs[i:i + bs]
        prompts = [pq for pq in chunk for _ in range(n)]
        gens = sample(model, prompts)
        for j, (s, t) in enumerate(chunk):
            g = gens[j * n:(j + 1) * n]
            ok = [tuple(x) for x in g if verify(s, t, x)]
            correct.append(len(ok)); distinct.append(len(set(ok)))
    return np.array(correct), np.array(distinct)

def pass_at_k(c, n, k):
    """Unbiased estimator (Chen et al. 2021), vectorized over problems."""
    c = np.asarray(c)
    out = np.ones(len(c))
    m = n - c >= k
    # 1 - prod_{i=n-c+1}^{n} (1 - k/i)
    for idx in np.flatnonzero(m):
        ci = c[idx]
        out[idx] = 1.0 - np.prod(1.0 - k / np.arange(n - ci + 1, n + 1))
    return out

# ---------------- stage 1: SFT ----------------
model = GPT()
print(f"graph: N={N} edges={adj.sum()} pairs A/B/C={len(A)}/{len(B)}/{len(C)} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
import os, copy
cached = bool(args.base_ckpt) and os.path.exists(args.base_ckpt)
if cached:
    ck = torch.load(args.base_ckpt, weights_only=False)
    model.load_state_dict(ck["model"]); print("loaded base", args.base_ckpt, flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
t0 = time.time()
for step in range(0 if cached else args.sft_steps):
    model.train()
    batch = pad([sft_example() for _ in range(args.sft_bs)])
    logits = model(batch[:, :-1])
    tgt = batch[:, 1:].clone()
    tgt[:, :2] = PAD  # don't train on predicting t or the repeated s
    loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == args.sft_steps - 1:
        print(f"sft {step} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)

base_state = {k: v.clone() for k, v in model.state_dict().items()}
n = args.n_eval
ks = [1, 2, 4, 8, 16, 32, 64, 128]
results = {"args": vars(args), "ks": ks}

def full_eval(tag):
    out = {}
    for split, probs in [("C_heldout", C), ("B_rltrain", B[: args.max_eval_problems])]:
        c, d = eval_counts(model, probs, n)
        out[split] = {"correct": c.tolist(), "distinct": d.tolist(),
                      "passk": {k: float(pass_at_k(c, n, k).mean()) for k in ks}}
        print(f"[{tag}] {split}: " + " ".join(f"p@{k}={out[split]['passk'][k]:.3f}" for k in ks)
              + f" | mean distinct correct paths={d.mean():.2f}", flush=True)
    return out

if cached:
    results["base"] = ck["base_results"]
else:
    results["base"] = full_eval("base")
    if args.base_ckpt:
        torch.save({"model": model.state_dict(), "base_results": results["base"]}, args.base_ckpt)
base_model = copy.deepcopy(model).eval()

from collections import defaultdict, Counter
HIST = defaultdict(Counter)   # alg 5: per-problem path visit counts across training

EMB_MU = None
@torch.no_grad()
def base_embed(prompts, gens):
    """Mean-pooled final-layer hidden states of the frozen base model over the path tokens."""
    global EMB_MU
    x = pad([[s, t, s] + g for (s, t), g in zip(prompts, gens)])
    enc = model if args.eigen_src == "policy" else base_model
    was_training = enc.training; enc.eval()
    _, hid = enc(x, return_hidden=True)
    enc.train(was_training)
    m = torch.zeros(x.shape)
    for i, g in enumerate(gens): m[i, 2:3 + len(g)] = 1.0   # leading s + generated nodes
    z = (hid * m[..., None]).sum(1) / m.sum(1, keepdim=True)
    if args.eigen_src == "policy":
        return F.normalize(z - z.mean(0, keepdim=True), dim=-1)  # policy drifts: re-center every batch
    if EMB_MU is None: EMB_MU = z.mean(0, keepdim=True)    # global center, fixed after first batch
    return F.normalize(z - EMB_MU, dim=-1)

def loo_eigen_bonus(prompts, gens, r, z=None):
    """LOO EigenScore: marginal log-det of each correct rollout's embedding vs the other correct ones,
    = log(residual^2 + a) after (ridge) projection onto the others; rescaled to [0, 1].
    z: optional precomputed unit-norm embeddings, shape (n_groups, G, D)."""
    a = args.eigen_alpha
    Gn = r.shape[1]
    if z is None:
        z = base_embed(prompts, gens).view(r.shape[0], Gn, -1)
    bonus = torch.zeros_like(r)
    for gi in range(r.shape[0]):
        ok = (r[gi] > 0).nonzero().flatten()
        if len(ok) == 0: continue
        Z = z[gi, ok]
        K = Z @ Z.T + a * torch.eye(len(ok))
        full = torch.logdet(K)
        for jj, j in enumerate(ok.tolist()):
            keep = [q for q in range(len(ok)) if q != jj]
            sub = torch.logdet(K[keep][:, keep]) if keep else torch.tensor(0.0)
            gain = full - sub                                  # in [log a, log(1 + a)]
            bonus[gi, j] = ((gain - math.log(a)) / (math.log(1 + a) - math.log(a))).clamp(0, 1)
    return bonus

def novelty_bonus(prompts, gens, r):
    """Per rollout: 1 - mean edge-set Jaccard overlap with the *other correct* rollouts in its group.
    Only correct rollouts get a bonus, so novelty can't be bought with invalid paths."""
    Gn = r.shape[1]
    bonus = torch.zeros_like(r)
    for gi in range(r.shape[0]):
        edges = []
        for j in range(Gn):
            (s, t), g = prompts[gi * Gn + j], gens[gi * Gn + j]
            nodes = [s] + [v for v in g if v < N]
            edges.append(set(zip(nodes[:-1], nodes[1:])))
        ok = [j for j in range(Gn) if r[gi, j] > 0]
        for j in ok:
            others = [k for k in ok if k != j]
            if not others: bonus[gi, j] = 1.0; continue
            jac = [len(edges[j] & edges[k]) / len(edges[j] | edges[k]) for k in others]
            bonus[gi, j] = 1.0 - sum(jac) / len(jac)
    return bonus

def q_loss(prompts, gens):
    """Wang et al. 2025: logits are Q-values; squared TD error with max bootstrap, process reward."""
    R = args.q_reward
    seqs, rew, term_idx = [], [], []
    for (s, t), g in zip(prompts, gens):
        u, rs, keep = s, [], []
        for v in g:
            keep.append(v)
            if v >= N or not adj[u, v]: rs.append(-R); break   # invalid hop: terminal
            if v == t: rs.append(R); break                      # reached target: terminal
            rs.append(0.0); u = v
        terminal = len(rs) > 0 and rs[-1] != 0.0
        seqs.append([s, t, s] + keep); rew.append(rs); term_idx.append(terminal)
    x = pad([q + [PAD] for q in seqs])
    logits = model(x)                                   # logits[:, i] scores x[:, i+1]
    T = max(len(r) for r in rew)
    act = x[:, 3:3 + T]
    q_taken = logits[:, 2:2 + T].gather(-1, act.clamp(max=V - 1)[..., None]).squeeze(-1)
    with torch.no_grad():
        nxt = (logits[:, 3:3 + T].logsumexp(-1) if args.soft_q
               else logits[:, 3:3 + T].max(-1).values)
    target = torch.zeros_like(q_taken); m = torch.zeros_like(q_taken)
    for i, rs in enumerate(rew):
        L = len(rs)
        m[i, :L] = 1.0
        target[i, :L] = torch.tensor(rs) + nxt[i, :L]
        if term_idx[i]: target[i, L - 1] = rs[-1]       # no bootstrap past a terminal
    return (((q_taken - target) ** 2) * m).sum() / m.sum()

# ---------------- stage 2: RL (GRPO-style, no KL) ----------------
opt = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, weight_decay=0.0)
G = args.group
results["rl_curve"] = []
for step in range(args.rl_steps):
    probs = random.sample(B, args.rl_prompts)
    prompts = [pq for pq in probs for _ in range(G)]
    gens = sample(base_model if (args.algo == "q" and args.offpolicy) else model, prompts)
    r = torch.tensor([verify(s, t, g) for (s, t), g in zip(prompts, gens)]).view(-1, G)
    all_ok = (r.min(1).values > 0)                       # groups where every rollout is correct
    results.setdefault("frac_all_correct", []).append(all_ok.float().mean().item())
    if args.algo == "q":
        model.train()
        loss = q_loss(prompts, gens)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == args.rl_steps - 1:
            print(f"q {step} reward {r.mean().item():.3f} td_loss {loss.item():.3f}", flush=True)
            results["rl_curve"].append((step, r.mean().item()))
        continue
    if args.novelty > 0:
        r = r + args.novelty * novelty_bonus(prompts, gens, r)
    if args.eigen > 0 and args.eigen_src != "grad":
        r = r + args.eigen * loo_eigen_bonus(prompts, gens, r)
    if args.ucb > 0:  # alg 5: historical outcome counts per problem (outcome = the path itself)
        for gi, pq in enumerate(probs):
            for j in range(G):
                if r[gi, j] > 0:
                    r[gi, j] += args.ucb / math.sqrt(1 + HIST[pq][tuple(gens[gi * G + j])])
    if args.pkpo_k > 0:  # alg 2: unbiased pass@k per-sample transform (binary rewards)
        k = args.pkpo_k
        if args.pkpo_anneal:
            k = max(1, round(args.pkpo_k - (args.pkpo_k - 1) * step / max(1, args.rl_steps - 1)))
        rb = (r > 0).float()
        for gi in range(rb.shape[0]):
            c = int(rb[gi].sum())
            if c == 0 or c == G: continue   # all-wrong / all-correct: transform is constant
            # correct: every k-subset containing it succeeds -> 1
            # wrong:   P(some other member of a random k-subset containing it is correct)
            fail = math.comb(G - 1 - c, k - 1) / math.comb(G - 1, k - 1) if k > 1 else 1.0
            r[gi] = torch.where(rb[gi] > 0, torch.tensor(1.0), torch.tensor(1.0 - fail))
    adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
    seqs = [[s, t, s] + g for (s, t), g in zip(prompts, gens)]
    x = pad(seqs)
    model.train()
    logits, hid = model(x[:, :-1], return_hidden=True)
    lsm = F.log_softmax(logits, -1)
    logp = lsm.gather(-1, x[:, 1:, None]).squeeze(-1)
    m = torch.zeros_like(logp)
    for i, g in enumerate(gens): m[i, 2:2 + len(g)] = 1.0  # only generated tokens
    if args.grad_div > 0:
        with torch.no_grad():
            # exact per-rollout grad of sum log p w.r.t. the head weights: sum_t (onehot - p) h^T
            resid = F.one_hot(x[:, 1:].clamp(max=V - 1), V).float() - lsm.exp()
            gvec = torch.einsum("btv,btd->bvd", resid * m[..., None], hid).reshape(len(gens), -1)
            gvec = gvec.view(-1, G, gvec.shape[-1])
            w = torch.ones(gvec.shape[0], G)
            for gi in range(gvec.shape[0]):
                ok = (r[gi] > 0).nonzero().flatten()
                if len(ok) < 2: continue
                gs = gvec[gi, ok]
                loo = (gs.sum(0, keepdim=True) - gs) / (len(ok) - 1)
                d = 1 - F.cosine_similarity(gs, loo, dim=-1)
                if args.grad_div_add:
                    r[gi, ok] += args.grad_div * d   # additive bonus: creates signal in all-correct groups
                elif d.mean() > 1e-6:
                    w[gi, ok] = (1 - args.grad_div) + args.grad_div * d / d.mean()
            if args.grad_div_add:
                adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
            else:
                w = w.view(-1)
                adv = torch.where(adv > 0, adv * w, adv)  # only reweight successful (positive-advantage) rollouts
    if args.unlikely > 0:  # alg 3: penalize the most likely correct rollouts (He, Fried & Welleck)
        with torch.no_grad():
            seq_lp = (logp * m).sum(1).view(-1, G)
            for gi in range(r.shape[0]):
                ok = (r[gi] > 0).nonzero().flatten()
                if len(ok) < 2: continue
                lp = seq_lp[gi, ok]
                frac = (lp[None, :] < lp[:, None]).sum(1).float() / (len(ok) - 1)  # 1 = most likely
                r[gi, ok] = r[gi, ok] * (1 - args.unlikely * frac)
            adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
    if args.nsr >= 0:  # alg 4: W-REINFORCE (Zhu et al.): small weight on positives, full weight on negatives
        adv = torch.where(r.view(-1) > 0, torch.tensor(args.nsr), torch.tensor(-1.0))
    if args.eigen > 0 and args.eigen_src == "grad":
        with torch.no_grad():
            # embeddings = exact per-rollout head gradients of log p (current policy), unit-normalized
            resid = F.one_hot(x[:, 1:].clamp(max=V - 1), V).float() - lsm.exp()
            gvec = torch.einsum("btv,btd->bvd", resid * m[..., None], hid).reshape(len(probs), G, -1)
            r = r + args.eigen * loo_eigen_bonus(prompts, gens, r, z=F.normalize(gvec, dim=-1))
            adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
    if args.fake > 0 and all_ok.any():
        with torch.no_grad():
            # "fake-wrong" gradient of rollout i = gbar - g_i; its norm scores how distinct i is.
            # Positive-only: in all-correct groups (GRPO adv == 0), push up the most distinct rollouts.
            resid = F.one_hot(x[:, 1:].clamp(max=V - 1), V).float() - lsm.exp()
            gvec = torch.einsum("btv,btd->bvd", resid * m[..., None], hid).reshape(len(probs), G, -1)
            adv = adv.view(-1, G).clone()
            for gi in all_ok.nonzero().flatten().tolist():
                s = (gvec[gi] - gvec[gi].mean(0, keepdim=True)).norm(dim=-1)
                if s.max() - s.min() > 1e-6:
                    adv[gi] = adv[gi] + args.fake * (s - s.min()) / (s.max() - s.min())  # adds to any eigen adv
            adv = adv.view(-1)
    loss = -((logp * m).sum(1) * adv).sum() / m.sum()
    opt.zero_grad(); loss.backward()
    if args.clip_grad > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
    opt.step()
    if args.ucb > 0:
        for gi, pq in enumerate(probs):
            for j in range(G):
                HIST[pq][tuple(gens[gi * G + j])] += 1
    if step % 25 == 0 or step == args.rl_steps - 1:
        dc = np.mean([len({tuple(gens[gi * G + j]) for j in range(G)
                           if verify(*prompts[gi * G + j], gens[gi * G + j])}) for gi in range(len(probs))])
        fa = np.mean(results["frac_all_correct"][-25:])
        print(f"rl {step} reward {r.mean().item():.3f} distinct_correct/group {dc:.2f} all_correct_groups {fa:.2f}", flush=True)
        results["rl_curve"].append((step, r.mean().item()))

results["rl"] = full_eval("rl")
with open(args.out, "w") as f: json.dump(results, f)
print("saved", args.out)
