"""Diversity signals. Every bonus is in [0, 1], is computed per group of G rollouts of one problem, and
is nonzero only on correct rollouts (so diversity can't be bought with wrong answers).

r: (n_groups, G) reward tensor; z: (n_groups, G, D) embeddings.
"""
import math
import torch
import torch.nn.functional as F


def novelty_bonus(env, problems, gen_lists, r):
    """Mean task distance (env.distance) to the *other correct* rollouts in the group.
    A lone correct rollout gets 1. For graphs: 1 - mean edge-Jaccard overlap."""
    nG, G = r.shape
    bonus = torch.zeros(nG, G)
    rc = (r > 0).cpu()
    for gi in range(nG):
        ok = rc[gi].nonzero().flatten().tolist()
        q = problems[gi * G]
        for j in ok:
            others = [k for k in ok if k != j]
            if not others:
                bonus[gi, j] = 1.0
                continue
            a = gen_lists[gi * G + j]
            bonus[gi, j] = sum(env.distance(q, a, gen_lists[gi * G + k]) for k in others) / len(others)
    return bonus.to(r.device)


def loo_eigen_bonus(z, r, alpha):
    """LOO EigenScore: marginal log-det of each correct rollout's embedding vs the other correct ones,
    log(residual^2 + a), rescaled from [log a, log(1+a)] to [0, 1].

    Uses logdet K - logdet K_{-j} = -log (K^{-1})_{jj}. Wrong rollouts are zeroed out of the Gram
    matrix, which leaves them decoupled (diagonal = a) and so out of every correct rollout's LOO set."""
    ok = (r > 0).to(z.dtype)
    Z = z.double() * ok.double()[..., None]
    G = Z.shape[1]
    K = Z @ Z.transpose(1, 2) + alpha * torch.eye(G, dtype=Z.dtype, device=Z.device)
    gain = -torch.log(torch.linalg.inv(K).diagonal(dim1=1, dim2=2))
    b = ((gain - math.log(alpha)) / (math.log(1 + alpha) - math.log(alpha))).clamp(0, 1)
    return (b * ok.double()).to(r.dtype)


def head_grads(lsm, hid, tgt, m):
    """Exact per-rollout gradient of sum_t log p(token_t) w.r.t. the output head weights:
    sum_t (onehot_t - p_t) h_t^T. lsm (B,T,V) log-probs, hid (B,T,D), tgt (B,T), m (B,T) mask."""
    V = lsm.shape[-1]
    resid = F.one_hot(tgt.clamp(max=V - 1), V).to(lsm.dtype) - lsm.exp()
    return torch.einsum("btv,btd->bvd", resid * m[..., None], hid).flatten(1)


def mean_pool(hid, m):
    return (hid * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)


def grad_div(gvec, r, scale, additive):
    """Cosine distance of each correct rollout's head gradient to the LOO mean of the other correct ones.
    additive: returns a reward bonus (scale * d). Otherwise returns a weight for positive advantages."""
    nG, G = r.shape
    out = torch.zeros_like(r) if additive else torch.ones_like(r)
    for gi in range(nG):
        ok = (r[gi] > 0).nonzero().flatten()
        if len(ok) < 2:
            continue
        gs = gvec[gi, ok]
        loo = (gs.sum(0, keepdim=True) - gs) / (len(ok) - 1)
        d = 1 - F.cosine_similarity(gs, loo, dim=-1)
        if additive:
            out[gi, ok] = scale * d
        elif d.mean() > 1e-6:
            out[gi, ok] = (1 - scale) + scale * d / d.mean()
    return out


def fake_reward_adv(gvec, all_ok):
    """All-correct groups (GRPO advantage 0): advantage = min-max scaled ||g_i - gbar||, positive only.
    gbar - g_i is exactly the gradient from pretending rollout i was wrong."""
    s = (gvec - gvec.mean(1, keepdim=True)).norm(dim=-1)
    lo, hi = s.min(1, keepdim=True).values, s.max(1, keepdim=True).values
    a = torch.where(hi - lo > 1e-6, (s - lo) / (hi - lo + 1e-12), torch.zeros_like(s))
    return a * all_ok[:, None].to(a.dtype)


def unlikeliness(r, seq_lp, beta):
    """He, Fried & Welleck: rank correct rollouts by log p; the most likely gets reward x (1 - beta)."""
    r = r.clone()
    for gi in range(r.shape[0]):
        ok = (r[gi] > 0).nonzero().flatten()
        if len(ok) < 2:
            continue
        lp = seq_lp[gi, ok]
        frac = (lp[None, :] < lp[:, None]).sum(1).to(r.dtype) / (len(ok) - 1)  # 1 = most likely
        r[gi, ok] = r[gi, ok] * (1 - beta * frac)
    return r


def pkpo(r, k):
    """Unbiased pass@k per-sample transform for binary rewards (PKPO)."""
    rb = (r > 0).to(r.dtype)
    G = r.shape[1]
    out = r.clone()
    for gi in range(r.shape[0]):
        c = int(rb[gi].sum())
        if c == 0 or c == G:
            continue  # transform is constant
        fail = math.comb(G - 1 - c, k - 1) / math.comb(G - 1, k - 1) if k > 1 else 1.0
        out[gi] = torch.where(rb[gi] > 0, torch.ones_like(rb[gi]), torch.full_like(rb[gi], 1.0 - fail))
    return out
