"""Sampling helpers and evaluation: pass@k, distinct correct (canonical), and exact distribution metrics.

Exact metrics use env.solutions(): the model's probability of every valid solution is computed by
teacher forcing, so they carry no sampling noise.
  logp_valid  log P(model emits some valid solution) = exact pass@1, in log space
  kl_uniform  KL(U || P_valid), U = uniform over the solution set, P_valid = model renormalized on it
  eff_sols    exp(entropy of P_valid): effective number of solutions the model spreads over
  coverage    fraction of the solution set present among the n samples
Optional env hooks add per-problem columns (they land in extra_keys): sample_metrics(problem, gens) from
the n samples, and token_exact_metrics(problem, sol_idx, lp) from the exact log p of every token string
of every solution (e.g. progsyn's syntactic KL, where a solution is a function with many spellings).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


def prompts_tensor(env, problems, device):
    p = torch.tensor([env.prompt(q) for q in problems], device=device)
    stop = torch.tensor([(-1 if env.stop_token(q) is None else env.stop_token(q)) for q in problems], device=device)
    return p, stop


def gens_to_lists(env, gens):
    """(B, T) tensor -> list of generated token lists, cut after PAD (PAD itself never kept)."""
    out = []
    for row in gens.tolist():
        try:
            row = row[: row.index(env.PAD)]
        except ValueError:
            pass
        out.append(row)
    return out


def rewards(env, problems, prompts, gens, gen_lists=None):
    if hasattr(env, "verify_tensor"):
        return env.verify_tensor(prompts, gens)
    gl = gen_lists if gen_lists is not None else gens_to_lists(env, gens)
    return torch.tensor(env.verify_batch(problems, gl), device=gens.device)


def sample(model, env, problems, temp=1.0):
    p, stop = prompts_tensor(env, problems, model.device)
    return p, model.sample(p, stop, env.EOS, env.PAD, env.max_new, temp=temp)


def pass_at_k(c, n, k):
    """Unbiased estimator (Chen et al. 2021), vectorized over problems."""
    c = np.asarray(c)
    out = np.ones(len(c))
    for idx in np.flatnonzero(n - c >= k):
        out[idx] = 1.0 - np.prod(1.0 - k / np.arange(n - c[idx] + 1, n + 1))
    return out


@torch.no_grad()
def seq_logprob(model, env, prompts, gens_list, batch_tokens=1 << 17):
    """Exact log p(gen | prompt) for lists of token lists (teacher forcing). Returns float64 numpy.
    Batches hold at most batch_tokens tokens, to bound activation memory with long prompts."""
    out = []
    bs = max(1, batch_tokens // max(len(p) + len(g) for p, g in zip(prompts, gens_list))) if prompts else 1
    was = model.training
    model.eval()
    for i in range(0, len(gens_list), bs):
        pr, gl = prompts[i:i + bs], gens_list[i:i + bs]
        L = max(map(len, gl))
        x = torch.tensor([p + g + [env.PAD] * (L - len(g)) for p, g in zip(pr, gl)], device=model.device)
        P = len(pr[0])
        lsm = F.log_softmax(model(x[:, :-1]).float(), -1)[:, P - 1:]
        tgt = x[:, P:]
        lp = lsm.gather(-1, tgt[..., None]).squeeze(-1)
        m = torch.tensor([[1.0] * len(g) + [0.0] * (L - len(g)) for g in gl], device=model.device)
        out.append((lp * m).sum(1).double().cpu())
    model.train(was)
    return torch.cat(out).numpy() if out else np.zeros(0)


def exact_metrics(model, env, problems):
    """Per-problem exact metrics from the full solution set."""
    prompts, toks, owner = [], [], []   # owner: (problem idx, solution idx)
    sols = [env.solutions(q) for q in problems]
    for i, (q, S) in enumerate(zip(problems, sols)):
        for j, s in enumerate(S):
            for g in env.solution_tokens(q, s):
                prompts.append(env.prompt(q)); toks.append(g); owner.append((i, j))
    lp = seq_logprob(model, env, prompts, toks)
    per = [np.full(len(S), -np.inf) for S in sols]
    for (i, j), v in zip(owner, lp):
        per[i][j] = np.logaddexp(per[i][j], v)   # several token strings can map to one solution
    tok_extra = {}   # optional env.token_exact_metrics(problem, sol_idx, lp) over every token string
    if hasattr(env, "token_exact_metrics"):
        own, lpa = np.array(owner).reshape(-1, 2), np.asarray(lp)
        for i, q in enumerate(problems):
            sel = own[:, 0] == i
            for k, v in env.token_exact_metrics(q, own[sel, 1], lpa[sel]).items():
                tok_extra.setdefault(k, []).append(v)
    logp_valid, kl, eff = [], [], []
    for a in per:
        if len(a) == 0:
            logp_valid.append(-np.inf); kl.append(float("nan")); eff.append(0.0); continue
        z = np.logaddexp.reduce(a)
        lq = a - z                                   # log P_valid
        logp_valid.append(float(z))
        kl.append(float(np.mean(-math.log(len(a)) - lq)))
        q = np.exp(lq)
        eff.append(float(np.exp(-(q * lq).sum())))
    return {"n_solutions": [len(S) for S in sols], "logp_valid": logp_valid, "kl_uniform": kl,
            "eff_solutions": eff}, sols, tok_extra


@torch.no_grad()
def eval_split(model, env, problems, n, chunk_tokens=1 << 18):
    """Sample n per problem; return per-problem lists (JSON-ready). Sequences are sampled in chunks of at most
    chunk_tokens prompt+generation tokens (the KV cache is ~3 KB/token at d=128, L=3: 256k tokens ~ 0.8 GB, so several runs share a 24 GB GPU)."""
    correct, distinct, coverage = [], [], []
    exact, sols, extra = exact_metrics(model, env, problems)
    # optional env.sample_metrics(problem, gens) -> {name: per-problem float}; joins the exact extras
    seq_len = max(len(env.prompt(q)) for q in problems) + env.max_new
    per_chunk = max(1, chunk_tokens // (n * seq_len))
    for i in range(0, len(problems), per_chunk):
        probs = problems[i:i + per_chunk]
        flat = [q for q in probs for _ in range(n)]
        p, g = sample(model, env, flat)
        gl = gens_to_lists(env, g)
        r = rewards(env, flat, p, g, gl).cpu().numpy()
        for j, q in enumerate(probs):
            ok = {env.canonical(q, gl[j * n + k]) for k in range(n) if r[j * n + k] > 0}
            correct.append(int(r[j * n:(j + 1) * n].sum()))
            distinct.append(len(ok))
            S = set(sols[i + j])
            coverage.append(len(ok & S) / len(S) if S else float("nan"))
            if hasattr(env, "sample_metrics"):
                for k, v in env.sample_metrics(q, [gl[j * n + k] for k in range(n)]).items():
                    extra.setdefault(k, []).append(v)
    return {"correct": correct, "distinct": distinct, "coverage": coverage, **exact, **extra,
            "extra_keys": sorted(extra)}


def summarize_split(d, n, ks):
    c = np.array(d["correct"])
    return {"passk": {k: float(pass_at_k(c, n, k).mean()) for k in ks},
            "distinct": float(np.mean(d["distinct"])),
            "coverage": float(np.nanmean(d["coverage"])),
            "kl_uniform": float(np.nanmean(d["kl_uniform"])),
            "eff_solutions": float(np.mean(d["eff_solutions"])),
            "exact_pass1": float(np.mean(np.exp(d["logp_valid"]))),
            **{k: float(np.nanmean(d[k])) if np.isfinite(d[k]).any() else float("nan") for k in d.get("extra_keys", [])}}
