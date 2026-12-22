"""envs/progsyn checks. Run: python3 -m pytest tests/test_progsyn.py (or python3 tests/test_progsyn.py).

1. The enumerator against an independent recursive evaluator, and solution sets against brute force.
2. Problems and splits identical to the original script's env (envs/progsyn/legacy/env.py).
3. Interface: verify / canonical / solution_tokens / distance / sample_metrics / token_exact_metrics.
4. The converted base checkpoint gives the legacy model's logits, and its teacher-forced solution mass
   matches sampling.
"""
import os, random, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import numpy as np
import torch

from envs.base import make_env
from envs.progsyn.env import OPS

ENV = make_env("progsyn", 0)
CKPT = os.path.join(ROOT, "checkpoints/progsyn/base_s8k.pt")


def ev(env, toks, x):
    it = iter(toks)
    def go():
        t = next(it)
        if t == env.X: return x
        if t < env.C: return t
        a, b = go(), go()
        return {"+": (a + b) % env.P, "-": (a - b) % env.P, "*": (a * b) % env.P, "max": max(a, b)}[OPS[t - env.OP0]]
    return go()


def test_enumerator():
    env = ENV
    assert len(env.programs) == 204105 and len(env.funcs) == 1788
    for i in random.Random(0).sample(range(len(env.programs)), 5000):
        assert [ev(env, env.programs[i], x) for x in range(env.P)] == list(env.prog_vec[i])
    for pb in env.splits["heldout"][:3]:
        bf = {i for i, t in enumerate(env.programs) if all(ev(env, t, x) == y for x, y in zip(pb.xs, pb.ys))}
        assert bf == set(env._sols(pb)[0].tolist())


def test_splits_match_legacy():
    from envs.progsyn.legacy.env import Env as Legacy
    old = Legacy(seed=0, max_eval=400)
    key = lambda ps: [(p.xs, p.ys, p.target) for p in ps]   # the two Problem classes differ
    assert key(ENV.splits["sft"]) == key(old.sft) and key(ENV.splits["rl"]) == key(old.rl)
    assert key(ENV.splits["heldout"][:400]) == key(old.heldout)
    assert ENV.prompt_len == old.prompt_len and ENV.vocab == old.V and ENV.EOS == old.EOS


def test_val_and_rl_pool():
    k = lambda ps: [(p.xs, p.ys) for p in ps]
    big = make_env("progsyn", 0, sft_pool="all", rl_pool=8000)
    assert len(ENV.splits["heldout"]) == 400 and len(ENV.splits["val"]) == 674
    assert k(big.splits["heldout"]) == k(ENV.splits["heldout"]) and k(big.splits["val"]) == k(ENV.splits["val"])
    assert k(big.splits["rl"][:1074]) == k(ENV.splits["rl"]) and len(set(k(big.splits["rl"]))) == 8000
    ev = set(k(ENV.splits["heldout"] + ENV.splits["val"]))
    assert not ev & set(k(big.splits["rl"])) and not ev & set(k(big.splits["sft"]))
    assert not set(k(ENV.splits["rl"])) & set(k(big.splits["sft"]))


def test_interface():
    env, rng = ENV, random.Random(0)
    for pb in env.splits["rl"][:20]:
        pid, fid = env._sols(pb)
        assert env.solutions(pb) == sorted(int(f) for f in fid)
        # solution_tokens partitions the satisfying programs by function
        toks = [tuple(t) for f in env.solutions(pb) for t in env.solution_tokens(pb, f)]
        assert len(toks) == len(set(toks)) == len(pid)
        for f in env.solutions(pb):
            for t in env.solution_tokens(pb, f):
                assert env.verify(pb, t) == 1.0 and env.canonical(pb, t) == f
        a, b = env.sft_example(pb, rng), env.sft_example(pb, rng)
        assert env.verify(pb, a) == 1.0 and len(a) <= env.max_new and a[-1] == env.EOS
        assert env.verify(pb, a[:-1]) == 0.0 and env.verify(pb, a + [env.EOS]) == 0.0
        for lvl in ("syn", "sem"):
            env.dist_level = lvl
            assert 0.0 <= env.distance(pb, a, b) <= 1.0 and env.distance(pb, a, a) == 0.0
        env.dist_level = "syn"
        m = env.sample_metrics(pb, [a, b, a[:-1]])
        assert 0 < m["syn_cov"] <= 2 / len(pid) and m["spell_per_func"] >= 1
        # uniform model -> syntactic KL 0
        assert abs(env.token_exact_metrics(pb, None, np.zeros(len(pid)))["syn_kl"]) < 1e-9
    # semantic distance: two spellings of one function are at distance 0
    pb = env.splits["rl"][0]
    f = next(f for f in env.solutions(pb) if len(env.solution_tokens(pb, f)) > 1)
    s1, s2 = env.solution_tokens(pb, f)[:2]
    env.dist_level = "sem"
    assert env.distance(pb, s1, s2) == 0.0
    env.dist_level = "syn"
    assert env.distance(pb, s1, s2) > 0.0


def _load():
    from core.model import GPT, load_checkpoint
    cfg, sd = load_checkpoint(CKPT)
    m = GPT(**cfg); m.load_state_dict(sd)
    return m.eval()


def test_checkpoint_matches_legacy_model():
    if not os.path.exists(CKPT): return
    import torch.nn as nn
    m = _load()
    # the legacy model: nn.MultiheadAttention with a boolean causal mask
    x = torch.tensor([ENV.prompt(pb) + ENV.sft_example(pb, random.Random(i)) for i, pb in enumerate(ENV.splits["heldout"][:64])
                      if len(ENV.sft_example(pb, random.Random(i))) == 8])
    h = m.tok(x) + m.pos(torch.arange(x.shape[1]))
    mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
    with torch.no_grad():
        for b in m.blocks:
            a = b.ln1(h)
            h = h + b.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
            h = h + b.mlp(b.ln2(h))
        ref = m.head(m.ln(h))
        assert torch.allclose(m(x), ref, atol=1e-4)


def test_exact_mass_matches_sampling():
    if not os.path.exists(CKPT): return
    from core.eval import exact_metrics, sample, gens_to_lists
    m = _load()
    torch.manual_seed(0)
    probs = ENV.splits["heldout"][:3]
    ex, _, extra = exact_metrics(m, ENV, probs)
    assert len(extra["syn_kl"]) == 3 and all(np.isfinite(extra["syn_kl"]))
    n = 4096
    for pb, lv in zip(probs, ex["logp_valid"]):
        _, g = sample(m, ENV, [pb] * n)
        frac = np.mean([ENV.verify(pb, t) for t in gens_to_lists(ENV, g)])
        se = np.sqrt(max(frac * (1 - frac), 1e-4) / n)
        assert abs(np.exp(lv) - frac) < 4 * se + 1e-3, (np.exp(lv), frac)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(k, "ok")
