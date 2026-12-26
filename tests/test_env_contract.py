"""What every environment must satisfy (ENV_GUIDE.md). A new env needs one line in ENVS."""
import os, random, sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from envs.base import make_env

ENVS = {
    "graph_paths": dict(n_nodes=200, edge_p=0.03, sft_frac=0.1, min_dist=4),
    "sat": {}, "subset": {}, "latin": {}, "queens": {}, "progsyn": {},
    "sts_puzzles": dict(n_val=624), "mastermind": {}, "traces": {}, "homotopy": {}, "ctxdag": {}, "intervals": {},
}


@pytest.mark.parametrize("name", ENVS)
def test_contract(name):
    if name == "sts_puzzles" and not os.path.exists("envs/sts_puzzles/data/lethal_v1/rl.jsonl"):
        pytest.skip("StS dataset not built")
    env, rng = make_env(name, 0, **ENVS[name]), random.Random(0)
    for split in ("rl", "val", "heldout"):
        probs = list(env.splits[split])
        for q in rng.sample(probs, min(50, len(probs))):
            assert len(env.prompt(q)) == env.prompt_len
            sols = list(env.solutions(q))
            assert sols and len(set(sols)) == len(sols)
            for s in sols:                                    # every spelling is correct and maps back to its solution
                for gen in env.solution_tokens(q, s):
                    assert len(gen) <= env.max_new and max(gen) < env.vocab
                    assert env.verify(q, gen) == 1.0 and env.canonical(q, gen) == s
            a, b = (env.solution_tokens(q, rng.choice(sols))[0] for _ in range(2))
            assert env.distance(q, a, a) == 0 and 0 <= env.distance(q, a, b) <= 1
            assert abs(env.distance(q, a, b) - env.distance(q, b, a)) < 1e-9
    key = lambda s: {tuple(env.prompt(q)) for q in env.splits[s]}
    rl, val, held = key("rl"), key("val"), key("heldout")
    assert not rl & val and not rl & held and not val & held
    sft = {tuple(env.sft_sequence(rng)[0]) for _ in range(5000)}
    assert not sft & (val | held)                             # SFT never sees a prompt we evaluate on
