"""StS2 combat puzzles. Needs the sim checkout (STS2_REPO, default ~/projects/sts2-rl-agent).
Run: python -m pytest tests/test_sts_puzzles.py"""
import json
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
pytest.importorskip("envs.sts_puzzles.sim")
from envs.sts_puzzles import env as E, generator as G, metrics as M, sim, solver as S  # noqa: E402

# A survive puzzle whose enemy turn runs a closure-based monster move (Flyconid). Plain deepcopy got
# this wrong: the cloned enemy attacked through the original creature.
FLY = {"char": "Ironclad", "seed": 920069212, "hp": 26, "energy": 3,
       "hand": [["DEFEND_IRONCLAD", False], ["FIGHT_ME", False], ["RAGE_CARD", False], ["STRIKE_IRONCLAD", True]],
       "enemies": [{"mod": "act1", "fn": "create_flyconid", "hp": 39, "block": 0}],
       "player_powers": [], "goal": {"type": "survive", "max_loss": 0}}
FLY_SEQ = [("Defend", None), ("Rage", None), ("FightMe", 0)]


def _run(spec, seq):
    c = sim.build(spec)
    assert all(sim.apply(c, a) for a in seq)
    c.end_player_turn()
    return sim.signature(c)


def test_clone_matches_fresh_and_is_independent():
    c = sim.build(FLY)
    for a in FLY_SEQ:
        assert sim.apply(c, a)
    before = sim.signature(c)
    d = sim.clone(c)
    d.end_player_turn()
    assert sim.signature(c) == before            # original untouched
    assert sim.signature(d) == _run(FLY, FLY_SEQ)  # clone == fresh replay
    assert d.player.current_hp == 25              # 8 dmg + 1 str vs 8 block


def test_replay_deterministic():
    """Replaying a found solution twice (fresh builds) gives identical results and end states."""
    for i in range(30):
        spec = G.sample_spec(random.Random(i), goal="lethal" if i % 2 else "survive")
        try:
            r = S.solve(spec, max_nodes=3000)
        except S.TooBig:
            continue
        for w in r["wins"][:3]:
            assert sim.replay(spec, list(w)) == sim.replay(spec, list(w)) == (True, True)
            assert _run(spec, list(w)) == _run(spec, list(w))


@pytest.mark.parametrize("goal", ["lethal", "survive"])
def test_solver_matches_replay_enumerator(goal):
    checked = 0
    for i in range(40):
        spec = G.sample_spec(random.Random(1000 + i), goal=goal)
        try:
            a, b = S.solve(spec, max_nodes=800), S.solve_by_replay(spec, max_nodes=800)
        except S.TooBig:
            continue
        assert a["n_legal"] == b["n_legal"] and sorted(a["wins"]) == sorted(b["wins"])
        checked += 1
    assert checked >= 20


def test_text_roundtrip():
    seq = [("Strike", 0), ("Inflame", None), ("Bash+", 1)]
    assert S.fmt(seq) == "Strike>e0 Inflame Bash+>e1 END"
    assert E.parse_text(S.fmt(seq)) == seq
    assert E.parse_completion(E.completion_tokens(seq)) == seq
    assert E.parse_completion(["Strike", "e0"]) is None          # no END
    assert E.parse_completion(["e0", "END"]) is None


def test_metrics():
    a, b = [("Strike", 0), ("Bash", 0)], [("Bash", 0), ("Strike", 0)]
    assert M.norm_edit(a, a) == 0 and M.norm_edit(a, b) == 1.0
    assert M.distinct_n([a, b], 1) == 0.5 and M.distinct_n([a, b], 2) == 1.0
    assert M.coverage([tuple(a)], [tuple(a), tuple(b)]) == 0.5
    assert M.mean_pairwise_edit([a, a, b]) == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def tiny_env(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sts") / "pools")
    subprocess.run([sys.executable, "-m", "envs.sts_puzzles.build_dataset", "--sft", "60", "--rl", "12",
                    "--heldout", "6", "--workers", "4", "--out", out], cwd=ROOT, check=True, capture_output=True)
    return out


@pytest.mark.parametrize("mode", ["minimal", "multiset", "seq"])
def test_env_verify(tiny_env, mode):
    env = E.StsPuzzles(data=tiny_env, canonical_mode=mode, replay_check=1.0)
    rng = random.Random(0)
    recs = [json.loads(l) for split in ("rl", "heldout") for l in open(os.path.join(tiny_env, f"{split}.jsonl"))]
    assert len(recs) == len(env.puz) == 18
    for p, rec in enumerate(recs):
        assert len(env.prompt(p)) == env.prompt_len
        assert 3 <= rec["n_wins"] <= 30 and rec["frac"] <= 0.2 and rec["n_minimal_ms"] >= 2
        sols = env.solutions(p)
        assert len(sols) == {"seq": rec["n_wins"], "multiset": rec["n_multisets"], "minimal": rec["n_minimal_ms"]}[mode]
        for s in sols:
            for toks in env.solution_tokens(p, s):
                assert toks[-1] == env.END and len(toks) <= env.max_new
                assert env.verify(p, toks) == 1.0 and env.canonical(p, toks) == s
        g = env.sft_example(p, rng)
        assert env.verify(p, g) == 1.0
        assert env.verify(p, [env.END]) == 0.0          # doing nothing never wins
        assert env.verify(p, g[:-1]) == 0.0             # missing END
        assert all(rec["core"][i] in rec["minimal"] for i in range(rec["n_wins"]))
        assert sorted(S.minimal([tuple(E.parse_text(w)) for w in rec["wins"]])) == \
            sorted(tuple(E.parse_text(rec["wins"][i])) for i in rec["minimal"])
    for _ in range(50):
        pr, tg = env.sft_sequence(rng)
        assert len(pr) == env.prompt_len and tg[-1] == env.END and len(tg) <= env.max_new


def test_heldout_hands_disjoint(tiny_env):
    hands = {split: {tuple(map(tuple, json.loads(l)["spec"]["hand"])) for l in open(os.path.join(tiny_env, f"{split}.jsonl"))}
             for split in ("sft", "rl", "heldout")}
    assert not hands["heldout"] & (hands["sft"] | hands["rl"])


def test_distance_and_metrics(tiny_env):
    env = E.StsPuzzles(data=tiny_env, distance="core")
    tok = lambda seq: [env.stoi[t] for t in E.completion_tokens(seq)]
    for p, pz in enumerate(env.puz):
        for i, w in enumerate(pz.wins):
            c = pz.core[i]
            assert env.distance(p, tok(w), tok(pz.wins[c])) == 0.0      # an alias of its own core
        m = env.sample_metrics(p, [tok(w) for w in pz.wins] + [[env.END]])
        assert m["cov_seq"] == 1.0 and m["cov_multiset"] == 1.0
        assert m["pad_rate"] == pytest.approx(1 - len(pz.minimal) / len(pz.wins))
