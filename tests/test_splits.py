"""The val split: disjoint from RL and held-out in every env, and held-out problems unchanged by it."""
import os, random, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from envs.base import make_env

GRAPH = dict(n_nodes=200, edge_p=0.03, sft_frac=0.1, min_dist=4)
STS = "envs/sts_puzzles/data/lethal_v1"


def check(env, sizes):
    rl, held, val = (set(env.splits[s]) for s in ("rl", "heldout", "val"))
    assert (len(env.splits["heldout"]), len(env.splits["val"])) == sizes
    assert not val & rl and not val & held and not rl & held


def test_graph():
    env, old = make_env("graph_paths", 0, **GRAPH), make_env("graph_paths", 0, n_heldout=10 ** 6, **GRAPH)
    check(env, (400, 177))
    assert env.splits["heldout"] + env.splits["val"] == old.splits["heldout"] and env.splits["rl"] == old.splits["rl"]


@pytest.mark.parametrize("task", ["queens", "latin", "subset", "sat"])
def test_tiny(task):
    env = make_env(task, 0, n_rl=1500)
    check(env, (400, 624))
    old = make_env(task, 0, n_rl=1000, n_heldout=1024)
    assert env.splits["heldout"] + env.splits["val"] == old.splits["heldout"]
    assert env.splits["rl"][:1000] == old.splits["rl"][:1000]   # a smaller pool is a prefix: same "rl" eval problems


@pytest.mark.skipif(not os.path.exists(f"{STS}/rl.jsonl"), reason="StS dataset not built")
def test_sts():
    env, old = make_env("sts_puzzles", 0, n_val=624), make_env("sts_puzzles", 0)
    check(env, (400, 624))
    assert "val" not in old.splits and env.splits["heldout"] == old.splits["heldout"]
    assert env.splits["rl"][:400] == old.splits["rl"][:400]
    hands = [{str(env.puz[i].spec["hand"]) for i in env.splits[s]} for s in ("rl", "val")]
    assert not hands[0] & hands[1]
