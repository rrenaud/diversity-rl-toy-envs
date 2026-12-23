"""scripts/check_env.py: the pass / FAIL / unclear rules, and that --rl_subset equals the env's own smaller pool."""
import json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import check_env as C
from envs.base import make_env


def stats(growth=0.0, loss=0.3, se=0.01):
    return dict(growth=growth, growth_se=se, p1_rl=.5, p1_unseen=.5, cov_base=.9, cov=.9 - loss, loss=loss, loss_se=se)


def status(cells):
    return {c[0]: c[3] for c in C.judge_pilot(cells)}


def test_limit():
    assert C.limit(-0.2, 0.01, 0.05) == C.PASS and C.limit(0.05, 0.0, 0.05) == C.PASS
    assert C.limit(0.10, 0.02, 0.05) == C.FAIL and C.limit(0.10, 0.06, 0.05) == C.UNCLEAR


def test_good_env_passes():
    s = status([("planned", 20000, .6, stats()), ("small", 1000, 12.8, stats(.2, .45))])
    assert set(s.values()) == {C.PASS} and len(s) == 3      # the small pool's own gap is not held against the env


def test_collapse_that_is_mostly_memorization_fails():
    s = status([("planned", 20000, .6, stats(loss=.12)), ("small", 1000, 12.8, stats(.2, .5))])
    assert s["share of loss from repeats"] == C.FAIL


def test_no_collapse_and_no_large_pool():
    key = "coverage lost with few repeats"
    assert status([("planned", 20000, .6, stats(loss=-.1))])[key] == C.FAIL
    s = status([("planned", 1432, 8.9, stats(.2, .5))])      # collapses, but memorization can't be ruled out
    assert s[key] == C.UNCLEAR and s["gap added by RL"] == C.FAIL


def test_large_pool_decides_collapse():
    s = status([("planned", 1074, 11.9, stats(.3, .45)), ("large", 8000, 1.6, stats(.1, .35))])
    assert s == {"gap added by RL": C.FAIL, "coverage lost with few repeats": C.PASS, "share of loss from repeats": C.PASS}


def test_reuse_needs_identical_settings(tmp_path):
    a, cfg = C.parse_flags("--env latin --rl_lr 3e-4 --base_ckpt x.pt --rl_subset 1000")
    f = tmp_path / "r.json"
    old = {k: v for k, v in vars(a).items() if k != "rl_subset"}      # older runs lack the flag
    f.write_text(json.dumps(dict(rl_pool=1000, env_cfg={"n_rl": 1000}, args={**old, "rl_seed": 1})))
    assert C.matches(f, a, cfg, 1000, 1)
    assert not C.matches(f, a, cfg, 20000, 1) and not C.matches(f, a, cfg, 1000, 0)
    f.write_text(json.dumps(dict(rl_pool=1000, env_cfg={}, args={**old, "rl_seed": 1, "kl_base": 0.1})))
    assert not C.matches(f, a, cfg, 1000, 1)


def test_subset_is_the_smaller_pool():
    big, small = make_env("latin", 0, n_rl=1500), make_env("latin", 0, n_rl=1000)
    assert big.splits["rl"][:1000] == small.splits["rl"] and big.splits["val"] == small.splits["val"]


def test_queens_sampler_skips_unseen_prompts():
    a, _ = C.parse_flags("--env queens")
    s = {c[0]: c[3] for c in C.paper(make_env("queens", 0), a, 5000)[1]}
    assert s["draws per prompt"] == C.FAIL and s["SFT sampler hits unseen prompts"] == C.PASS
