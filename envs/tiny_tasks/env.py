"""Tasks from tiny-passk-tasks (tasks.py copied verbatim): 3-SAT, subset sum, Latin square, N-queens.

Problem splits reproduce that package exactly: build_test(T, 2048, seed=12345) gives the test prompts;
test[1024:2048] are the package's final-eval prompts: "heldout" = the first 400 (all our evals use), "val" = the other
624; scripts/check_tiny_bases.py evaluates both, one-to-one with the package's summary.json. "rl" = fresh prompts from `seed`, excluding all 2048 test prompts. "sft" = the RL pool
(only used if a base is trained here; the shipped bases were trained by the package's own train.py).

Every output is canonical (sorted indices for subset sum, fixed-order cells otherwise), so the canonical
id is the output with EOS stripped. Fixed-length tasks generate exactly out_len tokens with no EOS.
"""
import numpy as np

from envs.base import Env
from envs.tiny_tasks.tasks import EOS, PAD, TASKS

TASK_KW = {"sat": dict(n=8, m=20), "subset": dict(n=10, R=20), "latin": dict(k=5, g=8),
           "queens": dict(n=10, r=2)}


def _build_test(T, n, seed, unique=True):
    rng = np.random.default_rng(seed)
    test, seen = [], set()
    while len(test) < n:
        p, S = T.sample_test(rng)
        if not unique or tuple(p) not in seen:
            seen.add(tuple(p)); test.append((p, S))
    return test


class TinyTask(Env):
    def __init__(self, task, seed=0, n_rl=20000, n_heldout=400, **task_kw):
        kw = {**TASK_KW[task], **task_kw}
        self.T = T = TASKS[task](**kw)
        self.name, self.task_kw = f"tiny_{task}", kw
        self.vocab, self.EOS, self.PAD = T.vocab, EOS, PAD
        self.prompt_len, self.max_new = T.prompt_len, T.out_len
        self.fixed = T.fixed
        test = _build_test(T, 2048, seed=12345)
        self._test_prompts = excl = {tuple(p) for p, _ in test}
        self.sols = {tuple(p): S for p, S in test}
        rl, rng, misses = [], np.random.default_rng(10_000 + seed), 0
        while len(rl) < n_rl and misses < 20 * n_rl:   # small prompt spaces (10-queens) run out first
            p, S = T.sample_test(rng)
            q = tuple(p)
            if q in excl or q in self.sols:
                misses += 1
                continue
            self.sols[q] = S; rl.append(q)
        final = [tuple(p) for p, _ in test[1024:2048]]
        self.splits = {"heldout": final[:n_heldout], "val": final[n_heldout:], "rl": rl, "sft": rl}
        self._np_rng = np.random.default_rng(seed + 1)

    def prompt(self, problem):
        return list(problem)

    def _out(self, gen):
        """Generated tokens -> the package's `out` (EOS stripped), or None if malformed."""
        if self.fixed:
            return gen if len(gen) == self.max_new else None
        if not gen or gen[-1] != EOS:
            return None
        return gen[:-1]

    def verify(self, problem, gen):
        o = self._out(gen)
        return float(o is not None and self.T.verify(list(problem), o))

    def canonical(self, problem, gen):
        o = self._out(gen)
        return tuple(o) if o is not None else tuple(gen)

    def solutions(self, problem):
        return sorted(self.sols[problem])

    def solution_tokens(self, problem, sol):
        return [list(sol) if self.fixed else list(sol) + [EOS]]

    def sft_example(self, problem, rng):
        S = self.solutions(problem)
        return self.solution_tokens(problem, S[rng.randrange(len(S))])[0]

    def sft_sequence(self, rng):
        while True:   # as in the package's train.py: never train on a test prompt (matters for 10-queens' small prompt space)
            p, o = self.T.sample_train(self._np_rng)
            if tuple(p) not in self._test_prompts:
                return p, o

    def distance(self, problem, a, b):
        """Subset sum: Jaccard distance of the index sets. Others: normalized Hamming distance."""
        ca, cb = self.canonical(problem, a), self.canonical(problem, b)
        if not self.fixed:
            sa, sb = set(ca), set(cb)
            return 1.0 - len(sa & sb) / max(1, len(sa | sb))
        return sum(x != y for x, y in zip(ca, cb)) / len(ca)
