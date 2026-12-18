"""Toy verifier tasks with many solutions per instance, for pass@k / diversity RL.

Token layout shared by all tasks: 0 PAD, 1 SEP, 2 EOS, task tokens start at 3.
Each task gives:
  sample_train(rng)  -> (prompt, target)   target drawn uniformly from the solution set
  sample_test(rng)   -> (prompt, solutions) full solution set as a set of tuples
  verify(prompt, out) -> bool               out is the generated token list (EOS stripped)
Training targets are uniform over the solution set, so the SFT base is a
"uniform sampler" in the limit; diversity of solutions is measured on `out` tuples,
which are canonical (no syntactic aliasing) for every task here.
"""
import itertools
import numpy as np

PAD, SEP, EOS = 0, 1, 2
B = 3  # first task token


class SAT:
    """Random 3-SAT, n vars, m clauses, satisfiable only. Prompt = 3 literal tokens per clause.
    Output = n bits in var order."""
    name = "sat"

    def __init__(self, n=8, m=20):
        self.n, self.m = n, m
        self.A = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)
        self.bit0 = B + 2 * n
        self.vocab = B + 2 * n + 2
        self.prompt_len = 3 * m + 1
        self.out_len = n
        self.fixed = True

    def _instance(self, rng):
        while True:
            vs = np.array([rng.choice(self.n, 3, replace=False) for _ in range(self.m)])
            ng = rng.integers(0, 2, size=(self.m, 3)).astype(np.uint8)
            sat = ((self.A[:, vs] ^ ng).any(2)).all(1)
            if sat.any():
                return vs, ng, self.A[sat]

    def _prompt(self, vs, ng):
        # literal token: var v true-literal = B+v, negated = B+n+v
        return [B + int(v) + self.n * int(g) for v, g in zip(vs.ravel(), ng.ravel())] + [SEP]

    def sample_train(self, rng):
        vs, ng, sols = self._instance(rng)
        s = sols[rng.integers(len(sols))]
        return self._prompt(vs, ng), [self.bit0 + int(b) for b in s]

    def sample_test(self, rng):
        vs, ng, sols = self._instance(rng)
        return self._prompt(vs, ng), {tuple(self.bit0 + int(b) for b in s) for s in sols}

    def verify(self, prompt, out):
        if len(out) != self.n or any(t not in (self.bit0, self.bit0 + 1) for t in out):
            return False
        a = [t - self.bit0 for t in out]
        lits = prompt[:-1]
        for i in range(0, len(lits), 3):
            # literal (v, g) is satisfied when a[v] != g  (g=1 means negated)
            if not any(a[(l - B) % self.n] ^ ((l - B) // self.n) for l in lits[i:i + 3]):
                return False
        return True


class SubsetSum:
    """n ints in 1..R; target = sum of a random nonempty subset. Output sorted indices + EOS."""
    name = "subset"

    def __init__(self, n=10, R=20):
        self.n, self.R = n, R
        self.masks = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int64)[1:]
        self.idx0 = B + n * R + 1  # number tokens B+0 .. B+n*R
        self.vocab = self.idx0 + n
        self.prompt_len = n + 3
        self.out_len = n + 1
        self.fixed = False

    def _instance(self, rng):
        xs = rng.integers(1, self.R + 1, size=self.n)
        while True:
            m = rng.integers(0, 2, size=self.n)
            if m.any():
                break
        t = int(xs @ m)
        sols = self.masks[self.masks @ xs == t]
        return xs, t, sols

    def _prompt(self, xs, t):
        return [int(B + x) for x in xs] + [SEP, B + t, SEP]

    def _out(self, mask):
        return [self.idx0 + i for i in np.flatnonzero(mask)] + [EOS]

    def sample_train(self, rng):
        xs, t, sols = self._instance(rng)
        return self._prompt(xs, t), self._out(sols[rng.integers(len(sols))])

    def sample_test(self, rng):
        xs, t, sols = self._instance(rng)
        return self._prompt(xs, t), {tuple(self._out(s)[:-1]) for s in sols}

    def verify(self, prompt, out):
        idx = [t - self.idx0 for t in out]
        if not idx or any(i < 0 or i >= self.n for i in idx) or idx != sorted(set(idx)):
            return False
        xs = [t - B for t in prompt[:self.n]]
        return sum(xs[i] for i in idx) == prompt[self.n + 1] - B


def _all_latin(k):
    perms = list(itertools.permutations(range(k)))
    out = []

    def rec(rows):
        if len(rows) == k:
            out.append(sum(rows, ()))
            return
        for p in perms:
            if all(p[j] != r[j] for r in rows for j in range(k)):
                rec(rows + [p])
    rec([])
    return np.array(out, dtype=np.uint8)


class Latin:
    """k x k Latin square completion from g random givens. Output = full grid."""
    name = "latin"

    def __init__(self, k=5, g=9):
        self.k, self.g = k, g
        self.S = _all_latin(k)
        self.val0 = B + k + 1  # prompt cell tokens B (blank) .. B+k ; output tokens val0..val0+k-1
        self.vocab = self.val0 + k
        self.prompt_len = k * k + 1
        self.out_len = k * k
        self.fixed = True

    def _instance(self, rng):
        s = self.S[rng.integers(len(self.S))]
        cells = rng.choice(self.k * self.k, self.g, replace=False)
        return s, cells

    def _prompt(self, s, cells):
        p = [B] * (self.k * self.k)
        for c in cells:
            p[c] = B + 1 + int(s[c])
        return p + [SEP]

    def sample_train(self, rng):
        s, cells = self._instance(rng)
        return self._prompt(s, cells), [self.val0 + int(v) for v in s]

    def sample_test(self, rng):
        s, cells = self._instance(rng)
        sols = self.S[(self.S[:, cells] == s[cells]).all(1)]
        return self._prompt(s, cells), {tuple(self.val0 + int(v) for v in t) for t in sols}

    def verify(self, prompt, out):
        k = self.k
        if len(out) != k * k or any(t < self.val0 or t >= self.val0 + k for t in out):
            return False
        g = np.array([t - self.val0 for t in out]).reshape(k, k)
        if any(len(set(g[i])) != k or len(set(g[:, i])) != k for i in range(k)):
            return False
        return all(p == B or p - B - 1 == o - self.val0 for p, o in zip(prompt[:-1], out))


def _all_queens(n):
    return np.array([p for p in itertools.permutations(range(n))
                     if len({p[i] + i for i in range(n)}) == n and len({p[i] - i for i in range(n)}) == n],
                    dtype=np.uint8)


class Queens:
    """n-queens completion: r random rows revealed. Output = column of the queen in every row."""
    name = "queens"

    def __init__(self, n=10, r=3):
        self.n, self.r = n, r
        self.Q = _all_queens(n)
        self.col0 = B + n + 1
        self.vocab = self.col0 + n
        self.prompt_len = n + 1
        self.out_len = n
        self.fixed = True

    def _instance(self, rng):
        s = self.Q[rng.integers(len(self.Q))]
        rows = rng.choice(self.n, self.r, replace=False)
        return s, rows

    def _prompt(self, s, rows):
        p = [B] * self.n
        for i in rows:
            p[i] = B + 1 + int(s[i])
        return p + [SEP]

    def sample_train(self, rng):
        s, rows = self._instance(rng)
        return self._prompt(s, rows), [self.col0 + int(c) for c in s]

    def sample_test(self, rng):
        s, rows = self._instance(rng)
        sols = self.Q[(self.Q[:, rows] == s[rows]).all(1)]
        return self._prompt(s, rows), {tuple(self.col0 + int(c) for c in t) for t in sols}

    def verify(self, prompt, out):
        n = self.n
        if len(out) != n or any(t < self.col0 or t >= self.col0 + n for t in out):
            return False
        c = [t - self.col0 for t in out]
        if len(set(c)) != n or len({c[i] + i for i in range(n)}) != n or len({c[i] - i for i in range(n)}) != n:
            return False
        return all(p == B or p - B - 1 == ci for p, ci in zip(prompt[:-1], c))


class ModLin:
    """a x + b y = c (mod p), a,b != 0. Exactly p solutions. Output = x y."""
    name = "modlin"

    def __init__(self, p=31):
        self.p = p
        self.vocab = B + p
        self.prompt_len = 4
        self.out_len = 2
        self.fixed = True

    def _instance(self, rng):
        a, b = rng.integers(1, self.p, size=2)
        return int(a), int(b), int(rng.integers(self.p))

    def _prompt(self, a, b, c):
        return [B + a, B + b, B + c, SEP]

    def _y(self, a, b, c, x):
        return (c - a * x) * pow(b, -1, self.p) % self.p

    def sample_train(self, rng):
        a, b, c = self._instance(rng)
        x = int(rng.integers(self.p))
        return self._prompt(a, b, c), [B + x, B + self._y(a, b, c, x)]

    def sample_test(self, rng):
        a, b, c = self._instance(rng)
        return self._prompt(a, b, c), {(B + x, B + self._y(a, b, c, x)) for x in range(self.p)}

    def verify(self, prompt, out):
        if len(out) != 2 or any(t < B or t >= B + self.p for t in out):
            return False
        a, b, c = (t - B for t in prompt[:3])
        x, y = (t - B for t in out)
        return (a * x + b * y - c) % self.p == 0


TASKS = {"sat": SAT, "subset": SubsetSum, "latin": Latin, "queens": Queens, "modlin": ModLin}
