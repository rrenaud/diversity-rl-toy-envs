"""Tiny program synthesis: write a program in a small DSL that matches a few input/output examples.

DSL: integer expressions over one variable x, in prefix (Polish) notation, all arithmetic mod P.
  leaves:  x, constants 0..C-1
  ops:     + - * max   (binary)
Programs have at most MAX_OPS operators (2*MAX_OPS + 1 tokens), so the language is finite and every
program can be enumerated together with the function it computes on the whole domain Z_P.

A problem is a spec: K (x, y) pairs drawn from a hidden target function f*. Several functions are
usually consistent with K < P examples, and each function has many spellings. That gives two exact,
separate solution sets per problem:
  syntactic: every program (token string) that matches the spec
  semantic:  every function (output vector on all of Z_P) that matches the spec
and a third, stricter notion of success, generalization: the program computes f* on all of Z_P.

Interface follows PLAN.md (make / prompt / verify / canonical / solutions / sft_example / distance),
with canonical, solutions and distance each available at the syntactic or semantic level.
"""
import random
from dataclasses import dataclass
import numpy as np

OPS = ["+", "-", "*", "max"]


@dataclass(frozen=True)
class Problem:
    xs: tuple          # spec inputs
    ys: tuple          # spec outputs
    target: int        # hidden target function id (index into Env.funcs)


class Env:
    def __init__(self, P=7, C=4, max_ops=3, n_examples=3, seed=0, max_programs=3000,
                 min_functions=1, sft_frac=0.5, max_eval=400):
        self.P, self.C, self.max_ops, self.K = P, C, max_ops, n_examples
        # ---- vocab: values 0..P-1 (shared by prompt numbers and program constants), x, ops, SEP, EOS, PAD
        self.X = P
        self.OP0 = P + 1
        self.SEP, self.EOS, self.PAD = P + 1 + len(OPS), P + 2 + len(OPS), P + 3 + len(OPS)
        self.V = self.PAD + 1
        self.max_prog = 2 * max_ops + 1
        self.prompt_len = 2 * n_examples + 1
        self._enumerate()
        self._make_problems(seed, max_programs, min_functions, sft_frac, max_eval)

    # ---------------- tokens ----------------
    def tok_str(self, toks):
        names = [str(i) for i in range(self.P)] + ["x"] + OPS + ["|", "<eos>", "<pad>"]
        return " ".join(names[t] for t in toks)

    def apply(self, op, a, b):
        P = self.P
        if op == 0: return (a + b) % P
        if op == 1: return (a - b) % P
        if op == 2: return (a * b) % P
        return np.maximum(a, b)

    # ---------------- enumeration ----------------
    def _enumerate(self):
        """All programs with up to max_ops operators, as token tuples, with their output vectors on Z_P."""
        P, dom = self.P, np.arange(self.P)
        by_ops = []   # by_ops[k] = (list of token tuples, int array [n, P] of outputs)
        leaves = [(self.X,)] + [(c,) for c in range(self.C)]
        lv = np.stack([dom] + [np.full(P, c) for c in range(self.C)]).astype(np.int64)
        by_ops.append((leaves, lv))
        for k in range(1, self.max_ops + 1):
            toks, vecs = [], []
            for op in range(len(OPS)):
                for a in range(k):
                    b = k - 1 - a
                    lt, lvv = by_ops[a]; rt, rvv = by_ops[b]
                    out = self.apply(op, lvv[:, None, :], rvv[None, :, :]).reshape(-1, P)
                    toks += [(self.OP0 + op,) + l + r for l in lt for r in rt]
                    vecs.append(out)
            by_ops.append((toks, np.concatenate(vecs)))
        self.programs = [t for ts, _ in by_ops for t in ts]
        vec = np.concatenate([v for _, v in by_ops]).astype(np.uint8)
        self.prog_index = {t: i for i, t in enumerate(self.programs)}
        # function id per program: unique output vectors
        self.funcs, self.prog_func = np.unique(vec, axis=0, return_inverse=True)
        self.prog_func = self.prog_func.reshape(-1)
        self.prog_vec = vec
        self.n_programs_per_func = np.bincount(self.prog_func, minlength=len(self.funcs))

    # ---------------- problems ----------------
    def consistent(self, xs, ys):
        """Boolean mask over programs that satisfy the spec."""
        m = np.ones(len(self.programs), dtype=bool)
        for x, y in zip(xs, ys): m &= self.prog_vec[:, x] == y
        return m

    def _make_problems(self, seed, max_programs, min_functions, sft_frac, max_eval):
        rng = random.Random(seed)
        P, K = self.P, self.K
        # every distinct spec (input set, outputs) reachable from some function, deduplicated
        seen, probs = set(), []
        fids = list(range(len(self.funcs)))
        rng.shuffle(fids)
        for f in fids:                      # targets drawn uniformly over functions, not programs
            for _ in range(4):
                xs = tuple(sorted(rng.sample(range(P), K)))
                ys = tuple(int(self.funcs[f][x]) for x in xs)
                if (xs, ys) in seen: continue
                m = self.consistent(xs, ys)
                n_prog, n_fun = int(m.sum()), len(np.unique(self.prog_func[m]))
                if n_prog > max_programs or n_fun < min_functions: continue
                seen.add((xs, ys)); probs.append(Problem(xs, ys, f))
        rng.shuffle(probs)
        nA = int(len(probs) * sft_frac)
        rest = probs[nA:]
        self.sft, self.rl, self.heldout = probs[:nA], rest[: len(rest) // 2], rest[len(rest) // 2:][:max_eval]
        self._sol_cache = {}

    # ---------------- PLAN.md interface ----------------
    def prompt(self, pb):
        out = []
        for x, y in zip(pb.xs, pb.ys): out += [x, y]
        return out + [self.SEP]

    def parse(self, toks):
        """Token list (may end in EOS) -> program tuple, or None if not exactly one well-formed program."""
        if toks and toks[-1] == self.EOS: toks = toks[:-1]
        else: return None                     # must stop on its own
        need = 1
        for i, t in enumerate(toks):
            if need == 0: return None             # trailing tokens after a complete program
            if t >= self.OP0 and t < self.OP0 + len(OPS): need += 1
            elif t == self.X or t < self.C: need -= 1
            else: return None
        if need != 0 or len(toks) > self.max_prog: return None
        return tuple(toks)

    def program_id(self, toks):
        p = self.parse(toks)
        return None if p is None else self.prog_index.get(p)

    def verify(self, pb, toks):
        i = self.program_id(toks)
        if i is None: return 0.0
        return float(all(self.prog_vec[i, x] == y for x, y in zip(pb.xs, pb.ys)))

    def generalizes(self, pb, toks):
        i = self.program_id(toks)
        return float(i is not None and self.prog_func[i] == pb.target)

    def canonical(self, pb, toks, level="syn"):
        i = self.program_id(toks)
        if i is None: return None
        return i if level == "syn" else int(self.prog_func[i])

    def solutions(self, pb):
        """(program ids, function ids) of the full solution sets."""
        key = (pb.xs, pb.ys)
        if key not in self._sol_cache:
            pid = np.flatnonzero(self.consistent(pb.xs, pb.ys))
            self._sol_cache[key] = (pid, np.unique(self.prog_func[pid]))
        return self._sol_cache[key]

    def sft_example(self, pb, rng=random, dist="program"):
        """Uniformly random correct program; dist='function' picks a consistent function uniformly first."""
        pid, fid = self.solutions(pb)
        if dist == "function":
            f = fid[rng.randrange(len(fid))]
            pid = pid[self.prog_func[pid] == f]
        p = self.programs[int(pid[rng.randrange(len(pid))])]
        return self.prompt(pb) + list(p) + [self.EOS]

    def distance(self, a, b, level="syn", pb=None):
        """a, b: program ids. syn = normalized token edit distance; sem = Hamming distance of outputs on Z_P,
        or, given the problem pb, on the inputs outside its spec only (where two correct programs can differ),
        so both levels span [0, 1]."""
        if level == "sem":
            diff = self.prog_vec[a] != self.prog_vec[b]
            if pb is not None:
                diff = np.delete(diff, list(pb.xs))
            return float(diff.mean())
        s, t = self.programs[a], self.programs[b]
        d = list(range(len(t) + 1))
        for i in range(1, len(s) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(t) + 1):
                cur = d[j]
                d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (s[i - 1] != t[j - 1]))
                prev = cur
        return d[-1] / max(len(s), len(t))


def make(seed=0, **cfg):
    return Env(seed=seed, **cfg)
