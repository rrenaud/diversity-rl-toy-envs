"""Tiny program synthesis: write a program in a small DSL that matches a few input/output examples.

DSL: integer expressions over one variable x, in prefix (Polish) notation, all arithmetic mod P.
  leaves:  x, constants 0..C-1
  ops:     + - * max   (binary)
Programs have at most max_ops operators (2*max_ops + 1 tokens), so the language is finite and every
program is enumerated up front together with the function it computes on the whole domain Z_P
(P=7, C=4, max_ops=3: 204,105 programs, 1,788 functions).

A problem is a spec: K (x, y) pairs from a hidden target function f*. With K < P examples several
functions usually fit, and each function has many spellings, so each problem has two exact solution sets:
  semantic:  every function (output vector on all of Z_P) that matches the spec   <- env.solutions()
  syntactic: every program (token string) that matches the spec                 <- the extras below
and a stricter notion of success, generalization: the program computes f* on all of Z_P.

Interface (envs/base.py): the canonical solution is the *function*, so the core metrics (distinct,
coverage, KL(U||P), eff. sols) measure behavior; solution_tokens(function) = all its spellings, which
the exact metrics sum over. Env-specific extras (summarize_sweep.py picks them up):
  sample_metrics:        syn_cov (fraction of satisfying programs sampled), spell_per_func (distinct
                         correct programs per distinct correct function), gen_p@{1,64,n} (pass@k of
                         computing f* everywhere)
  token_exact_metrics:   syn_kl = KL(uniform over satisfying programs || model renormalized on them)

Env options (train.py passes unknown --key value pairs here):
  --distance syn|sem   novelty distance: syn = normalized token edit distance; sem = Hamming distance of
                       outputs on the inputs outside the spec (the only ones where correct programs differ)
  --sft_dist program|function   SFT target: uniform satisfying program, or uniform function first
  --sft_pool split|all          SFT specs: the SFT split (default, as the original), or every valid spec
                                outside the RL and held-out splits (4x more; for stronger bases)
  --rl_pool N                   RL prompt pool size (default: the 1,074-spec RL split). Larger pools append specs
                                from outside RL / held-out / val (these overlap the --sft_pool all SFT specs);
                                the first 400 RL specs, which the "rl" eval split uses, are unchanged
  --n_heldout 400               held-out = first 400 of the original 1,074 held-out specs; the other 674 = "val"
Problems and splits are built exactly as in the original script (envs/progsyn/legacy/), so its base
checkpoint and results stay comparable.
"""
import itertools, random
from dataclasses import dataclass

import numpy as np

from core.eval import pass_at_k
from envs.base import Env

OPS = ["+", "-", "*", "max"]


@dataclass(frozen=True)
class Problem:
    xs: tuple          # spec inputs
    ys: tuple          # spec outputs
    target: int        # hidden target function id (index into self.funcs)


class ProgSyn(Env):
    name = "progsyn"

    def __init__(self, seed=0, P=7, C=4, max_ops=3, n_examples=3, max_programs=3000, min_functions=1,
                 sft_frac=0.5, distance="syn", sft_dist="program", sft_pool="split", rl_pool=0, n_heldout=400):
        assert distance in ("syn", "sem") and sft_dist in ("program", "function") and sft_pool in ("split", "all")
        self.P, self.C, self.max_ops, self.K = P, C, max_ops, n_examples
        self.dist_level, self.sft_dist = distance, sft_dist
        # vocab: values 0..P-1 (prompt numbers and program constants), x, ops, SEP, EOS, PAD
        self.X = P
        self.OP0 = P + 1
        self.SEP, self.EOS, self.PAD = P + 1 + len(OPS), P + 2 + len(OPS), P + 3 + len(OPS)
        self.vocab = self.PAD + 1
        self.max_prog = 2 * max_ops + 1
        self.prompt_len = 2 * n_examples + 1
        self.max_new = self.max_prog + 1            # program + EOS
        self._enumerate()
        self._make_problems(seed, max_programs, min_functions, sft_frac)
        outside = None
        if sft_pool == "all" or rl_pool > len(self.splits["rl"]):
            outside = self._outside_specs(max_programs, min_functions)
        if sft_pool == "all":
            pool = list(outside)
            random.Random(seed + 7).shuffle(pool)
            self.splits["sft"] = pool
        if rl_pool > len(self.splits["rl"]):
            extra = list(outside)
            random.Random(seed + 11).shuffle(extra)
            n_extra = rl_pool - len(self.splits["rl"])
            assert n_extra <= len(extra), f"rl_pool {rl_pool} > {len(self.splits['rl']) + len(extra)} available"
            self.splits["rl"] = self.splits["rl"] + extra[:n_extra]   # original RL specs first: the "rl" eval
        elif rl_pool:                                                  # split (first 400) stays the same specs
            self.splits["rl"] = self.splits["rl"][:rl_pool]
        # held-out: the original 1,074 specs; eval always used the first 400. The rest (674) become "val", used to
        # select the tuned KL (scripts/pick_kl.py --split val) so selection never reads the RL (training) split.
        full = self.splits["heldout"]
        self.splits["heldout"], self.splits["val"] = full[:n_heldout], full[n_heldout:]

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
        self.funcs, self.prog_func = np.unique(vec, axis=0, return_inverse=True)
        self.prog_func = self.prog_func.reshape(-1)
        self.prog_vec = vec
        self.func_progs = np.split(np.argsort(self.prog_func, kind="stable"),
                                   np.cumsum(np.bincount(self.prog_func, minlength=len(self.funcs)))[:-1])

    # ---------------- problems ----------------
    def consistent(self, xs, ys):
        """Boolean mask over programs that satisfy the spec."""
        m = np.ones(len(self.programs), dtype=bool)
        for x, y in zip(xs, ys): m &= self.prog_vec[:, x] == y
        return m

    def _make_problems(self, seed, max_programs, min_functions, sft_frac):
        """Identical to the original script: targets uniform over functions, distinct specs, a 50/25/25
        split. heldout is not truncated here; train.py's --max_eval_problems 400 takes the first 400,
        which are the original's held-out problems."""
        rng = random.Random(seed)
        P, K = self.P, self.K
        seen, probs = set(), []
        fids = list(range(len(self.funcs)))
        rng.shuffle(fids)
        for f in fids:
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
        self.splits = {"sft": probs[:nA], "rl": rest[: len(rest) // 2], "heldout": rest[len(rest) // 2:]}
        self._sol_cache = {}

    def _outside_specs(self, max_programs, min_functions):
        """Every valid spec (any input triple, <= max_programs satisfying programs) that is not an RL or held-out
        (incl. val) spec: 8,826 specs. target = -1 (they never score generalization). Deterministic order."""
        excl = {(p.xs, p.ys) for k in ("rl", "heldout") for p in self.splits[k]}
        pool = []
        for xs in itertools.combinations(range(self.P), self.K):
            keys, cnt = np.unique(self.prog_vec[:, list(xs)], axis=0, return_counts=True)
            for ys, c in zip(keys, cnt):
                ys = tuple(int(y) for y in ys)
                if c > max_programs or (xs, ys) in excl:
                    continue
                if min_functions > 1 and len(np.unique(self.prog_func[self.consistent(xs, ys)])) < min_functions:
                    continue
                pool.append(Problem(xs, ys, -1))
        return pool

    def _sols(self, pb):
        """(satisfying program ids, satisfying function ids), cached."""
        key = (pb.xs, pb.ys)
        if key not in self._sol_cache:
            pid = np.flatnonzero(self.consistent(pb.xs, pb.ys))
            self._sol_cache[key] = (pid, np.unique(self.prog_func[pid]))
        return self._sol_cache[key]

    # ---------------- parsing ----------------
    def program_id(self, gen):
        """Generated tokens (must end in EOS) -> program index, or None unless exactly one well-formed program."""
        if not gen or gen[-1] != self.EOS:
            return None
        toks = gen[:-1]
        need = 1
        for t in toks:
            if need == 0: return None                     # trailing tokens after a complete program
            if self.OP0 <= t < self.OP0 + len(OPS): need += 1
            elif t == self.X or t < self.C: need -= 1
            else: return None
        if need != 0 or len(toks) > self.max_prog:
            return None
        return self.prog_index.get(tuple(toks))

    def _ok(self, pb, i):
        return all(self.prog_vec[i, x] == y for x, y in zip(pb.xs, pb.ys))

    # ---------------- Env interface ----------------
    def prompt(self, pb):
        out = []
        for x, y in zip(pb.xs, pb.ys): out += [x, y]
        return out + [self.SEP]

    def verify(self, pb, gen):
        i = self.program_id(gen)
        return float(i is not None and self._ok(pb, i))

    def generalizes(self, pb, gen):
        i = self.program_id(gen)
        return float(i is not None and self.prog_func[i] == pb.target)

    def canonical(self, pb, gen):
        """Function id (behavior). Malformed gens fall back to the raw tokens, as in the other envs."""
        i = self.program_id(gen)
        return int(self.prog_func[i]) if i is not None else tuple(gen)

    def solutions(self, pb):
        return [int(f) for f in self._sols(pb)[1]]

    def solution_tokens(self, pb, f):
        """Every spelling of function f (each satisfies the spec, since f's outputs do)."""
        return [list(self.programs[i]) + [self.EOS] for i in self.func_progs[f]]

    def sft_example(self, pb, rng):
        pid, fid = self._sols(pb)
        if self.sft_dist == "function":
            f = fid[rng.randrange(len(fid))]
            pid = pid[self.prog_func[pid] == f]
        return list(self.programs[int(pid[rng.randrange(len(pid))])]) + [self.EOS]

    def distance(self, pb, a, b):
        """syn: normalized token edit distance; sem: Hamming distance of outputs off the spec. Both in [0, 1]."""
        ia, ib = self.program_id(a), self.program_id(b)
        if self.dist_level == "sem":
            diff = np.delete(self.prog_vec[ia] != self.prog_vec[ib], list(pb.xs))
            return float(diff.mean())
        s, t = self.programs[ia], self.programs[ib]
        d = list(range(len(t) + 1))
        for i in range(1, len(s) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(t) + 1):
                cur = d[j]
                d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (s[i - 1] != t[j - 1]))
                prev = cur
        return d[-1] / max(len(s), len(t))

    # ---------------- extra metrics ----------------
    def sample_metrics(self, pb, gens):
        n = len(gens)
        ids = [self.program_id(g) for g in gens]
        ok = [i for i in ids if i is not None and self._ok(pb, i)]
        pid, _ = self._sols(pb)
        syn = set(ok)
        sem = {int(self.prog_func[i]) for i in syn}
        g = np.array([sum(self.prog_func[i] == pb.target for i in ok)])
        out = {"syn_cov": len(syn) / len(pid),
               "spell_per_func": len(syn) / len(sem) if sem else float("nan")}
        for k in sorted({1, min(64, n), n}):
            out[f"gen_p@{k}"] = float(pass_at_k(g, n, k)[0])
        return out

    def token_exact_metrics(self, pb, sol_idx, lp):
        """lp: exact log p of every token string of every solution; sol_idx: which solution each belongs to.
        Here the strings are exactly the satisfying programs, so this is the syntactic KL."""
        z = np.logaddexp.reduce(lp)
        return {"syn_kl": float(-np.log(len(lp)) - (lp - z).mean())}

    def describe(self):
        return {**{k: len(v) for k, v in self.splits.items()}, "programs": len(self.programs),
                "functions": len(self.funcs), "distance": self.dist_level, "sft_dist": self.sft_dist}
