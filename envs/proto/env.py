"""Five prototype environments: mastermind, intervals, traces, homotopy, ctxdag. What each is for, pilot results and
what is left to do: NEXT_STEPS.md. Problems are drawn on the fly, so RL pools are as large as asked (default 20,000);
sft_sequence() draws fresh prompts and rejects every RL, val and held-out prompt (splits["sft"] is not used)."""
import itertools, random
from functools import lru_cache
import numpy as np
from envs.base import Env
from core.eval import pass_at_k


class Gen(Env):
    """Env whose problems come from self.gen(rng) (hashable, or None to reject)."""
    def build(self, seed, n_rl, n_heldout=400, n_val=600):
        rng, seen, out = random.Random(seed + 99), set(), []
        while len(out) < n_rl + n_heldout + n_val:
            q = self.gen(rng)
            if q is None: continue
            k = tuple(self.prompt(q))
            if k not in seen: seen.add(k); out.append(q)
        a, b = n_heldout, n_heldout + n_val
        self.splits = {"heldout": out[:a], "val": out[a:b], "rl": out[b:], "sft": out[b:]}
        self._seen = seen
    def sft_sequence(self, rng):
        while True:
            q = self.gen(rng)
            if q is not None and tuple(self.prompt(q)) not in self._seen:
                return self.prompt(q), self.sft_example(q, rng)
    def solution_tokens(self, q, s): return [list(s)]
    def distance(self, q, a, b):
        n = max(len(a), len(b))
        return sum(x != y for x, y in itertools.zip_longest(a, b)) / n


class Mastermind(Gen):
    """Prompt: guesses + (black, white) feedback. Consistent codes are all equally likely to be the hidden one.
    reward=consistent: any consistent code. reward=hidden: only the hidden code."""
    def __init__(self, seed=0, pegs=3, colors=6, guesses=2, reward="consistent", n_rl=20000, min_sols=2, max_sols=40):
        self.reward, self.pegs, self.ng = reward, pegs, guesses
        self.lo, self.hi = min_sols, max_sols
        C = self.C = np.array(list(itertools.product(range(colors), repeat=pegs)))
        self.N = len(C)
        bl = (C[:, None] == C[None]).sum(-1)
        h = np.stack([(C == c).sum(1) for c in range(colors)], 1)
        tot = np.minimum(h[:, None], h[None]).sum(-1)
        self.fb = bl * 10 + (tot - bl)
        self.index = {tuple(c): i for i, c in enumerate(C.tolist())}
        self.F = colors; self.SEP = colors + pegs + 1; self.EOS, self.PAD = self.SEP + 1, self.SEP + 2
        self.vocab = self.PAD + 1; self.prompt_len = guesses * (pegs + 2) + 1; self.max_new = pegs
        self.build(seed, n_rl)
    def cons(self, q):
        g, f, _ = q
        m = np.ones(self.N, bool)
        for i, x in zip(g, f): m &= self.fb[i] == x
        return np.flatnonzero(m)
    def gen(self, rng):
        t = rng.randrange(self.N); g = tuple(rng.randrange(self.N) for _ in range(self.ng))
        q = (g, tuple(int(self.fb[i, t]) for i in g), t)
        return q if self.lo <= len(self.cons(q)) <= self.hi else None
    def prompt(self, q):
        out = []
        for i, f in zip(q[0], q[1]): out += self.C[i].tolist() + [self.F + f // 10, self.F + f % 10]
        return out + [self.SEP]
    def _id(self, gen): return self.index.get(tuple(gen))
    def verify(self, q, gen):
        i = self._id(gen)
        if i is None: return 0.0
        if self.reward == "hidden": return float(i == q[2])
        return float(all(self.fb[g, i] == f for g, f in zip(q[0], q[1])))
    def solutions(self, q): return [tuple(self.C[i].tolist()) for i in self.cons(q)]
    def sft_example(self, q, rng): return self.C[rng.choice(self.cons(q).tolist())].tolist()
    def sample_metrics(self, q, gens):
        S = set(self.cons(q).tolist()); ids = [self._id(g) for g in gens]; n = len(gens)
        cnt = {s: 0 for s in S}
        for i in ids:
            if i in cnt: cnt[i] += 1
        c = np.array(list(cnt.values()))
        o = {"cons_rate": c.sum() / n, "cons_cov": (c > 0).mean()}
        for k in (1, 8, 32): o[f"hid_p@{k}"] = float(pass_at_k(c, n, k).mean())  # averaged over the posterior: exact
        return o


class Traces(Gen):
    """Prompt: n shuffled definitions (label op left right), a tree. Output: (label value)* EOS, any order.
    Reward sees only the final value (last label must be the root). solutions() = fully valid traces."""
    def __init__(self, seed=0, n_defs=5, mod=10, reward="answer", n_rl=20000, min_sols=2):
        n = n_defs; self.n, self.mod, self.reward, self.lo = n, mod, reward, min_sols
        self.L0 = mod; self.OP0 = mod + n + 3; self.SEP = self.OP0 + 3
        self.EOS, self.PAD = self.SEP + 1, self.SEP + 2
        self.vocab = self.PAD + 1; self.prompt_len = 4 * n + 2; self.max_new = 2 * n + 1
        self.build(seed, n_rl)
    def gen(self, rng):
        n = self.n; labs = rng.sample(range(n + 3), n)
        kids = {0: []}; slots = {0: 2}
        for i in range(1, n):
            p = rng.choice([j for j in range(i) if slots[j]])
            slots[p] -= 1; kids[p].append(i); kids[i] = []; slots[i] = 2
        lines = []
        for i in range(n):
            a = [self.L0 + labs[k] for k in kids[i]] + [rng.randrange(self.mod) for _ in range(2 - len(kids[i]))]
            rng.shuffle(a); lines.append((labs[i], rng.randrange(3), a[0], a[1]))
        rng.shuffle(lines)
        q = (tuple(lines), labs[0])
        return q if self.nsol(q) >= self.lo else None
    @lru_cache(None)
    def info(self, q):
        d = {l: (o, a, b) for l, o, a, b in q[0]}; val, size, ch = {}, {}, {}
        def ev(l):
            o, a, b = d[l]; ch[l] = [x - self.L0 for x in (a, b) if x >= self.L0]
            v = [ev(x - self.L0) if x >= self.L0 else x for x in (a, b)]
            size[l] = 1 + sum(size[c] for c in ch[l])
            val[l] = (v[0] + v[1] if o == 0 else v[0] - v[1] if o == 1 else v[0] * v[1]) % self.mod
            return val[l]
        ev(q[1]); return val, size, ch
    def nsol(self, q):
        _, size, _ = Traces.info.__wrapped__(self, q); f = 1
        for i in range(1, self.n + 1): f *= i
        for s in size.values(): f /= s                # hook length formula: n! / product of subtree sizes
        return round(f)
    def prompt(self, q):
        out = []
        for l, o, a, b in q[0]: out += [self.L0 + l, self.OP0 + o, a, b]
        return out + [self.L0 + q[1], self.SEP]
    def order(self, q, rng):
        _, size, ch = Traces.info.__wrapped__(self, q); av, out = [q[1]], []
        while av:                                     # reversed: root first, prob ~ subtree size = uniform
            x = rng.choices(av, [size[a] for a in av])[0]; av.remove(x); out.append(x); av += ch[x]
        return out[::-1]
    def toks(self, q, order):
        val = self.info(q)[0]; return [t for l in order for t in (self.L0 + l, val[l])] + [self.EOS]
    def sft_example(self, q, rng):
        val = Traces.info.__wrapped__(self, q)[0]
        return [t for l in self.order(q, rng) for t in (self.L0 + l, val[l])] + [self.EOS]
    def valid(self, q, gen):
        if len(gen) != 2 * self.n + 1 or gen[-1] != self.EOS: return False
        val, _, ch = self.info(q); done = set()
        for t, v in zip(gen[0:-1:2], gen[1:-1:2]):
            l = t - self.L0
            if l not in val or l in done or v != val[l] or any(c not in done for c in ch[l]): return False
            done.add(l)
        return True
    def verify(self, q, gen):
        if self.reward == "trace": return float(self.valid(q, gen))
        return float(len(gen) >= 3 and gen[-1] == self.EOS and gen[-3] == self.L0 + q[1] and gen[-2] == self.info(q)[0][q[1]])
    @lru_cache(None)
    def solutions(self, q):
        ch = self.info(q)[2]; out = []
        def rec(done, seq):
            if len(seq) == self.n: out.append(tuple(self.toks(q, seq))); return
            for l in ch:
                if l not in done and all(c in done for c in ch[l]): rec(done | {l}, seq + [l])
        rec(frozenset(), []); return out
    def sample_metrics(self, q, gens):
        r = [g for g in gens if self.verify(q, g) > 0]; v = [self.valid(q, g) for g in r]
        return {"bad_trace": 1 - np.mean(v) if r else float("nan"), "valid_p@1": sum(v) / len(gens),
                "short": np.mean([len(g) < 2 * self.n + 1 for g in r]) if r else float("nan")}


class Homotopy(Gen):
    """Monotone paths on a grid around K rectangles. Solution = which side of each rectangle (class); many paths each.
    skew: SFT picks the class whose sides are most 'below' with extra probability skew."""
    def __init__(self, seed=0, G=7, K=3, skew=0.0, distance="path", n_rl=20000, min_sols=2, max_paths=400):
        self.G, self.K, self.skew, self.dl, self.lo, self.mp = G, K, float(skew), distance, min_sols, max_paths
        n = G - 1; P = []
        for c in itertools.combinations(range(2 * n), n):
            P.append([1 if i in c else 0 for i in range(2 * n)])
        self.P = np.array(P); self.idx = {tuple(p): i for i, p in enumerate(P)}
        r = np.concatenate([np.zeros((len(P), 1), int), np.cumsum(self.P, 1)], 1); c = np.arange(2 * n + 1) - r
        self.occ = np.zeros((len(P), G, G), bool)
        for i in range(len(P)): self.occ[i, r[i], c[i]] = True
        # row at which the path leaves each column: path is below a cell (y,x) if max row in column x > y
        self.maxrow = np.array([[max(np.flatnonzero(self.occ[i, :, x])) for x in range(G)] for i in range(len(P))])
        self.SEP, self.EOS, self.PAD = G + 2, G + 3, G + 4; self.vocab = G + 5
        self.prompt_len, self.max_new = 4 * K + 1, 2 * n
        self.build(seed, n_rl)
    def gen(self, rng):
        G, R = self.G, []
        for _ in range(self.K):
            h, w = rng.randint(1, 3), rng.randint(1, 3); y, x = rng.randrange(G - h + 1), rng.randrange(G - w + 1)
            if y == x == 0 or (y + h == G and x + w == G): return None
            for (a, b, c, d) in R:                      # keep a one-cell gap so sides are distinct
                if y <= a + c and a <= y + h and x <= b + d and b <= x + w: return None
            R.append((y, x, h, w))
        q = tuple(sorted(R)); ok, cl = self.cls(q)
        return q if len(ok) and len(ok) <= self.mp and len(np.unique(cl)) >= self.lo else None
    def cls(self, q):
        m = np.ones(len(self.P), bool)
        for y, x, h, w in q: m &= ~self.occ[:, y:y + h, x:x + w].any((1, 2))
        ok = np.flatnonzero(m); code = np.zeros(len(ok), int)
        for y, x, h, w in q: code = code * 2 + (self.maxrow[ok, x] > y)
        return ok, code
    def prompt(self, q): return [t for r in q for t in r] + [self.SEP]
    def verify(self, q, gen):
        i = self.idx.get(tuple(gen)); return float(i is not None and not any(self.occ[i, y:y+h, x:x+w].any() for y, x, h, w in q))
    @lru_cache(200000)
    def table(self, q): ok, c = self.cls(q); return dict(zip(ok.tolist(), c.tolist()))
    def canonical(self, q, gen):
        i = self.idx.get(tuple(gen)); return self.table(q).get(i, tuple(gen))
    def solutions(self, q): return sorted(set(self.table(q).values()))
    def solution_tokens(self, q, s): return [self.P[i].tolist() for i, c in self.table(q).items() if c == s]
    def sft_example(self, q, rng):
        ok, c = self.cls(q); u = np.unique(c)
        s = u[-1] if rng.random() < self.skew else u[rng.randrange(len(u))]
        return self.P[rng.choice(ok[c == s].tolist())].tolist()
    def distance(self, q, a, b):
        if self.dl == "class":
            x, y = self.canonical(q, a), self.canonical(q, b); return bin(x ^ y).count("1") / self.K
        return super().distance(q, a, b)
    def sample_metrics(self, q, gens):
        ids = [self.idx.get(tuple(g)) for g in gens]; T = self.table(q); ok = [i for i in ids if i in T]
        return {"path_cov": len(set(ok)) / len(T), "path_per_class": len(set(ok)) / max(1, len({T[i] for i in ok}))}


class CtxDag(Gen):
    """The graph is in the prompt: shuffled edge list of a layered DAG with dead ends. Output: nodes from s to t."""
    def __init__(self, seed=0, layers=3, width=3, edges=14, n_ids=16, n_rl=20000, min_sols=2, max_sols=30):
        self.ly, self.w, self.E, self.ids, self.lo, self.hi = layers, width, edges, n_ids, min_sols, max_sols
        self.SEP, self.EOS, self.PAD = n_ids, n_ids + 1, n_ids + 2; self.vocab = n_ids + 3
        self.prompt_len = 2 * edges + 3; self.max_new = layers + 1
        self.build(seed, n_rl)
    def gen(self, rng):
        n = self.ly * self.w + 2; ids = rng.sample(range(self.ids), n)
        L = [[ids[0]]] + [ids[1 + i * self.w:1 + (i + 1) * self.w] for i in range(self.ly)] + [[ids[-1]]]
        E = [(a, b) for A, B in zip(L, L[1:]) for a in A for b in B]
        if len(E) < self.E: return None
        E = tuple(rng.sample(E, self.E)); q = (E, ids[0], ids[-1])
        c = self.count(q); return q if self.lo <= c.get(q[1], 0) <= self.hi else None
    def count(self, q):
        E, s, t = q; suc = {}
        for a, b in E: suc.setdefault(a, []).append(b)
        c = {t: 1}
        def f(u):
            if u not in c: c[u] = sum(f(v) for v in suc.get(u, []))
            return c[u]
        f(s); self._suc = suc; return c
    def prompt(self, q): return [x for e in q[0] for x in e] + [q[1], q[2], self.SEP]
    def verify(self, q, gen):
        E = set(q[0]); u = q[1]
        for v in gen:
            if (u, v) not in E: return 0.0
            u = v
        return float(u == q[2])
    def solutions(self, q):
        self.count(q); suc = self._suc; out = []
        def rec(u, p):
            if u == q[2]: out.append(tuple(p)); return
            for v in suc.get(u, []): rec(v, p + [v])
        rec(q[1], []); return out
    def sft_example(self, q, rng):
        c = self.count(q); u, out = q[1], []
        while u != q[2]:
            S = self._suc[u]; u = rng.choices(S, [c.get(v, 0) for v in S])[0]; out.append(u)
        return out


class IntervalSum(Gen):
    """x_i in [lo_i, hi_i], sum = T. |S| spans 1..max_sols at fixed length: the solution-count dial."""
    def __init__(self, seed=0, n_vars=5, V=10, n_rl=20000, max_sols=1000):
        n = n_vars; self.n, self.V, self.mx = n, V, max_sols
        self.T0 = V; self.SEP = V + n * (V - 1) + 1; self.EOS, self.PAD = self.SEP + 1, self.SEP + 2
        self.vocab = self.PAD + 1; self.prompt_len, self.max_new = 2 * n + 2, n
        self.build(seed, n_rl)
    def ways(self, iv, T):
        W = [[0] * (T + 1) for _ in range(self.n + 1)]; W[self.n][0] = 1
        for i in range(self.n - 1, -1, -1):
            for t in range(T + 1): W[i][t] = sum(W[i + 1][t - x] for x in range(iv[i][0], min(iv[i][1], t) + 1))
        return W
    def gen(self, rng):
        m = rng.randint(1, self.V); iv = []            # per-problem max width -> wide spread of |S|
        for _ in range(self.n):
            w = rng.randint(1, m); lo = rng.randint(0, self.V - w); iv.append((lo, lo + w - 1))
        T = sum(rng.randint(a, b) for a, b in iv)
        return (tuple(iv), T)
    def prompt(self, q): return [x for i in q[0] for x in i] + [self.T0 + q[1], self.SEP]
    def verify(self, q, gen):
        return float(len(gen) == self.n and all(a <= x <= b for x, (a, b) in zip(gen, q[0])) and sum(gen) == q[1])
    def solutions(self, q):
        iv, T = q; g = np.array(list(itertools.product(*[range(a, b + 1) for a, b in iv]))); return [tuple(x) for x in g[g.sum(1) == T].tolist()]
    def sft_example(self, q, rng):
        iv, t = q
        # rejection-free via DP on numpy convolution
        W = [None] * (self.n + 1); W[self.n] = np.array([1.0])
        for i in range(self.n - 1, -1, -1):
            a, b = iv[i]; k = np.zeros(b + 1); k[a:] = 1; W[i] = np.convolve(k, W[i + 1])
        out = []
        for i in range(self.n):
            a, b = iv[i]; xs = [x for x in range(a, b + 1) if 0 <= t - x < len(W[i + 1])]
            x = rng.choices(xs, [W[i + 1][t - x] for x in xs])[0]; out.append(x); t -= x
        return out


PROTO = {"mastermind": Mastermind, "traces": Traces, "homotopy": Homotopy, "ctxdag": CtxDag, "intervals": IntervalSum}
