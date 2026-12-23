"""Graph path-finding (ALPINE-style, Wang et al. 2024).

A random DAG is memorized in the weights. Prompt = [s, t, s]; the model emits nodes until it hits t,
EOS, or `max_new` tokens. Correct iff every hop is an edge and the path reaches t.
Graph and split construction are identical to the original passk_graph.py for the same seed.
"""
import random
import numpy as np
import torch

from envs.base import Env


class GraphPaths(Env):
    name = "graph_paths"

    def __init__(self, seed=0, n_nodes=200, edge_p=0.03, sft_frac=0.25, min_dist=3, max_new=24,
                 edge_frac=0.3, n_heldout=400):
        N = self.N = n_nodes
        self.edge_frac = edge_frac
        rng = np.random.default_rng(seed)
        perm = rng.permutation(N)  # topological order -> token id (hide order from token ids)
        adj = np.zeros((N, N), dtype=bool)
        for i in range(N):
            for j in range(i + 1, N):
                if rng.random() < edge_p:
                    adj[perm[i], perm[j]] = True
        reach = adj.copy()
        for k in range(N):
            reach |= reach[:, [k]] & reach[[k], :]
        self.adj, self.reach = adj, reach
        self.succ = [np.flatnonzero(adj[u]) for u in range(N)]
        dist = [self._bfs(s) for s in range(N)]
        pairs = [(s, t) for s in range(N) for t in range(N) if reach[s, t] and dist[s].get(t, 0) >= min_dist]
        random.Random(seed).shuffle(pairs)  # == the original random.seed(seed); random.shuffle(pairs)
        nA = int(len(pairs) * sft_frac)
        rest = pairs[nA:]
        self.splits = {"sft": pairs[:nA], "rl": rest[: len(rest) // 2], "heldout": rest[len(rest) // 2:]}
        self.splits["val"] = self.splits["heldout"][n_heldout:]       # the part evals never used (177 pairs at min_dist 4)
        self.splits["heldout"] = self.splits["heldout"][:n_heldout]
        self.EOS, self.PAD = N, N + 1
        self.vocab = N + 2
        self.prompt_len, self.max_new = 3, max_new
        self._adj_t = {}
        self._sol_cache = {}

    def _bfs(self, s):
        d = {s: 0}; q = [s]
        for u in q:
            for v in self.succ[u]:
                if v not in d:
                    d[v] = d[u] + 1; q.append(v)
        return d

    def prompt(self, problem):
        s, t = problem
        return [s, t, s]

    def stop_token(self, problem):
        return problem[1]

    def verify(self, problem, gen):
        s, t = problem
        u = s
        for v in gen:
            if v >= self.N or not self.adj[u, v]:
                return 0.0
            u = v
            if u == t:
                return 1.0
        return 0.0

    def verify_tensor(self, prompts, gens):
        """Vectorized verifier on device. prompts (B, 3), gens (B, T) -> float (B,)."""
        dev = gens.device
        if dev not in self._adj_t:
            self._adj_t[dev] = torch.as_tensor(self.adj, device=dev)
        adj = self._adj_t[dev]
        s, t = prompts[:, 0], prompts[:, 1]
        prev = torch.cat([s[:, None], gens[:, :-1]], 1)
        node = gens < self.N
        hop = node & adj[prev.clamp(max=self.N - 1), gens.clamp(max=self.N - 1)] & (prev < self.N)
        ok_prefix = hop.long().cumprod(1).bool()
        return (ok_prefix & (gens == t[:, None])).any(1).float()

    def canonical(self, problem, gen):
        return tuple(gen)

    def solutions(self, problem):
        if problem in self._sol_cache:
            return self._sol_cache[problem]
        s, t = problem
        out = []

        def dfs(u, path):
            if len(path) > self.max_new:
                return
            for v in self.succ[u]:
                v = int(v)
                if v == t:
                    out.append(tuple(path + [v]))
                elif self.reach[v, t]:
                    dfs(v, path + [v])
        dfs(s, [])
        self._sol_cache[problem] = out
        return out

    def solution_tokens(self, problem, sol):
        return [list(sol)]

    def random_path(self, s, t, rng):
        """Uniform-ish random walk restricted to nodes that can still reach t (ALPINE Alg. 1)."""
        path, u = [s], s
        while u != t:
            cand = [v for v in self.succ[u] if v == t or self.reach[v, t]]
            u = int(rng.choice(cand)); path.append(u)
        return path

    def sft_example(self, problem, rng):
        s, t = problem
        return self.random_path(s, t, rng)[1:]

    def sft_sequence(self, rng):
        if rng.random() < self.edge_frac:  # single-edge example
            u = rng.randrange(self.N)
            while len(self.succ[u]) == 0:
                u = rng.randrange(self.N)
            v = int(rng.choice(list(self.succ[u])))
            return [u, v, u], [v, self.EOS]
        p = rng.choice(self.splits["sft"])
        return self.prompt(p), self.sft_example(p, rng) + [self.EOS]

    def distance(self, problem, a, b):
        """1 - edge-set Jaccard overlap of two paths."""
        s = problem[0]
        ea = self._edges(s, a); eb = self._edges(s, b)
        return 1.0 - len(ea & eb) / len(ea | eb)

    def _edges(self, s, gen):
        nodes = [s] + [v for v in gen if v < self.N]
        return set(zip(nodes[:-1], nodes[1:]))

    def step_rewards(self, problem, gen, R):
        """Process reward from Wang et al. 2025: -R on a non-edge, +R on reaching t (both terminal)."""
        s, t = problem
        u, rs = s, []
        for v in gen:
            if v >= self.N or not self.adj[u, v]:
                rs.append(-R); break
            if v == t:
                rs.append(R); break
            rs.append(0.0); u = v
        return rs or [-R]          # empty gen (PAD sampled first): an invalid move
