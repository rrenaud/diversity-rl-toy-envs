"""Exhaustive single-turn solver: DFS over (label, target) plays by deep-copying the CombatState.

Every node is a legal stopping point (END is always legal), so #legal sequences = #nodes in the play
tree. A sequence after which combat is over (last enemy died) can only be followed by END.
"""
import time

from envs.sts_puzzles import sim


class TooBig(Exception):
    pass


def solve(spec, max_nodes=200_000, reseed=None):
    """Returns dict(n_legal, wins (list of action tuples, no END), n_nodes, secs, max_depth)."""
    t0 = time.perf_counter()
    goal = spec["goal"]
    wins, n = [], [0]
    depth = [0]

    def dfs(c, seq):
        n[0] += 1
        if n[0] > max_nodes:
            raise TooBig
        depth[0] = max(depth[0], len(seq))
        end = sim.clone(c) if goal["type"] == "survive" else c   # survive runs the enemy turn
        if sim.goal_met(end, goal):
            wins.append(tuple(seq))
        for a in sim.legal_actions(c):
            d = sim.clone(c)
            if sim.apply(d, a):
                dfs(d, seq + [a])

    dfs(sim.build(spec, reseed), [])
    return dict(n_legal=n[0], wins=wins, secs=time.perf_counter() - t0, max_depth=depth[0])


def multiset(seq):
    """Order-free canonical form: sorted (label, target) multiset."""
    return tuple(sorted(seq, key=lambda a: (a[0], -1 if a[1] is None else a[1])))


def minimal(wins):
    """Wins from which no single play can be dropped while still winning ("no wasted plays").
    Uses membership in the full win set, so it needs the complete enumeration."""
    W = set(map(tuple, wins))
    return [w for w in wins if not any(w[:i] + w[i + 1:] in W for i in range(len(w)))]


def fmt(seq):
    return " ".join(a if t is None else f"{a}>e{t}" for a, t in seq) + (" " if seq else "") + sim.END


def solve_by_replay(spec, max_nodes=20_000):
    """Reference enumerator with no cloning: every node is rebuilt from the spec and replayed.
    Slow (O(depth) per node); used to validate solve()."""
    goal, wins, n = spec["goal"], [], [0]

    def state(seq):
        c = sim.build(spec)
        for a in seq:
            assert sim.apply(c, a)
        return c

    def dfs(seq):
        n[0] += 1
        if n[0] > max_nodes:
            raise TooBig
        if sim.goal_met(state(seq), goal):
            wins.append(tuple(seq))
        for a in sim.legal_actions(state(seq)):
            c = state(seq)
            if sim.apply(c, a):
                dfs(seq + [a])

    dfs([])
    return dict(n_legal=n[0], wins=wins)
