"""Diversity metrics over card-play sequences. A sequence is a list of (label, target) actions (no END)."""
import itertools


def coverage(found, solutions):
    """Distinct canonical solutions found / total canonical solutions."""
    S = set(solutions)
    return len(set(found) & S) / max(1, len(S))


def distinct_n(seqs, n=1, with_targets=False):
    """Unique n-grams / total n-grams over card names (targets dropped unless with_targets)."""
    tot, uniq = 0, set()
    for s in seqs:
        toks = [a if with_targets else a[0] for a in s]
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        tot += len(grams)
        uniq.update(grams)
    return len(uniq) / tot if tot else 0.0


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm_edit(a, b):
    """Levenshtein distance over whole actions (card+target), divided by the longer length."""
    return edit_distance(a, b) / max(1, len(a), len(b))


def mean_pairwise_edit(seqs):
    pairs = list(itertools.combinations(seqs, 2))
    return sum(norm_edit(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0
