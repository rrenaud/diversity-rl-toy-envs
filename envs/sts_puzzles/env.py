"""StS2 single-turn combat puzzles as a diversity env (see envs/base.py for the interface).

Data is a pool dir from build_dataset.py: sft.jsonl / rl.jsonl / heldout.jsonl (puzzle spec + every
winning play sequence + which wins are minimal + each win's minimal "core"), vocab.json and meta.json.
Prompt = string tokens describing the state, left-padded to a fixed length.
Completion = plays like `Strike e0 Bash e0 END` (target token only for targeted cards), stop = END.

verify() is a lookup in the precomputed win set; with probability replay_check it is also checked
against a fresh replay in the real sim.

canonical_mode:
  minimal  (default) canonical = card+target multiset; solutions = multisets of the minimal wins.
           A padded win is correct but its multiset is not a solution, so it adds no coverage.
  multiset canonical = multiset; solutions = multisets of all wins
  seq      canonical = ordered plays; solutions = all wins
distance (novelty bonus):
  edit     normalized edit distance between raw play sequences (padding/reordering looks novel)
  core     1 - multiset Jaccard between the minimal cores the two wins reduce to (aliases -> 0)
"""
import json
import os
import random
from collections import Counter

import numpy as np

from envs.base import Env
from envs.sts_puzzles import metrics

SPECIALS = ["<pad>", "<sep>", "<eos>", "END"]


# ---- text serialization (string tokens; the builder turns these into a vocab) ----

def num(n):
    return f"#{int(n)}"


def prompt_tokens(spec):
    from envs.sts_puzzles import sim
    c = sim.build(spec)
    g = spec["goal"]
    t = ["LETHAL"] if g["type"] == "lethal" else ["SURVIVE", "loss", num(g["max_loss"])]
    t += [spec["char"], "hp", num(c.player.current_hp), "en", num(c.energy)]
    for p, a in sim.powers_of(c.player):
        t += ["pow", p, num(a)]
    t += ["hand"]
    for k in c.hand:
        t += [sim.card_label(k), "X" if k.has_energy_cost_x else num(c.modified_card_cost(c.player, k))]
    for j, e in enumerate(c.enemies):
        t += [f"e{j}", sim.camel(e.monster_id or "monster"), "hp", num(e.current_hp), "blk", num(e.block)]
        for typ, dmg, hits in sim.intents_of(c, e):
            t += [typ] + ([num(dmg), "x", num(hits)] if dmg else [])
        for p, a in sim.powers_of(e):
            t += ["pow", p, num(a)]
    return t + ["<sep>"]


def completion_tokens(seq):
    out = []
    for lab, tgt in seq:
        out += [lab] + ([f"e{tgt}"] if tgt is not None else [])
    return out + ["END"]


def _is_tgt(t):
    return t.startswith("e") and t[1:].isdigit()


def parse_completion(toks):
    """String tokens -> list of (label, target), or None if malformed (must end with exactly one END)."""
    if not toks or toks[-1] != "END" or "END" in toks[:-1]:
        return None
    seq, i = [], 0
    body = toks[:-1]
    while i < len(body):
        lab = body[i]
        if _is_tgt(lab) or lab.startswith("#") or lab in SPECIALS:
            return None
        tgt = None
        if i + 1 < len(body) and _is_tgt(body[i + 1]):
            tgt = int(body[i + 1][1:]); i += 1
        seq.append((lab, tgt)); i += 1
    return seq


def parse_text(s):
    """'Strike>e0 Bash>e0 END' -> [(Strike, 0), (Bash, 0)]."""
    seq = []
    for w in s.split()[:-1]:
        lab, _, t = w.partition(">")
        seq.append((lab, int(t[1:]) if t else None))
    return seq


def fmt(seq):
    return " ".join(a if t is None else f"{a}>e{t}" for a, t in seq) + (" " if seq else "") + "END"


def multiset(seq):
    """Order-free canonical form: sorted (label, target) multiset (same as solver.multiset)."""
    return tuple(sorted(seq, key=lambda a: (a[0], -1 if a[1] is None else a[1])))


def multiset_jaccard(a, b):
    ca, cb = Counter(a), Counter(b)
    union = sum((ca | cb).values())
    return sum((ca & cb).values()) / union if union else 1.0


class Puzzle:
    """One evaluated puzzle: win set as tuples, minimal flags, cores."""
    __slots__ = ("prompt", "wins", "win_idx", "minimal", "core", "spec", "min_ms")

    def __init__(self, rec, stoi, prompt_len, pad):
        p = [stoi[s] for s in rec["prompt"]]
        self.prompt = [pad] * (prompt_len - len(p)) + p
        self.wins = [tuple(parse_text(w)) for w in rec["wins"]]
        self.win_idx = {w: i for i, w in enumerate(self.wins)}
        self.minimal = set(rec["minimal"])
        self.core = rec["core"]
        self.spec = rec["spec"]
        self.min_ms = {multiset(self.wins[i]) for i in self.minimal}


class StsPuzzles(Env):
    def __init__(self, seed=0, data="envs/sts_puzzles/data/lethal_v1", canonical_mode="minimal",
                 distance="edit", replay_check=0.01, n_val=0):
        assert canonical_mode in ("minimal", "multiset", "seq") and distance in ("edit", "core")
        self.name = f"sts_puzzles_{canonical_mode}"
        self.mode, self.dist_mode, self.replay_check = canonical_mode, distance, replay_check
        self.data = data
        self.itos = json.load(open(os.path.join(data, "vocab.json")))
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        meta = json.load(open(os.path.join(data, "meta.json")))
        self.PAD, self.SEP, self.EOS, self.END = (self.stoi[s] for s in SPECIALS)
        self.vocab = len(self.itos)
        self.prompt_len, self.max_new = meta["prompt_len"], meta["max_new"]
        self.puz = []
        self.splits = {}
        for split in ("rl", "heldout"):
            start = len(self.puz)
            with open(os.path.join(data, f"{split}.jsonl")) as f:
                for line in f:
                    self.puz.append(Puzzle(json.loads(line), self.stoi, self.prompt_len, self.PAD))
            self.splits[split] = list(range(start, len(self.puz)))
        # n_val > 0: hold out the last n_val RL puzzles as "val" (the dataset's held-out split has no spare ones), and drop
        # RL puzzles sharing a hand with them. Off by default: it shrinks the RL pool by about n_val.
        if n_val:
            hand = lambda i: tuple(map(tuple, self.puz[i].spec["hand"]))
            assert n_val < len(self.splits["rl"])
            val = self.splits["rl"][-n_val:]
            vh = {hand(i) for i in val}
            self.splits["val"] = val
            self.splits["rl"] = [i for i in self.splits["rl"][:-n_val] if hand(i) not in vh]
        self.n_eval_puz = len(self.puz)
        # SFT pool is big and only SFT needs it: problem ids past the eval puzzles, loaded on first use
        self.splits["sft"] = range(self.n_eval_puz, self.n_eval_puz + meta["counts"]["sft"])
        self._sft = None
        self._check_rng = random.Random(seed + 7)
        self._tok_cache = {}

    # ---- SFT pool ----
    def _load_sft(self):
        if self._sft is None:
            prompts, wins = [], []
            with open(os.path.join(self.data, "sft.jsonl")) as f:
                for line in f:
                    r = json.loads(line)
                    p = [self.stoi[s] for s in r["prompt"]]
                    prompts.append([self.PAD] * (self.prompt_len - len(p)) + p)
                    wins.append("|".join(r["wins"]))
            self._sft = (np.array(prompts, dtype=np.int16), wins)
        return self._sft

    def _toks(self, win_text):
        t = self._tok_cache.get(win_text)
        if t is None:
            t = [self.stoi[x] for x in completion_tokens(parse_text(win_text))]
            if len(self._tok_cache) < 1_000_000:
                self._tok_cache[win_text] = t
        return t

    def sft_sequence(self, rng):
        """Random SFT puzzle, uniformly random winning sequence (padded wins included)."""
        P, W = self._load_sft()
        i = rng.randrange(len(W))
        ws = W[i].split("|")
        return P[i].tolist(), self._toks(ws[rng.randrange(len(ws))])

    # ---- Env interface (eval puzzles) ----
    def _p(self, problem):
        if problem >= self.n_eval_puz:
            raise IndexError("SFT-pool problems are only used through sft_sequence")
        return self.puz[problem]

    def prompt(self, problem):
        return self._p(problem).prompt

    def stop_token(self, problem):
        return self.END

    def decode(self, gen):
        return parse_completion([self.itos[t] if 0 <= t < self.vocab else "?" for t in gen])

    def win_index(self, problem, gen):
        """Index of gen's play sequence in the win set, or None."""
        seq = self.decode(gen)
        if seq is None:
            return None
        pz = self._p(problem)
        i = pz.win_idx.get(tuple(seq))
        if self.replay_check and self._check_rng.random() < self.replay_check:
            from envs.sts_puzzles import sim
            legal, won = sim.replay(pz.spec, seq)
            assert (legal and won) == (i is not None), ("win-set lookup disagrees with sim replay", pz.spec, seq)
        return i

    def verify(self, problem, gen):
        return float(self.win_index(problem, gen) is not None)

    def _canon(self, seq):
        return tuple(seq) if self.mode == "seq" else multiset(seq)

    def canonical(self, problem, gen):
        seq = self.decode(gen)
        return self._canon(seq) if seq is not None else tuple(gen)

    def solutions(self, problem):
        pz = self._p(problem)
        if self.mode == "minimal":
            return sorted(pz.min_ms, key=repr)
        return sorted({self._canon(s) for s in pz.wins}, key=repr)

    def solution_tokens(self, problem, sol):
        return [[self.stoi[t] for t in completion_tokens(s)] for s in self._p(problem).wins if self._canon(s) == sol]

    def sft_example(self, problem, rng):
        pz = self._p(problem)
        return [self.stoi[t] for t in completion_tokens(pz.wins[rng.randrange(len(pz.wins))])]

    def distance(self, problem, a, b):
        if self.dist_mode == "core":
            pz = self._p(problem)
            ia, ib = self.win_index(problem, a), self.win_index(problem, b)
            if ia is None or ib is None:
                return 1.0
            ca, cb = pz.core[ia], pz.core[ib]
            return 0.0 if ca == cb else 1.0 - multiset_jaccard(pz.wins[ca], pz.wins[cb])
        sa, sb = self.decode(a) or [], self.decode(b) or []
        if self.mode == "multiset":
            sa, sb = multiset(sa), multiset(sb)
        return metrics.norm_edit(sa, sb)

    # ---- extra per-problem metrics (core/eval.py calls this with the n samples of one problem) ----
    def sample_metrics(self, problem, gens):
        pz = self._p(problem)
        idx = [self.win_index(problem, g) for g in gens]
        ok = [i for i in idx if i is not None]
        nan = float("nan")
        if not ok:
            return dict(cov_seq=0.0, cov_multiset=0.0, pad_rate=nan, distinct1=nan, distinct2=nan, pair_edit=nan)
        cnt = Counter(ok)
        ms_all = {multiset(w) for w in pz.wins}
        ms_found = {multiset(pz.wins[i]) for i in cnt}
        seqs = [list(pz.wins[i]) for i in ok]
        # exact mean pairwise edit over all sample pairs, from the few distinct sequences and their counts
        keys = list(cnt)
        N = len(ok)
        tot = 0.0
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                tot += cnt[keys[x]] * cnt[keys[y]] * metrics.norm_edit(pz.wins[keys[x]], pz.wins[keys[y]])
        return dict(cov_seq=len(cnt) / len(pz.wins), cov_multiset=len(ms_found) / len(ms_all),
                    pad_rate=sum(i not in pz.minimal for i in ok) / N,
                    distinct1=metrics.distinct_n(seqs, 1), distinct2=metrics.distinct_n(seqs, 2),
                    pair_edit=tot / (N * (N - 1) / 2) if N > 1 else nan)
