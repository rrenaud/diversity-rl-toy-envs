"""Environment interface. A new task is a problem sampler, a verifier and a solution enumerator.

Token conventions: the model sees prompt(problem) and then generates up to `max_new` tokens. Generation
stops at EOS or at stop_token(problem) (if not None); that stop token is kept in the generated list.
`gen` below always means the generated tokens up to and including the stop token (no PAD).
"""
import random


class Env:
    name = "base"
    vocab: int          # total vocab size including EOS and PAD
    EOS: int
    PAD: int
    prompt_len: int     # every prompt has this length
    max_new: int        # generation budget

    # splits: dict with "sft", "rl", "heldout", "val" -> list of hashable problems. "val" is disjoint from the RL and
    # held-out splits: for picking hyperparameters (scripts/pick_kl.py --split val), never for reported results.
    splits: dict

    @property
    def max_len(self):
        return self.prompt_len + self.max_new

    def prompt(self, problem):
        raise NotImplementedError

    def stop_token(self, problem):
        return None

    def verify(self, problem, gen):
        """1.0 if gen is a correct answer, else 0.0."""
        raise NotImplementedError

    def verify_batch(self, problems, gens):
        return [self.verify(p, g) for p, g in zip(problems, gens)]

    def canonical(self, problem, gen):
        """Hashable solution id, so syntactic variants of one solution count once."""
        return tuple(gen)

    def solutions(self, problem):
        """The full set of canonical solution ids."""
        raise NotImplementedError

    def solution_tokens(self, problem, sol):
        """All generated-token sequences (each ending in its stop token) that map to canonical `sol`.
        Used to compute the model's exact probability of each solution by teacher forcing."""
        raise NotImplementedError

    def sft_example(self, problem, rng: random.Random):
        """A uniformly random correct solution, as generated tokens (ending in the stop token)."""
        raise NotImplementedError

    def sft_sequence(self, rng: random.Random):
        """One SFT training sequence: (prompt tokens, target tokens). Default: random SFT problem."""
        p = rng.choice(self.splits["sft"])
        return self.prompt(p), self.sft_example(p, rng)

    def distance(self, problem, a, b):
        """Task-specific distance in [0, 1] between two correct gens (novelty bonus)."""
        sa, sb = set(self.canonical(problem, a)), set(self.canonical(problem, b))
        return 1.0 - len(sa & sb) / max(1, len(sa | sb))

    def step_rewards(self, problem, gen, R):
        """Per-token rewards for Q-learning: list (len <= len(gen)) whose last entry is terminal.
        Default: sparse +R / -R at the end."""
        return [0.0] * (len(gen) - 1) + [R if self.verify(problem, gen) else -R]

    def describe(self):
        return {k: len(v) for k, v in self.splits.items()}


def make_env(name, seed, **cfg):
    if name == "graph_paths":
        from envs.graph_paths.env import GraphPaths
        return GraphPaths(seed=seed, **cfg)
    if name in ("sat", "subset", "latin", "queens"):
        from envs.tiny_tasks.env import TinyTask
        return TinyTask(name, seed=seed, **cfg)
    if name == "sts_puzzles":
        from envs.sts_puzzles.env import StsPuzzles
        return StsPuzzles(seed=seed, **cfg)
    if name == "progsyn":
        from envs.progsyn.env import ProgSyn
        return ProgSyn(seed=seed, **cfg)
    from envs.proto.env import PROTO
    if name in PROTO:
        return PROTO[name](seed=seed, **cfg)
    raise ValueError(f"unknown env {name}")
