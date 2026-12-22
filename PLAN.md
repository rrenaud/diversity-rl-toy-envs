# Plan

Goal: find out which diversity methods keep RL from collapsing onto one solution, and whether keeping
diversity turns into higher pass@k, across several small environments whose solution sets can be
counted exactly. Every run should fit on 2 CPU cores or one RTX 4090.

## Progress (Dec 17, 2026)

- **Phase 0 done.** `core/` + `envs/` + `train.py`; the legacy script is under `envs/graph_paths/legacy/`.
  KV cache, vectorized verifier and batched LOO-Eigen added. Parity: 3-seed strong-base reruns match the
  saved GRPO and novelty results (`results/parity_graph_strong/`).
- **Phase 1 done.** `--rl_seed`; exact coverage, KL(U‖P), effective solutions and exact pass@1 from
  `solutions()`; distinct in canonical units; `scripts/summarize_sweep.py` (SE over seeds, 3-SE wins).
  Weak-base sweep, 6 methods × 3 seeds at n=512: `results/phase1_graph_weak/summary.md`.
- **GPU.** A run takes about 15 s on the 4090 vs about 7 min on 2 CPU cores, so a 72-run sweep takes
  about 20 GPU-minutes (`scripts/sweep.py --device cuda`). Python overhead now dominates.
- **Phase 2 done (Dec 17).** `envs/tiny_tasks/` (3-SAT, subset, Latin, queens); all 7 shipped bases match
  the package's numbers through the new eval. SFT resumed on the GPU with 2M examples: Latin was
  data-limited (0.23 → 0.65 pass@1; bases at 0.15/0.25/0.40/0.50/0.60); subset levels off near 0.23.
  Fixed: Q-learning padding on fixed-length tasks and on empty generations; queens RL pool (only 1,432
  prompts outside the test set); eval batches sized by tokens (long SAT prompts ran out of GPU memory).
- **Phase 3 done (Dec 17).** 6 methods × 3 seeds × 4 tasks, weak bases: see README. GRPO collapses
  everywhere; bonuses win big on 3-SAT, modestly on queens, not on Latin. 72 runs took 19 GPU-minutes.
- **Queued:** Phase 4, methods (+ gradient-distance weight) across base quality; Phase 5, bonuses at
  2x / 4x weight and GRPO + KL-to-base (`--kl_base`). Soft Q needs tuning for final-answer rewards.

## Where things stood (Dec 16, 2026)

- **Graph path-finding** (this repo): 14 RL methods compared on the strong base, one seed. Five methods
  add 0.28–0.39 distinct correct paths over GRPO at no pass@1 cost. The strong base has hit a ceiling:
  pass@128 is 0.98, and the best methods reach about the base model's own diversity. See README.
- **Four more tasks have trained SFT bases** in a separate package, `tiny-passk-tasks.tar.gz` (code,
  checkpoints, resume state). Model: 0.8M-param GPT trained by SFT on uniform random solutions.
  Held-out pass@1 is about 15%, and pass@16 is already 75–87%, so there is room for pass@k effects.

| Task | Setting | SFT pass@1 | Notes |
|---|---|---|---|
| Subset sum | 10 ints in 1..20, output sorted indices | 13.9%, about 22% at stop and still rising | Train longer |
| Latin square | 5x5, 8 givens | 16.6–20.5%, about 23% at stop and still rising | Train longer |
| 3-SAT | 8 vars, 20 clauses (eased) | 14.9%, flat at about 18% | 10 vars / 34 clauses never learned |
| N-queens | 10x10, 2 rows given | 40.9%, plateaus about 42% | Only 724 solutions in total: memorizable, so held-out means little |
| Modular linear equations | | never left chance | Dropped |

## Phase 0: restructure for more environments

The graph code is a single file today. Split it so a new environment is a sampler, a verifier and a
solution enumerator, with nothing else to write.

```
core/model.py         GPT, sampling (add a KV cache: sampling is about 60% of a step)
core/rl.py            RL loop and every method flag (GRPO, Q, bonuses, PKPO, NSR, UCB, ...)
core/bonuses.py       novelty, LOO-EigenScore (base / policy / grad), fake reward, unlikeliness
core/eval.py          pass@k, distinct-correct at matched accuracy, coverage, KL to uniform
envs/graph_paths/     current task; graph code moves here
envs/<task>/          one folder per environment
envs/base.py          the interface below
compare.py, summarize.py  generalized over environments
```

Environment interface:

| Method | Returns |
|---|---|
| `make(seed, **cfg)` | problem splits (SFT / RL / held-out) and the vocab |
| `prompt(problem)` | prompt tokens |
| `verify(problem, tokens)` | reward 0 or 1 |
| `canonical(problem, tokens)` | hashable solution id, so syntactic variants count once |
| `solutions(problem)` | the full solution set (enumeration or DP) |
| `sft_example(problem)` | a uniformly random correct solution |
| `distance(a, b)` | task-specific distance for the novelty bonus (edge Jaccard, Hamming, set difference) |

Done when the graph GRPO and novelty runs, re-run through the new code, match their saved JSONs to
within eval noise.

## Phase 1: fix the measurement before adding environments

1. **`--rl_seed`**, separate from `--seed`, which today also changes the graph and the base model.
2. **New metrics**, all exact because `solutions()` is known:
   - coverage = fraction of the solution set that appears in the n samples
   - KL from the uniform distribution over valid solutions to the model's distribution over valid solutions
   - distinct correct at matched accuracy, in canonical units
3. **A graph sweep on the weak base** (`results/run2.json` config, where pass@128 has room to move):
   3 RL seeds × {GRPO, novelty, LOO-Eigen gradients, LOO-Eigen base states, unlikeliness, fake reward},
   with 512 samples per problem.
4. **Statistics:**
   - Compare methods on the mean over seeds, with the SE taken over seeds, not over problems.
   - With about 6 methods per sweep, call a method a win only at 3 SE over GRPO; at 2 SE, about 0.3
     false wins are expected by chance.

## Phase 2: bring in the new environments, in this order

1. **Subset sum.** Cleanest diversity metric (sorted index sets, no aliasing), still learning. Resume
   SFT until pass@1 plateaus.
2. **Latin square 5x5.** Global constraints instead of local edge checks; still learning.
3. **3-SAT, 8 vars / 20 clauses.** Prefix-tree solutions, so the soft-Q target and coverage are exact.
   Its base is weak (flat at 18%), which makes it the regime where RL can expand pass@k.
4. **N-queens 10x10: diagnostic only.** All 724 solutions can be memorized, so read it as a
   memorization case, not a generalization one.

For each: port the env into `envs/`, import the checkpoint, confirm the base eval matches the package's
numbers, then run plain GRPO once to see whether diversity collapses there at all before sweeping
methods.

## Phase 3: method sweep across environments

- **Methods:** GRPO, novelty (task distance), LOO-Eigen gradients, LOO-Eigen base states,
  unlikeliness, fake reward, soft Q.
- **Seeds:** 3 per method.
- **Questions:**
  - Does the ranking of methods hold across environments?
  - Does the diversity gain raise pass@k on the weak bases?
  - Do domain-agnostic signals (eigen) keep matching the task-specific novelty bonus once syntactic
    aliasing is possible?
- **Reward-hacking check:** in any environment with syntactic variants, report diversity in canonical
  units only. A novelty bonus on raw strings can be gamed by reordering.

## Compute

- Graph runs take about 10 minutes on 2 CPU cores: 2.5 minutes of RL and 7 minutes of eval.
- Phase 1 sweep (6 methods × 3 seeds): about 3 hours on CPU, or under an hour after the KV cache and a
  lighter eval (held-out split only).
- Phase 3 (4 environments × 7 methods × 3 seeds = 84 runs): about 14 CPU-hours. On the 4090,
  probably 1–2 hours, since these models are tiny and the work is dominated by Python overhead.

## Memorization due diligence

RL-split pass@1 runs 17–38 points above held-out on the small-pool bases (progsyn, queens, graph). Plan:
[PLAN_memorization.md](PLAN_memorization.md) (validation split for KL selection, gap column, pool-size robustness;
progsyn first).

## Open questions

- Does a 1M model learn 3-SAT beyond 8 variables with a chain-of-thought format (for example, emitting
  clause checks)?
- Is "distinct solutions" the right headline metric, or should coverage and KL to uniform replace it?
  They don't saturate at the base model's diversity the way distinct paths did on the strong graph base.
- Should the env set include one task with syntactic aliasing on purpose (Countdown-style), to test
  whether the bonuses can be gamed?
  Partly answered by `envs/progsyn` (programs vs the functions they compute): the syntactic novelty bonus
  does buy redundant spellings (+0.85 spellings per function), yet it still beats the semantic bonus on
  semantic coverage at weight 0.5 (3 seeds, plain GRPO). On GRPO + tuned KL (0.05, picked on val) that lead is gone: the
  two add about the same semantic coverage, and only the syntactic bonus still buys spellings.
