# Environment design guide

What makes an environment useful for this repo's question: does RL collapse onto a few solutions, and does a diversity
method prevent that? Each rule comes from something that went wrong or right in an existing env. The numbers are from
`results/env_check/report.md`, `results/env_value.md`, [PLAN_memorization.md](PLAN_memorization.md) and the
[README](README.md). Limits are judgment calls, not theory.

## Checklist

| # | Rule | Checked by |
|---|---|---|
| 1 | Most prompts have several correct answers, all enumerable | by hand |
| 2 | One canonical id per real solution; every spelling maps to it | `tests/test_env_contract.py` |
| 3 | At least 12,800 distinct RL prompts, plus val and held-out | `check_env.py` stage 1 |
| 4 | RL, val and held-out disjoint; SFT never emits a val or held-out prompt | contract test, stage 1 |
| 5 | A small model can learn it: several bases, coverage high before RL | by hand |
| 6 | RL and unseen prompts score the same before RL (gap ≤ 0.03) | stage 2 |
| 7 | RL adds little memorization (gap added ≤ 0.05) | stage 3 |
| 8 | Plain GRPO loses ≥ 0.10 coverage while prompts rarely repeat | stage 3 |
| 9 | The distance measures the difference you care about | by hand |
| 10 | It separates methods in a few seeds, at a few minutes per run | by hand, after a sweep |

## Designing the task

**1. Many correct answers, all enumerable.** Coverage and KL to uniform are exact only because `solutions()` returns the
whole set. With one answer there is nothing to collapse. On the weak-setup graph 55% of held-out prompts have a single
path; that is one likely reason it shows so little collapse. Median solutions per held-out prompt elsewhere: SAT and
subset sum 17, 10-queens 10, Latin 6, progsyn 6 functions, StS 2 minimal wins (StS drops puzzles with fewer than 2). Keep the
largest sets small enough to enumerate and to score every spelling (progsyn drops specs with over 3,000 programs).

**2. Canonical solutions.** If two strings are the same solution, `canonical` must say so, or a bonus gets paid for
respelling. Subset sum avoids it by requiring sorted output. StS strips padding (canonical = the minimal win). Progsyn uses the
function a program computes and still counts strings separately, which is how we know that part of the diversity from
unlikeliness, LOO-Eigen and string novelty is respelling.

**3. Enough prompts.** Runs draw 400 steps × 32 prompts = 12,800. Aim for a pool at least that large, so a prompt is seen about once.
Count the prompt space first, because it can be smaller than it looks:

| env | RL pool | draws per prompt | what limits it |
|---|---|---|---|
| Latin, subset, SAT | 20,000 | 0.6 | nothing |
| StS | 19,375 | 0.7 | solver time |
| 10-queens | 1,432 | 8.9 | about 3,480 prompts in total |
| progsyn | 1,074 (8,000 with `--rl_pool`) | 11.9 (1.6) | about 9,900 usable specs |
| graph | 576 / 939 | 22.2 / 13.6 | node pairs in one 200-node graph |

**4. Clean splits.** Use four: `sft`, `rl`, `val` (picks hyperparameters) and `heldout` (reported, 400 problems). Compare
*prompts*, and drop near-duplicates too: StS separates RL and val by hand of cards, not just by puzzle. The SFT sampler is
easy to miss: ours for 10-queens drew from all prompts, and 32% of its samples were val or held-out. SFT should avoid RL
prompts as well: queens' SFT saw them, and `queens_p41` starts with a gap of 0.28 before any RL.

**5. Learnable, with room to move.** Test SFT before building anything else. 3-SAT with 10 variables and 34 clauses never
learned, 8 and 20 did; modular equations never left chance and were dropped. Aim for several bases of one task, from about 0.15 to
0.60 pass@1, with coverage above about 0.75 at 512 samples. If base coverage is low, RL can *raise* it: the weak graph
bases go from 0.48–0.57 to 0.70–0.74, so there is no collapse to prevent. If SFT plateaus early, try more SFT data (Latin
0.23 → 0.65 pass@1) or a bigger model (progsyn 12% → 46% with both).

**9. A distance that means something.** `distance` drives the novelty bonus and must be 0 for identical answers, symmetric and
within [0, 1]. A distance that is often 0 within a group gives the bonus nothing to work with: on progsyn's weakest base with
plain GRPO, semantic novelty added less behavior than string novelty, probably for this reason. If there are two meaningful
levels, offer both as an env flag.

## Checking it

**6–8. Run the gate before any bonus.** `scripts/check_env.py` compares pass@1 on RL and unseen prompts, then runs plain
GRPO on a large and a small pool to see how much of the collapse comes from repeats. 11 of 24 bases pass.

| task | gap added by RL | coverage lost, fewest repeats | result |
|---|---|---|---|
| Latin (5 bases) | 0.00 to 0.03 | 0.31 to 0.52 | pass |
| StS (3) | 0.00 | 0.20 to 0.32 | pass |
| Subset (2) | 0.00 | 0.33 to 0.48 | pass |
| SAT (1) | 0.02 | 0.81 | pass |
| progsyn (4) | 0.30 to 0.38 | 0.27 to 0.46 at 8,000 prompts | fail: real collapse, heavy memorization |
| 10-queens (3) | 0.13 to 0.23 | 0.40 to 0.59 at 8.9 draws | fail: can't tell collapse from memorization |
| graph (6) | 0.09 to 0.20 | gains, or loses 0.04 | fail: memorizes, barely collapses |

The gap limit can miss memorization when RL does not improve accuracy: with its pool cut to 1,000, `subset_p14` still
passes it. Look at pass@1 as well.

**10. Passing is not the same as useful.** The gate says a result can be trusted, not that the base can rank methods. In
`results/env_value.md` (older RL-split KL references) `subset_p25` needs an estimated 241 seeds to separate them on coverage and `latin_p25`
90, while `latin_p60` and `sts_mid` need 2. On Latin the strongest base separated methods best. A run takes about 1–2 minutes with
six in parallel on a 4090. The current core suite predates the gate: `queens_p23` and `graph_s24000` are in it and
fail, so read their results with that in mind.

**Comparing methods.** The reference is always GRPO + KL-to-base with the KL picked on `val`; on the RL split the pick rewards
memorization. Use at least 3 RL seeds with SE over seeds, and call a win at 3 SE. Report the coverage the reference lost next to
raw gains: a method gains more wherever there is more to win back.

## Adding an environment

1. **Write `envs/<name>/env.py`**, a subclass of `Env` ([envs/base.py](envs/base.py)):

   | needed | notes |
   |---|---|
   | `vocab`, `EOS`, `PAD`, `prompt_len`, `max_new` | every prompt has the same length |
   | `splits` | `sft`, `rl`, `val`, `heldout`; fixed by `seed` |
   | `prompt`, `verify`, `canonical` | `gen` includes the stop token |
   | `solutions`, `solution_tokens` | all ids, and all token strings for each |
   | `sft_example` or `sft_sequence` | uniform over correct answers, so the base starts diverse |
   | `distance` | default: Jaccard on the canonical ids |
   | `sample_metrics`, `token_exact_metrics` | optional extra columns |

   Constructor options become `train.py` flags (`--n_rl 20000`). Give it one for the pool size.
2. **Register it** in `make_env` (`envs/base.py`) and in `ENVS` in `tests/test_env_contract.py`, then run
   `python3 -m pytest tests/test_env_contract.py -k <name>`.
3. **Check it on paper**, with no model or GPU:
   ```
   python3 scripts/check_env.py --name myenv --stages 1 --device cpu -- --env myenv --rl_lr 3e-4
   ```
4. **Train bases at several strengths.** This writes `base.pt` and `base_s<step>.pt`:
   ```
   python3 train.py --env myenv --sft_steps 24000 --sft_save_at 3000,6000,12000 --base_ckpt checkpoints/myenv/base.pt \
       --sft_only --n_eval 512 --max_eval_problems 400 --eval_splits heldout,rl,val --out /dev/null
   ```
   This evaluates `base.pt` only; rerun with `--base_ckpt checkpoints/myenv/base_s6000.pt` to evaluate a rung.
5. **Run the full gate** on each base worth keeping. If the pool is small, give `--bigger` the flags for a larger one:
   ```
   python3 scripts/check_env.py --name myenv_p25 -- --env myenv --rl_lr 3e-4 --base_ckpt checkpoints/myenv/base_s6000.pt
   ```
   Exit code 0 means everything passed, 1 that a check failed or is unclear, 2 that a run crashed. Each call rewrites
   `report.md` in `--out` (default `results/env_check`, which holds the 24-base report), so pass `--out results/env_check_myenv`.
6. **Tune the baseline and sweep the methods.** Add `(name, flags, "results/myenv/p25")` to `TUNEDKL_BASES` in
   `scripts/sweep.py`, with `--n_eval 512 --max_eval_problems 400` in the flags. Then this runs the KL grid, picks on val
   and runs every method on that KL, into `results/mem/<name>/`:
   ```
   ONLY=myenv_p25 scripts/mem2.sh backup
   ```
   Try it first with `MEM2_SMOKE=1` (tiny runs, separate output folder).

Steps 4–6 use the GPU, so on the shared machines submit them through `gpuq`, after a tiny CPU run of each.

**If it fails the gate:** too many draws → enlarge the prompt space or the pool. Gap before RL → SFT is seeing RL prompts. Gap added by RL
with few draws → the model may be too large for the task, as with the 4.8M progsyn bases at 8,000 prompts. No coverage loss → more solutions per
prompt or a stronger base.
