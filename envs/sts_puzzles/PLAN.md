# Plan: small models on Slay the Spire 2 combat puzzles

Goal: add StS2 one-turn combat puzzles as a fifth task family and ask the same questions as the other
tasks. Do the diversity methods keep RL from collapsing onto one line of play, and does that raise
pass@k? Diversity is measured on the sequence of cards played.

What exists (Dec 18, 2026):
- **Datasets:** `data/ironclad_lethal.jsonl` (1,500 puzzles) and `data/ironclad_survive.jsonl` (1,000),
  each with every winning sequence.
- **Env:** `StsPuzzles` in `env.py`, registered as `--env sts_puzzles`.
- **Tests:** 8 pass. See the agent report in the session log for solver details and stats.

Implemented (Dec 18, 2026, evening):
- **Pools** (`build_dataset.py`): one pass writes `data/lethal_v1/{sft,rl,heldout}.jsonl` + `vocab.json` +
  `meta.json`. Each record carries its full win set, minimal-win indices and each win's minimal core.
  Held-out hands are disjoint from SFT and RL. Deviation: one solver cap (20k nodes) for all pools,
  so SFT win sets are exact too; the reseed check runs only on RL/held-out candidates.
- **Env** (`env.py`): `--data <pool dir>`; verify is a win-set lookup with a 1% sim-replay spot check
  (`--replay_check`). `--canonical_mode minimal` (default) / `multiset` / `seq`; `--distance edit` (raw)
  or `core` (aliases of one minimal solution score 0). The SFT pool loads lazily, only for SFT.
- **Metrics:** `env.sample_metrics` adds cov_seq, cov_multiset, pad_rate, distinct1/2 and pair_edit to
  every eval split; `summarize_sweep.py` and the train log pick them up.
- **Ladder:** `train.py --sft_save_at` saves intermediate SFT checkpoints; `scripts/sts_ladder.sh` runs
  SFT once and evals every rung (`checkpoints/sts/lethal_s<N>.pt`).
- **Sweeps:** `sts_p3_{lo,mid,hi}`, `sts_p5`, `sts_alias` in `scripts/sweep.py` (fill in `STS_RUNGS`).
  The alias sweep is `novelty_core` next to sts_p3's `novelty` (raw edit) in `results/sts/lethal_mid`.
- **Smoke:** `scripts/sts_smoke.sh` (CPU, about 1 min with existing pools) passes; 11 tests pass.

## 1. Decisions

- **Task: lethal first** (kill every enemy this turn). Survive puzzles have more padded wins and are
  easier to satisfy by accident. Add them later as a second task.
- **Character: Ironclad only** until the pipeline works end to end.
- **Reward:** 1 for any winning sequence, checked by the verifier. Padded wins (extra cards played
  before the real combo) are correct and are rewarded.
- **Canonical solution = minimal win.** A win is minimal if no single play can be dropped and still
  win. Coverage counts a minimal solution as found when a sample plays exactly its card+target
  multiset. A padded win is correct but finds no new solution. Raw-sequence and multiset coverage are
  reported too.
- **Puzzle filter for RL and eval:** at least 2 minimal solutions, at most 20% of legal sequences
  winning. The current 3–30 raw-win filter stays as an upper bound so enumeration stays exact.
- **Aliasing test for free.** Padding and reordering make many raw strings for one real solution,
  which is the gaming test PLAN.md's open questions asked for. A novelty bonus on raw strings should
  be gameable here; on minimal solutions it should not. Run both (step 5).

## 2. Data at training scale

1,500 puzzles are far too few to teach a 1M-parameter GPT what 70 cards do. The tiny tasks needed
about 2M SFT examples. Plan:

- **SFT pool: about 200k solvable lethal puzzles**, with no 3–30 or minimal filter. One random
  winning sequence per puzzle and draw gives the SFT target. Cap the solver at 5k sequences per
  puzzle for this pool. Last run: about 105 samples/s on 16 workers, 36% solvable, so this takes about
  1 hour on 32 cores. CPU only; run it under `cw-job`.
- **RL pool: about 20k puzzles**, filtered as in section 1.
- **Held-out eval: 400 puzzles**, filtered the same way. Their hand compositions (the sorted card
  list) must not appear in SFT or RL, so held-out means new card combinations, not just new HP numbers.
- **Precompute** each puzzle's full win set, minimal set and multiset set into the jsonl. Then
  `verify` is a set lookup after parsing, instead of a 0.5 ms sim replay: about 100 s saved per eval
  split. Keep sim replay as a test-time spot check on a 1% sample.
- **Simplify the pool if SFT can't learn it** (see step 3): fall back to about 25 cards and 4 monster
  types before scaling the model.

## 3. SFT bases (step 1 of training)

- **Model:** the default 3-layer, d=128 GPT. Vocab is 242, prompts about 60 tokens, completions at most
  15.
- **Gate (smoke run, about 20k SFT steps):** held-out pass@1 ≥ 0.10 and pass@64 clearly higher. If not:
  1. Try d=256, 4 layers.
  2. Then the simplified card pool.
  3. Then a curriculum: 1 enemy and ≤5 cards first.
- **Base ladder:** checkpoints at several SFT lengths, aiming for held-out pass@1 near 0.15, 0.30 and
  0.50, like the Latin ladder. Cache each base's eval with `--sft_only`.
- **Check base diversity first:** coverage of minimal solutions at n=512. If the base already covers
  nearly all of them, the task has no headroom. In that case raise the minimal-solution floor to 3+.

## 4. Smoke test before any GPU run

Run at tiny scale on CPU, end to end:
- SFT for 200 steps
- `--sft_only` eval
- RL for 10 steps with each method
- summary script

Confirm each process exits 0 and that the results JSON has the coverage fields. Then submit through
gpuq.

## 5. RL sweeps

Same RL settings as Phase 3: 400 steps, 32 prompts × 8, lr 3e-4, 3 seeds.

| Sweep | Methods | Bases | Runs |
|---|---|---|---|
| sts_p3 | GRPO, novelty, eig-grad, eig-base, unlikeliness, fake, soft Q | all 3 rungs | 63 |
| sts_p5 | 2× and 4× bonus weights; GRPO + KL to base 0.05 and 0.2 | middle rung | 36 |
| sts_alias | novelty on raw strings vs on minimal multisets | middle rung | 6 |

**Baseline = GRPO + tuned KL-to-base (standing rule, Dec 18).** Per rung: KL grid 0.01–1 × 3 seeds
(`sts_kl_<rung>`), `scripts/pick_kl.py` picks the KL with the best mean pass@k on the RL split, then every
method reruns with that KL on top (`sts_onkl_<rung>` → `results/sts/lethal_<rung>_kl`, where `grpo` = the tuned
KL runs). Driver: `scripts/sts_kl_stage.sh`. Plain-GRPO comparisons above are kept but are not the headline.

`distance()` for novelty: normalized edit distance between card+target sequences (current), plus a
minimal-multiset Jaccard variant for the aliasing sweep. Runs take about 15–60 s each on the 4090, so
all sweeps fit in one gpuq reservation of about an hour with `--parallel 6`.

## 6. Metrics and reporting

- **pass@k** for k = 1…64, held-out and RL splits.
- **Coverage** of minimal solutions (headline), multisets and raw sequences.
- **Card-sequence diversity:** distinct 1/2-grams over card names, and mean pairwise normalized edit
  distance among correct samples. Report at matched accuracy, as in the graph task.
- **Padding rate:** the share of correct samples that are not minimal. A method that games a raw
  bonus should show it rising.
- Add `sts_lethal` (and later `sts_survive`) to `results/report/build_bench.py` and the benchmarks page.

## 7. Later

- **Survive task and Silent**, once lethal works.
- **Multi-turn puzzles** with a fixed draw order. Order of plays matters more there, but enumeration
  grows fast.
- **Damage after modifiers in the prompt** (currently it shows the intent's listed damage), plus
  relics and potions.
- **Coaching transfer:** whether a policy trained here ranks real mid-combat moves sensibly through
  the sts2_ai `StateAdapter`.
