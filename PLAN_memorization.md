# Memorization due diligence

## The problem

RL trains on a fixed pool of prompts (the RL split). With 400 steps × 32 prompts, a small pool is revisited
many times, and a tiny model can memorize one correct answer per prompt. Then RL-split pass@1 climbs far above
held-out pass@1 (base models score the same on both, since neither split was trained on):

| base | RL pool | draws per prompt | GRPO pass@1 held-out / RL split | gap |
|---|---|---|---|---|
| progsyn (orig, d128) | 1,074 | ~12 | 0.165 / 0.467 | +0.30 |
| progsyn p15_4.8m / s24000 / s64000 | 1,074 | ~12 | 0.361 / 0.740, 0.542 / 0.887, 0.637 / 0.906 | +0.38 / +0.35 / +0.27 |
| queens_p23 (core) | 1,432 | ~9 | 0.351 / 0.628 | +0.28 |
| graph_s24000 (core) | 576 | ~22 | 0.604 / 0.778 | +0.17 |
| latin_p60 (core) | 20,000 | ~0.6 | 0.710 / 0.740 | +0.03 |
| sts_mid (core) | large | — | 0.578 / 0.565 | −0.01 |

Finite, revisited prompt pools are realistic (real RLVR sets are ~10k–100k problems, trained for several
epochs, evaluated on held-out benchmarks), so the pool itself is not the defect. Three things are:

1. **KL selection reads the training split.** `scripts/pick_kl.py` picks the KL on the RL split, where pass@1
   mostly measures memorization. A KL that slows memorization looks expensive there and cheap held-out
   (orig progsyn, KL 0.05: −9.7 pass@1 points on the RL split, −1.9 held-out). Tuned KLs are probably too small,
   and queens / graph tuning to KL 0 may be this effect.
2. **Memorizing is unrealistically cheap relative to the general skill.** Prompts are 7–50 tokens, answers
   short, and the general skill is hard for a 0.6–5M model (progsyn d128 plateaus at ~12%). So "collapse"
   in our envs can partly be convergence onto one memorized answer per prompt, a narrower mechanism than
   LLM mode collapse. A bonus that mainly slows memorization could look better here than at scale.
3. **The confound is invisible.** No table reports the gap, so readers can't tell memorization-driven
   results from generalizing ones.

Held-out numbers (what every results table reports) are unaffected by (1) and (3) directly; the risk is that
method rankings and tuned baselines are partly artifacts of (2).

## Phase 1: progsyn (do now)

Everything below is on the progsyn bases (orig `p08_0.6m` + ladder `p15_4.8m/24000/64000`), on GPU via gpuq,
about 15–40 GPU-minutes in total.

### 1a. Validation split and memorization-gap reporting
- Progsyn's held-out split has 1,074 specs but eval uses the first 400. Define `val` = held-out[400:]
  (674 specs, never evaluated, never trained on). Env change: a `val` split; held-out = first 400 only
  (identical problems to today).
- Add `val` to `--eval_splits` for progsyn sweeps (`heldout,rl,val`). Cost: one more 512-sample eval per run.
- `summarize_sweep.py`: add a `gap` column (RL-split − held-out pass@1) and, per method, Δgap vs the reference.

### 1b. Re-pick the tuned KL on `val`
- Re-run the four KL grids (plain GRPO + 8 KLs × 3 seeds per base; ~110 runs, minutes on GPU) with `val` in
  the eval. `pick_kl.py --split val`. Record both picks in `tuned_kl.json` (keep the RL-split pick for comparison).
- If any pick changes: re-run that base's `onkl_*` sweeps on the new KL (old dirs move to `*_kl_stale_kl<v>`
  as `pick_kl.py` already does), regenerate the tables.
- Decision rule for the repo: the val pick becomes the standing baseline if it differs; note the change in
  the memory "Baseline = GRPO + tuned KL" and README.

### 1c. Pool-size robustness check
- Knob: env option `rl_pool` (default 1,074 = today). Larger pools add specs from the 8,826 valid specs outside
  the RL and held-out splits (so never val or held-out). For the ladder bases those specs were also SFT specs (`--sft_pool all`); that overlap is
  realistic (RL on prompts seen in SFT) and is stated in the results. Also report it as draws per prompt.
- Grid: pool ∈ {1,074 (today), 4,000, 8,000 (~1.6 draws per prompt)} × {GRPO, GRPO+val-tuned KL, unlikeliness,
  syntactic novelty, semantic novelty, LOO-Eigen base} × 3 seeds, on `p32_4.8m` (the rung where bonuses
  mattered most) and the orig base. KL re-tuned per pool size on `val` (the right KL may shrink as
  memorization pressure drops).
- Also one matched-exposure arm: pool 1,074 but 100 steps (~3 draws per prompt), to separate "fewer repeats"
  from "more distinct prompts".

### 1d. Per-prompt memorization diagnostics (cheap, from existing outputs)
- RL-split pass@1 vs number of times the prompt was drawn during RL (log the draw counts in `train.py` RL loop
  for progsyn runs; `rl_curve` already exists).
- On the RL split: diversity of the memorized answers. If a method's semantic-coverage gain is concentrated on
  RL prompts and vanishes held-out, it is anti-memorization, not anti-collapse.

### Success criteria / what we'd conclude
- **Ranking robust:** the order of methods on held-out semantic coverage and gen pass@512 (on val-tuned KL) is
  the same at pool 1,074 and 8,000 (up to SE). Then the progsyn conclusions stand as written.
- **Ranking not robust:** report results at the largest pool as the headline, keep 1,074 as the
  "memorization-heavy" regime, and flag which methods' gains are memorization-driven.
- Either way: the gap column and val-tuned KL become standard for progsyn.

## Phase 2: broader fixes (other envs; plan only, after Phase 1)

| env | RL pool | spare held-out for val | options |
|---|---|---|---|
| graph_paths (weak setup) | 576 pairs | 177 (held-out 577, eval uses 400) | val = held-out[400:]; pool can't grow without a bigger graph: try `--n_nodes` up or `--min_dist 3` for more pairs; else fewer steps per prompt |
| queens (10-queens) | 1,432 (prompt space exhausted) | 624 (held-out 1,024) | val = held-out[400:]; pool can't grow; matched-exposure arm only. Consider n=11/12 queens for a bigger space |
| latin / subset / sat | 20,000 | 624 | val split only; already low repeats (control env) |
| sts_puzzles | large | check | val split only; gap already ~0 (control env) |

Steps, in order: (1) `val` split + `gap` column everywhere (code shared with Phase 1); (2) re-pick tuned KL on
val for every TUNEDKL base and re-run `onkl_*` where it changes; (3) matched-exposure arms on graph and queens;
(4) cross-env table: method Δ on held-out vs log(draws per prompt), to see whether any method's advantage
tracks memorization pressure. Latin and StS are the low-memorization controls.

## Out of scope
- Changing what "held-out" means or the held-out problems themselves (all existing held-out numbers stay comparable).
- Bigger models for the other envs (that's a separate base-ladder question).

## Phase 1 results (progsyn, 2026-12-20; 3 seeds; data: results/progsyn_mem/REPORT_data.md)

Run: `scripts/progsyn_mem.sh` (gpuq run-20261221T043745Z-51b8cef330, ~80 min, all runs exit 0). Tables:
`python3 scripts/progsyn_mem_report.py`.

1. **The val split changes the tuned KL in 4 of 8 cells, always upward** (orig base pool 1,074: 0.05 on val vs
   0.01 by the RL-split rule; p32_4.8m: 0.02 vs 0.01; p32_4.8m pool 8,000: 0.03 vs 0). The RL-split rule
   is also unstable: rerunning the same grid moved its orig-base pick from 0.03 to 0.01. Val pass@1 tracks
   held-out closely (within ~0.02) in every cell, so val is a sound proxy. **Adopted: progsyn's tuned KL is
   picked on val** (`pick_kl.py --split val`); `results/progsyn_mem/<base>/p1074_kl` supersedes
   `results/progsyn/<base>_kl` as the reference.
2. **The pool knob works, and memorization drives part of held-out collapse.** Larger pools shrink the gap
   (p32_4.8m GRPO: +0.345 / +0.207 / +0.131 at pools 1,074 / 4,000 / 8,000; orig: +0.314 / +0.060 / +0.026)
   at unchanged held-out pass@1 (0.542 / 0.544 / 0.544), and held-out semantic coverage after RL rises
   (GRPO 0.332 → 0.394 → 0.407; GRPO + KL 0.447 → 0.473 → 0.502). Fewer repeats per prompt = less collapse
   at equal accuracy. Per-prompt: on the orig base, RL-split pass@1 climbs with draw count (0.35 at ≤7 draws
   → 0.61 at 16+); the big bases are near saturation everywhere.
3. **Method conclusions survive.** On p32_4.8m the ranking on held-out semantic coverage over GRPO + val-KL
   holds at all three pool sizes: unlikeliness first (+0.100 / +0.126 / +0.124), LOO-Eigen and syntactic
   novelty next (+0.08–0.11), semantic novelty last of the four (+0.079 / +0.091 / +0.089). Effects do not
   shrink as memorization pressure drops, and each method's gain on the RL split is about the same as
   held-out (section 4 of the data), so the bonuses are anti-collapse, not anti-memorization. The pass@1 cost
   is real and slightly larger at pool 4,000 (−0.03 to −0.046). Semantic novelty still lowers spellings per
   function at every pool size; the others raise it.
4. **Matched exposure (100 steps)** collapses less to begin with (p32_4.8m GRPO held-out coverage 0.465 vs
   0.332) and the bonuses add less on top (+0.04–0.08), same order.
5. **The original small base is too noisy to rank methods.** Its bonus effects are +0.00–0.03 with SEs of
   0.005–0.017 and the order shuffles across pools; only "small, mostly positive" is supported there.

Decision (per the rule above): ranking robust, so the progsyn conclusions stand. Standard from now on for
progsyn: val-tuned KL, the gap column, and pool size reported. Open: whether to make a larger RL pool the
default (it gives the less memorization-driven regime at the same held-out pass@1); Phase 2 for other envs.
