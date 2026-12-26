# Next steps: five prototype environments

`envs/proto/env.py` holds five prototypes on the `Env` interface. All are registered in `make_env` and pass
`tests/test_env_contract.py`. They are pilot quality: no tuned KL, no base ladder, no gate stage 3.
[ENV_GUIDE.md](ENV_GUIDE.md) has the general rules; this page is what is left for these five, in order.

**Short version:** take `mastermind` and `intervals` through the full gate, then use them to replace `queens_p23` and
`graph_s24000` in the core suite. Fix how `distinct` counts wrong traces before using `traces`. Resize `homotopy` and `ctxdag` before
spending GPU time on them.

## Why these five

- `queens_p23` and `graph_s24000`, half the core suite, fail the memorization gate (`results/env_check/report.md`).
- On coverage, method effects correlate 0.85–0.99 among queens, StS, Latin and graph, except graph–Latin at 0.66
  (`results/env_value.md`). One more constraint puzzle would mostly repeat them.
- Pass@64 is already near 1 on Latin and subset sum, so losing coverage there costs almost nothing.

| env | question it can answer that the others can't |
|---|---|
| `mastermind` | Does keeping diversity pay? One consistent code is secretly the right one, and all are equally likely. |
| `intervals` | How does collapse scale with the number of solutions, at fixed answer length? |
| `traces` | What do the bonuses do when the reward sees only the final answer and wrong reasoning can be rewarded? |
| `homotopy` | Does a bonus keep different strategies, or only wiggles within one? |
| `ctxdag` | Graph path-finding without the small prompt pool: every prompt carries its own graph. |

## Where they stand

Pilots: 0.6M model, 300 RL steps, 150 held-out problems × 128 samples, one RL seed (two for `mastermind` GRPO). Full tables:
`results/proto_pilots/summary.txt`. Gate = stages 1–2 of `check_env.py`, run on the pilot bases (`results/proto_pilots/gate/`).

| env | base used | pass@1, base → GRPO | coverage, base → GRPO | gate stages 1–2 |
|---|---|---|---|---|
| `mastermind` | 6,000 SFT steps | 0.60 → 0.78, 0.80 | 0.96 → 0.61, 0.64 | pass (base gap 0.020 ± 0.011) |
| `intervals` | 5,000 | 0.85 → 0.97 | 0.85 → 0.65 | pass (−0.006 ± 0.007) |
| `traces` | 4,000 | 0.72 → 0.80 | 0.96 → 0.77 | pass (−0.003 ± 0.013) |
| `homotopy` | 2,000 | 0.68 → 0.96 | 1.00 → 0.61 | pass (0.005 ± 0.007) |
| `ctxdag` | 6,000 | 0.87 → 0.92 | 1.00 → 0.93 | pass (−0.001 ± 0.008) |

What the pilots suggest, to be confirmed with more seeds:

- **`mastermind`:** GRPO lifts the one-try hit rate on the hidden code (0.07 → 0.10) but cuts the 32-try rate
  (0.75 → 0.46, 0.49). With `--kl_base 0.1` the 32-try rate is 0.67 and the 8-try rate 0.40, against 0.38 for the base.
- **`intervals`:** effective solutions / |S| after GRPO fall from 0.61 at 2–5 solutions to 0.25 above 150. The base stays at 0.86–0.93.
- **`traces`, weak base:** 86% of rewarded answers have a wrong step. GRPO takes pass@1 from 0.27 to 0.29 while fully valid
  traces stay near 0.04.

## Step 1. `mastermind` and `intervals`: full gate, then sweep

1. **Train bases.** Checkpoints are not in git. Aim for three rungs between 0.15 and 0.60 pass@1:
   ```
   python3 train.py --env mastermind --sft_steps 12000 --sft_save_at 1000,2000,4000,8000 \
       --base_ckpt checkpoints/mastermind/base.pt --sft_only --n_eval 512 --max_eval_problems 400 \
       --eval_splits heldout,rl,val --out /dev/null
   ```
   `intervals` was at 0.85 after 5,000 steps, so save earlier rungs. If even those are too strong, make it harder with `--n_vars 6` or `--V 12`.
2. **Run stage 3 of the gate** on each rung worth keeping. This is the check still missing: does GRPO's collapse survive when
   prompts rarely repeat, and does RL widen the RL-minus-unseen gap?
   ```
   python3 scripts/check_env.py --name mastermind_s4000 --out results/env_check_mastermind -- \
       --env mastermind --rl_lr 3e-4 --base_ckpt checkpoints/mastermind/base_s4000.pt
   ```
3. **Sweep.** Add the passing rungs to `TUNEDKL_BASES` in `scripts/sweep.py`, then `ONLY=<name> scripts/mem2.sh backup`
   (KL grid, pick on val, every method on that KL).
4. **Report the metric each env was built for.**
   - `mastermind`: `hid_p@8` and `hid_p@32`, next to `cons_rate`. A method wins if `hid_p@32` rises by 3 SE while `cons_rate` holds.
   - `intervals`: effective solutions / |S| in bins of |S|, per method. The question is whether a bonus changes the slope or only the
     level. `scripts/proto_summary.py` has the binning. Don't rank methods by coverage in the large bins: 512 samples can't cover
     1,000 solutions, even for a perfectly uniform model.

**Stop if** stage 3 fails, or if seven methods can't be separated in about 10 seeds. SE shrinks as 1/√n, so going from 3 seeds
to 12 only halves it: an effect at 1 SE with 3 seeds needs about 27 seeds to reach 3 SE.

## Step 2. Update the core suite

If both pass, replace `queens_p23` and `graph_s24000` in `CORE_BASES` and rerun `scripts/env_value.py`. Check the cross-family correlations first: a
new env earns its place by separating methods in few seeds, or by ranking them differently from Latin and StS. If it does
neither, leave it in the backup set.

## Step 3. `traces`: fix the metric, then test the bonuses

- **`distinct` is wrong here.** It counts every rewarded string, valid or not: the weak base scores 21 where a problem has at
  most 8 valid traces. Use `coverage`, `valid_p@1` and `bad_trace`, or change `eval_split` to count only ids in `solutions()`.
- **Then ask whether bonuses pay for junk.** On the weak base, novelty raised `distinct` over GRPO (18.5 vs 13.4), and also valid
  coverage (0.31 vs 0.23), so the pilot doesn't settle it. Compare against `--reward trace`, which rewards only valid traces.
  The difference between the two reward modes is the cost of an answer-only check.
- **Lucky answers aren't 1 in 10.** Products mod 10 favor even digits and 0. A prime (`--mod 11`) removes most of that skew; it needs a new base.

## Step 4. Resize `homotopy` and `ctxdag`

These counts come from the generators alone; no model has been trained at the new sizes.

| env | now: solutions per prompt, p10/50/90 | try | gives |
|---|---|---|---|
| `homotopy` | 2 / 2 / 3 | `--G 8 --K 5 --min_sols 4 --max_paths 800` | 4 / 4 / 6 |
| `ctxdag` | 2 / 3 / 5 | `--width 4 --edges 28 --n_ids 20 --max_sols 64` | 7 / 15 / 22 |

- **`homotopy`:** then run novelty with `--distance path` and `--distance class`. Only `class` was piloted (coverage 0.95 vs 0.61 for GRPO, pass@1 0.94
  vs 0.96). The question is whether the path version buys `path_per_class` instead of `coverage`.
- **`ctxdag`:** test SFT first; the prompt doubles to 59 tokens. Drop it if GRPO still loses under 0.10 coverage. The current size lost 0.06.

## Step 5. Not built yet

- **Easy vs general strategy:** one strategy solves most prompts, a rarer one solves all of them. Does collapse on the easy prompts
  hurt the hard ones? `homotopy --skew` (SFT over-samples one class) is a starting point, written but never run.
- **Countdown:** a transfer check on a real LLM, not another toy, since progsyn already covers respelled answers. Do it once one
  method has won on the updated core suite.

## Traps

- **Changing `--reward` on a cached base.** The base eval is cached per checkpoint, and the cache name leaves out env flags. In the `mm_hid_*`
  pilots the `base` pass@k is therefore the *consistent*-reward one. Copy the checkpoint under a new name for each reward mode.
- **`mastermind --reward hidden`** breaks the contract on purpose: `solutions()` still lists every consistent code, but only one is
  rewarded. Ignore `coverage` and `distinct` there; read `cons_cov` and `hid_p@k`.
- **SE in `proto_summary.py`** is over problems, for one RL seed. It says nothing about seed-to-seed noise.
- **`traces` exact pass@1** covers valid traces only, so it sits below sampled pass@1.

## Rerunning the pilots

`scripts/proto_pilots.sh` retrains the bases and repeats every run (about 50 minutes on 2 CPU cores), then
`python3 scripts/proto_summary.py` prints the tables.
