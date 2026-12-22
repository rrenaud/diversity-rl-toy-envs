# Knowledge distillation on progsyn: plan and trade-offs

A parallel workstream to the diversity-RL work. Two goals, weighted equally:
1. **Understand the trade-offs of knowledge distillation (KD)**: what a student actually gains from a teacher's
   distribution, and what it pays for it. Each experiment below isolates one trade-off.
2. **Practical answers for this repo**: how to get strong small progsyn bases, and whether distilled bases
   behave differently under RL (collapse, diversity).

Progsyn is unusually good for (1): every solution set is enumerated, so we can compute the *exact* uniform
distribution over correct programs and functions, the exact probability any model puts on them, and an
**oracle teacher** whose next-token distribution is exactly "uniform over the programs that satisfy this spec".
Most KD papers can't separate "soft labels help" from "this teacher knows something"; here we can.

## What we already know (first run, 1 seed, results/progsyn/distill/REPORT.md)

Teacher `big_s96000` (d256/L6, 4.75M params, held-out pass@1 0.461). Student d128/L3 (0.6M). Held-out pass@1 at
64k steps: ground-truth SFT 0.232 (plateau from ~48k), token-KD on teacher samples 0.237, token-KD on ground-truth
sequences 0.258, sequence-KD (plain CE on teacher samples) 0.213. Token-KD is ~1.5× faster early (16k ≈ SFT's 24k).
Diversity survives in every student (semantic coverage 0.70–0.75, pass@512 ≈ 1). The teacher is only ~44% correct
on specs it never trained on, so its samples are noisy targets. The student's ceiling looks like capacity.
Single-seed differences under ~0.03 are noise.

## The trade-off axes (primer, in progsyn terms)

**1. Hard labels vs soft labels (and why soft labels are partly just variance reduction).** Ground-truth SFT
samples one uniformly random correct program per spec and does cross-entropy on it. Its expected gradient is
exactly the gradient of forward KL(oracle ‖ student) at the token level, where the oracle is uniform over correct
programs. Token-level KD against the oracle optimizes the *same objective* with no sampling noise. So part of any
"KD helps" result is variance reduction, not knowledge. A real teacher adds two more things: its own
(non-uniform) preferences over programs, and soft probability on *wrong* tokens ("dark knowledge": which
mistakes are near-misses). **Experiment A** separates these.

**2. Forward vs reverse KL (mode-covering vs mode-seeking).** Forward KL(teacher ‖ student), the classic KD
loss, penalizes the student for missing anything the teacher does: the student spreads mass, keeping diversity
but wasting probability on teacher modes it can't represent. Reverse KL(student ‖ teacher) penalizes the
student for putting mass where the teacher doesn't: it concentrates on a few teacher modes, raising pass@1 and
lowering coverage. Generalized JSD with β interpolates. With a small student and a many-solution task, this is
precisely the pass@1-vs-diversity trade-off this repo studies, and progsyn measures both sides exactly.
**Experiment B.**

**3. Off-policy vs on-policy sequences (exposure bias).** Off-policy KD trains on teacher (or ground-truth)
prefixes, but at test time the student conditions on its own prefixes. On-policy KD (GKD, MiniLLM-style) has the
student sample and the teacher score each position of the student's samples, so the student learns to recover
from its own typical prefixes. Costs: student sampling every step, and the targets drift as the student changes.
Reverse KL is naturally on-policy. **Experiment B.**

**4. Teacher temperature and sharpness.** Softening the teacher (T > 1) exposes more of its ranking over
non-argmax tokens (more dark knowledge, more uniform targets); T < 1 sharpens toward its modes. Standard KD
rescales the loss by T². The teacher here is already less uniform over solutions than ground truth
(KL(U‖P) 1.89 vs ~0 for the oracle), so temperature directly trades accuracy of the targets against
diversity. **Experiment C.**

**5. Teacher quality vs teacher–student gap.** A stronger teacher isn't always a better teacher: a teacher far
beyond the student's capacity produces targets the student can't fit. Mid-strength teachers, or a "teacher
assistant" chain (big → medium → small), can transfer more. We have a ladder of big checkpoints (s8000 / s24000 /
s64000 / s96000) and can train intermediate sizes. **Experiment D.**

**6. Correctness filtering (KD meets rejection sampling).** Sequence-level KD on teacher samples copies the
teacher's errors (~56% wrong on unseen specs). Keeping only verified-correct samples (rejection-sampling
fine-tuning / STaR-style) fixes correctness but biases targets toward the teacher's favorite *correct*
programs, so the distribution over solutions narrows. Token-KD can be restricted to correct sequences too.
**Experiment C.**

**7. Prompt distribution (unlabeled data).** KD needs only prompts, not labels: the teacher labels anything.
Adding prompts outside the labeled pool helped a little (+0.01–0.03). But on prompts it didn't train on, the
teacher is mostly wrong, so more prompts also means noisier targets. **Experiment E.**

**8. Student capacity.** If the student can't represent the teacher's function, no loss fixes it. Sweeping
student size shows where KD's advantage appears or vanishes. Self-distillation (student = teacher size,
"born-again" networks) is the limit case: any gain there is regularization, not compression. **Experiment F.**

**9. What happens downstream under RL.** A distilled base has a different starting distribution (more or less
uniform over solutions, more or less sharp). Does it collapse less under GRPO? And distilling *from an
RL-trained teacher*, which is how many small reasoning models are made, may transfer the teacher's collapse.
**Experiment G**, which links this workstream back to the main project.

## Metrics (all exact, held-out, via train.py's --sft_only eval)

held-out pass@1 / @64 / @512; semantic coverage, KL(U‖P) and spell/func (diversity over functions and over
spellings); gen_p@512 (did it find the hidden target function); syn_kl. Plus two KD-specific diagnostics to add:
- **Exact distance to the oracle**: KL(oracle ‖ student) over satisfying programs on held-out specs (the
  objective ground-truth SFT optimizes in expectation), and KL(teacher ‖ student) on the same specs (fit to the
  teacher). Both are cheap with the exact solution sets.
- **Training-signal accounting**: student steps, teacher forward passes, student samples per step; report
  results at equal steps *and* at equal wall-clock GPU time (on-policy and teacher sampling cost extra).

Seeds: every headline comparison gets 3 seeds (single-seed noise is ±0.02). Report mean ± SE over seeds.

## Experiments

Student d128/L3, 64k steps, saves at 8k/16k/32k/64k, unless stated. Baseline is ground-truth SFT on the same
prompt pool (`--sft_pool all`), 3 seeds. Teacher `big_s96000` unless stated.

**A. Soft vs hard labels; oracle vs teacher.** (axis 1)
- A1 ground-truth SFT (hard labels, uniform over correct programs), A2 oracle token-KD (exact uniform
  next-token targets over the satisfying programs with that prefix), A3 oracle token-KD with targets uniform
  over *functions*, then programs (the `--sft_dist function` analog), A4 teacher token-KD on ground-truth
  sequences (exists: `tokkd_gt`), A5 teacher token-KD on teacher samples (exists: `tokkd`).
- Readout: A2 − A1 = pure variance reduction; A4 − A2 = what the teacher knows beyond the uniform target
  (its preferences plus dark knowledge on wrong tokens). Predict A2 ≥ A1, and A4 vs A2 is the interesting sign.
- New code: oracle next-token targets. For a spec, the satisfying programs form a trie; the target at each
  prefix is the normalized count of satisfying programs per next token (EOS when the program is complete).
  Precompute per spec (≤ 3,000 programs each). 5 conditions × 3 seeds = 15 runs.

**B. Divergence and on-policy.** (axes 2, 3)
- B1 forward KL off-policy (= A4/A5), B2 reverse KL on-policy (student samples, teacher log-probs, per-token
  reverse KL), B3 generalized JSD β ∈ {0.1, 0.5, 0.9} on-policy, B4 forward KL on-policy (student samples,
  teacher targets: GKD with λ=1).
- Readout: pass@1 vs semantic coverage / KL(U‖P) frontier; predict reverse KL = higher pass@1, lower coverage.
- New code: on-policy loop (student.sample per step), the divergences. ~6 conditions × 3 seeds = 18 runs.

**C. Temperature and filtering.** (axes 4, 6)
- C1 token-KD at T ∈ {0.5, 1, 2, 4} (T² scaling), C2 sequence-KD on teacher samples at T ∈ {0.7, 1, 1.5},
  C3 sequence-KD on verifier-filtered teacher samples (keep correct only; resample until a correct one or fall
  back to a ground-truth sample), C4 token-KD restricted to verified-correct teacher samples.
- Readout: C3 vs A1 is "teacher-preferred correct programs vs uniform correct programs" at equal correctness:
  the diversity cost of rejection sampling. ~10 conditions × 3 seeds = 30 runs.

**D. Teacher strength and the gap.** (axis 5)
- Teachers p15_4.8m / s24000 / s64000 / s96000 (pass@1 0.146 / 0.320 / 0.457 / 0.461), token-KD on
  ground-truth sequences. Plus a teacher-assistant chain: train a d192/L4 student from s96000, then use it as
  teacher for d128/L3.
- Readout: student pass@1 vs teacher pass@1; does the curve saturate or turn over? ~5 conditions × 3 seeds.

**E. Prompt distribution.** (axis 7)
- Pools: SFT pool (8,826), + RL specs (9,900; exists as `all+rl`), and the narrow 2,147-spec SFT split (where
  ground truth plateaus at 0.12: does KD on narrow prompts beat ground truth on narrow prompts?). Token-KD and
  sequence-KD. Held-out and val specs are never used as prompts.
- Readout: is the "wide pool" gain about labels or about prompt coverage? ~6 conditions × 3 seeds.

**F. Student capacity.** (axis 8)
- Students d64/L2, d128/L3, d128/L4, d192/L4, d256/L6 (self-distillation), each with ground-truth SFT vs
  best KD variant from A–C. 2 × 5 × 2 seeds = 20 runs (the larger students are slower).
- Readout: KD gain vs student size; self-distillation gain = regularization effect.

**G. Downstream RL.** (axis 9; needs the main pipeline)
- G1: take the best KD student and its ground-truth-SFT twin at matched held-out pass@1 (pick save steps so
  pass@1 matches), run `kl_` grid → `pick_kl.py --split val` → GRPO + tuned KL + 2–3 bonuses, 3 seeds. Does
  the KD base collapse less (semantic coverage, gen pass@512 after RL)?
- G2: distill from an RL-trained teacher (save a GRPO model from p32_4.8m with `--save_model`) into d128/L3;
  compare to distilling from its SFT parent. Does the student inherit the collapse (coverage, KL(U‖P))?
- Uses the main project's sweep machinery; coordinate GPU time with the memorization work.

Budget: a 64k-step small student takes ~5 min alone on the 4090 (~30 min for 6 in parallel, measured). A–F is
~120 runs, about 6–8 GPU-hours if run 6 at a time; do A and B first, then decide.

## Order and decision points

1. **A** (smallest, most informative about the basics). If A2 ≈ A4, the teacher adds nothing beyond a clean
   target and the rest of the plan should lean on the oracle.
2. **B** (the trade-off most relevant to this repo).
3. **C**, **D**, **E** in any order, informed by A and B.
4. **F** once the best KD recipe is known.
5. **G** last; it feeds the main project.

Write-up per phase: a short section in `results/progsyn/distill/REPORT.md` with the table, a plot of pass@1 vs
semantic coverage per condition (the trade-off frontier), and 2–3 plain-language conclusions tied to the
axis it tests.

## Running it as a separate T3 thread

- **Checkout:** a separate git worktree on a branch off `progsyn-port` once that branch is committed (the env,
  bases, eval and `scripts/progsyn_distill.py` live there). Don't edit the memorization files
  (`scripts/progsyn_mem*`, `results/progsyn_mem/`, `PLAN_memorization.md`) or shared core files without
  coordinating; extend `scripts/progsyn_distill.py` and put outputs under `checkpoints/progsyn/distill/`,
  `results/progsyn/distill/`.
- **GPU:** every workload through gpuq (`--experiment progsyn-distill`), after a tiny end-to-end smoke test;
  the 4090 is a shared FIFO queue with the main thread's jobs. Keep total memory under ~20 GB (d256/L6 runs peak
  ~6 GB each). Watch actively; watchers must detect stalls. Times in Pacific.
- **Checkpoints:** teacher `checkpoints/progsyn/big_s96000.pt`; ladder teachers `big_s{8000,24000,64000}.pt` (bases `progsyn_p15_4.8m` / `p32_4.8m` / `p46_4.8m`);
  first-run students in `checkpoints/progsyn/distill/`.

## Reading

- Hinton, Vinyals, Dean 2015, *Distilling the Knowledge in a Neural Network* (soft targets, temperature).
- Kim & Rush 2016, *Sequence-Level Knowledge Distillation* (sequence-level KD for seq2seq).
- Furlanello et al. 2018, *Born-Again Neural Networks* (self-distillation).
- Mirzadeh et al. 2020, *Improved Knowledge Distillation via Teacher Assistant* (teacher–student gap).
- Agarwal et al. 2024, *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD).
- Gu et al. 2024, *MiniLLM: Knowledge Distillation of Large Language Models* (reverse KL).

## Experiment G results (2026-12-21, gpuq run-20261221T211505Z-b4b51b3d05, 3 RL seeds, held-out)

Data: `results/progsyn_g/REPORT_data.md` (`scripts/progsyn_g_report.py`); pipeline `scripts/progsyn_g.sh`.

- **G2, collapse transfers and persists.** GRPO teacher (from progsyn_p32_4.8m, seed 0): sem coverage 0.333 vs
  its SFT parent's 0.776. Its token-KD / seq-KD students start at 0.409 / 0.442 coverage (SFT-parent students
  0.733 / 0.727) with higher pass@1 (0.347 vs 0.208 / 0.185). After their own RL the whole KL frontier is lower:
  GRPO + tuned KL (0.2 / 0.1) gives 0.360 / 0.344 coverage vs 0.460 / 0.463, and pass@1 ends *lower*
  (0.375 / 0.405 vs 0.410 / 0.418). Bonuses add less (unlikeliness +0.024 / +0.028 vs +0.070 / +0.047).
- **Memorization leaks through distillation on disjoint prompts:** before any RL the GRPO-teacher students are
  0.076 / 0.060 better on RL-split specs than held-out (SFT-parent students −0.012 / −0.019). One teacher seed.
- **G1, small edge for the KD base.** Matched base pass@1 (0.232 GT vs 0.237 token-KD). Plain GRPO: coverage
  0.361 vs 0.374, KL(U‖P) 6.6 vs 5.8. After tuned KL 0.427 vs 0.474, but mostly from the KL pick (0.02 vs
  0.03); at matched KL the KD base is +0.006 to +0.016 coverage with slightly higher pass@1. Bonuses add less
  on the KD base (+0.051 vs +0.078) at more pass@1 cost. Method ranking unchanged on all six bases.
