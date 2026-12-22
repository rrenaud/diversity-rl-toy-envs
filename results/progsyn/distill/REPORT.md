# Distilling the big progsyn model into d128/L3: does it beat the SFT plateau?

Side experiment, 2026-12-20. Single seed (0), single RTX 4090. All numbers are held-out (400 specs, n=512 samples
per spec) from train.py's own `--sft_only` cached eval (`<ckpt>.eval_n512_m400_heldout+rl.json`), so they are
directly comparable with the existing ladder / probe / big checkpoints.

## Setup

- **Teacher**: `checkpoints/progsyn/big_s96000.pt` (d256/L6, GT SFT on `sft_pool all`, 96k steps, held-out p@1 0.461).
- **Student**: d128/L3 (0.60M params) in every condition, fresh init from `seed_all(0)` exactly as train.py does,
  AdamW lr 1e-3 (constant) wd 0.01, batch 128, 64k steps, saves at 8k/16k/24k/32k/48k/64k.
- **Conditions** (all prompts from the `sft_pool all` specs: 8,826 specs, none in RL or held-out, unless noted):
  - **A: GT SFT** — `scripts/progsyn_ladder.sh` (i.e. train.py `sft()`): CE on a uniformly random satisfying program.
    Same seed as `probe_pool`; its 8k/16k/24k evals reproduce probe_pool's numbers exactly.
  - **tokKD (teacher samples)** — fresh `teacher.sample` at T=1 per batch, student minimizes per-position
    KL(teacher ‖ student) on the teacher-forced sample (EOS included, PAD tail masked).
  - **seqKD (teacher samples)** — plain CE on fresh T=1 teacher samples, incorrect ones included.
  - **tokKD on GT seqs** — per-position KL(teacher ‖ student) teacher-forced on the same ground-truth sequences A trains on
    (the "forward KL on ground-truth sequences" option, run as a training condition).
  - **seqKD / tokKD, pool all+RL** — same, prompts also drawn from the 1,074 RL-split specs (9,900 total; asserted disjoint
    from held-out). Teacher labels need no ground truth: the "unlabeled prompts" angle. **Not data-comparable to A.**
- **Code** (new files only):
  - `scripts/progsyn_distill.py` — distillation trainer; writes train.py-format checkpoints
    (`model, model_cfg, env, env_cfg={'sft_pool':'all'}, seed, sft_steps` + a `distill` metadata key).
  - `scripts/progsyn_distill.sh` — gpuq payload: the 6 trainings in parallel, each followed by
    `train.py --env progsyn --sft_pool all --n_eval 512 --max_eval_problems 400 --base_ckpt <ckpt> --sft_only`.
  - `scripts/progsyn_distill_table.py` — builds `table.md` / `summary.json` from the cached evals.
- **Commands**:
  ```
  # smoke (run-20261221T040329Z-1f5a89a348): 300 steps, n16/m20, all stages exit 0; smoke ckpts deleted
  gpuq submit --experiment progsyn-distill ... -- /usr/bin/env STEPS=300 SAVE=100,200 N_EVAL=16 MAX_PROBS=20 \
      DIR=checkpoints/progsyn/distill/smoke TAG=distill_smoke /bin/bash scripts/progsyn_distill.sh
  # real (run-20261221T040457Z-a0e7a5ee93): 20:04:57–20:36:54 PST, exit 0
  gpuq submit --experiment progsyn-distill ... -- /usr/bin/env STEPS=64000 SAVE=8000,16000,24000,32000,48000 \
      /bin/bash scripts/progsyn_distill.sh
  ~/envs/pytorch/bin/python scripts/progsyn_distill_table.py > results/progsyn/distill/table.md
  ```
- Checkpoints: `checkpoints/progsyn/distill/{distill_gt,seqkd,tokkd,tokkdgt,seqkd_rl,tokkd_rl}_s<N>.pt`;
  logs: `logs/distill_*.log`.

## Results (held-out, n=512, 400 specs)

Columns: pass@1/64/512; sem cov = fraction of satisfying functions hit in 512 samples; KL(U‖P) = KL(uniform over
satisfying functions ‖ model renormalized on them) (lower = more uniform); eff sols = exp entropy over functions;
gen_p@512 = pass@512 of computing the hidden target everywhere; syn_cov / spell/func / syn_kl = syntactic (program-level) analogues.

| condition | step | p@1 | p@64 | p@512 | sem cov | KL(U‖P) | eff sols | gen_p@512 | syn_cov | spell/func | syn_kl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **teacher** d256/L6, pool all | 96k | **0.461** | 0.974 | 0.995 | 0.782 | 1.890 | 2.61 | 0.797 | 0.493 | 11.72 | 3.702 |
| ref: d128/L3 GT, pool split (ladder) | 24k | 0.119 | 0.736 | 0.902 | 0.473 | 2.317 | 2.42 | 0.492 | 0.180 | 6.64 | 4.803 |
| ref: d128/L3 GT, pool split (ladder) | 48k | 0.124 | 0.739 | 0.900 | 0.481 | 2.447 | 2.31 | 0.477 | 0.189 | 6.81 | 5.073 |
| ref: d128/L3 GT, pool split (ladder) | 64k | 0.133 | 0.733 | 0.887 | 0.459 | 2.796 | 2.25 | 0.455 | 0.184 | 7.07 | 6.024 |
| **A: GT SFT**, pool all | 8k | 0.119 | 0.918 | 0.990 | 0.710 | 1.256 | 3.04 | 0.733 | 0.288 | 6.36 | 1.495 |
| | 16k | 0.169 | 0.934 | 0.995 | 0.715 | 1.491 | 2.80 | 0.718 | 0.331 | 7.56 | 1.877 |
| | 24k | 0.189 | 0.935 | 0.990 | 0.724 | 1.503 | 2.72 | 0.730 | 0.337 | 7.96 | 2.339 |
| | 32k | 0.213 | 0.948 | 0.990 | 0.744 | 1.528 | 2.79 | 0.750 | 0.355 | 7.72 | 2.668 |
| | 48k | 0.234 | 0.943 | 0.990 | 0.724 | 1.673 | 2.67 | 0.735 | 0.357 | 8.40 | 3.116 |
| | 64k | 0.232 | 0.943 | 0.993 | 0.727 | 1.660 | 2.68 | 0.715 | 0.361 | 8.27 | 3.195 |
| **tokKD** (teacher samples), pool all | 8k | 0.140 | 0.931 | 0.995 | 0.715 | 1.333 | 2.94 | 0.748 | 0.297 | 6.16 | 1.794 |
| | 16k | 0.193 | 0.927 | 0.998 | 0.720 | 1.603 | 2.71 | 0.740 | 0.315 | 7.33 | 2.293 |
| | 24k | 0.201 | 0.929 | 0.993 | 0.707 | 1.601 | 2.66 | 0.730 | 0.320 | 7.56 | 2.680 |
| | 32k | 0.213 | 0.938 | 0.995 | 0.718 | 1.632 | 2.69 | 0.755 | 0.339 | 7.77 | 3.028 |
| | 48k | 0.221 | 0.927 | 0.983 | 0.717 | 1.583 | 2.71 | 0.760 | 0.337 | 7.48 | 3.203 |
| | 64k | 0.237 | 0.927 | 0.983 | 0.697 | 1.683 | 2.63 | 0.728 | 0.343 | 7.81 | 3.325 |
| **seqKD** (teacher samples), pool all | 8k | 0.108 | 0.923 | 0.988 | 0.744 | 1.087 | 3.18 | 0.752 | 0.282 | 5.47 | 1.548 |
| | 16k | 0.165 | 0.944 | 1.000 | 0.752 | 1.324 | 2.90 | 0.760 | 0.320 | 6.59 | 1.857 |
| | 24k | 0.179 | 0.932 | 0.995 | 0.742 | 1.454 | 2.87 | 0.725 | 0.320 | 6.77 | 2.198 |
| | 32k | 0.190 | 0.934 | 0.993 | 0.724 | 1.464 | 2.82 | 0.755 | 0.318 | 7.24 | 2.415 |
| | 48k | 0.214 | 0.932 | 0.990 | 0.734 | 1.520 | 2.67 | 0.748 | 0.341 | 7.58 | 2.612 |
| | 64k | 0.213 | 0.940 | 0.993 | 0.748 | 1.480 | 2.77 | 0.770 | 0.344 | 7.27 | 2.726 |
| **tokKD on GT seqs**, pool all | 8k | 0.144 | 0.927 | 0.995 | 0.727 | 1.306 | 2.90 | 0.723 | 0.308 | 6.49 | 1.756 |
| | 16k | 0.199 | 0.935 | 0.990 | 0.724 | 1.470 | 2.79 | 0.757 | 0.328 | 7.47 | 2.344 |
| | 24k | 0.214 | 0.930 | 0.985 | 0.717 | 1.608 | 2.70 | 0.733 | 0.334 | 8.11 | 2.718 |
| | 32k | 0.220 | 0.924 | 0.990 | 0.707 | 1.652 | 2.67 | 0.725 | 0.328 | 7.76 | 3.154 |
| | 48k | 0.236 | 0.934 | 0.980 | 0.700 | 1.731 | 2.63 | 0.730 | 0.341 | 8.40 | 3.276 |
| | 64k | 0.258 | 0.939 | 0.978 | 0.717 | 1.725 | 2.66 | 0.735 | 0.348 | 8.53 | 3.590 |
| seqKD, pool all+RL (unlabeled; not data-comparable) | 8k | 0.115 | 0.920 | 0.995 | 0.735 | 1.132 | 3.06 | 0.735 | 0.289 | 5.93 | 1.457 |
| | 16k | 0.174 | 0.950 | 1.000 | 0.760 | 1.267 | 3.02 | 0.775 | 0.339 | 7.07 | 1.726 |
| | 24k | 0.206 | 0.947 | 1.000 | 0.761 | 1.408 | 2.82 | 0.770 | 0.356 | 8.39 | 1.944 |
| | 32k | 0.213 | 0.949 | 0.993 | 0.762 | 1.408 | 2.88 | 0.782 | 0.359 | 7.97 | 2.242 |
| | 48k | 0.224 | 0.951 | 0.993 | 0.763 | 1.432 | 2.79 | 0.770 | 0.375 | 8.89 | 2.232 |
| | 64k | 0.243 | 0.942 | 0.988 | 0.737 | 1.519 | 2.75 | 0.765 | 0.364 | 8.57 | 2.525 |
| tokKD, pool all+RL (unlabeled; not data-comparable) | 8k | 0.139 | 0.921 | 0.988 | 0.719 | 1.291 | 2.99 | 0.730 | 0.299 | 6.59 | 1.682 |
| | 16k | 0.188 | 0.929 | 0.993 | 0.735 | 1.433 | 2.81 | 0.762 | 0.331 | 7.49 | 2.200 |
| | 24k | 0.219 | 0.933 | 0.985 | 0.716 | 1.537 | 2.69 | 0.730 | 0.332 | 7.85 | 2.635 |
| | 32k | 0.227 | 0.945 | 0.995 | 0.732 | 1.551 | 2.76 | 0.767 | 0.353 | 7.86 | 2.798 |
| | 48k | 0.242 | 0.937 | 0.993 | 0.729 | 1.629 | 2.67 | 0.748 | 0.361 | 8.38 | 3.077 |
| | 64k | 0.249 | 0.932 | 0.983 | 0.710 | 1.649 | 2.71 | 0.723 | 0.351 | 8.47 | 3.090 |

Full table with exact p@1 and the whole ladder: `table.md`; machine-readable: `summary.json`.

**Noise caveat**: one seed per condition. Sampling noise on held-out p@1 is small (~±0.003), but save-to-save wiggle
within a run is ~±0.01–0.02 (e.g. tokKD-GT 0.220 → 0.236 → 0.258), so seed-to-seed differences of ~0.02 are plausible.
Treat gaps below ~0.03 as unresolved.

## Conclusions

1. **Distillation does not get the small model past its plateau in a meaningful way.** GT SFT on the wide pool (A)
   plateaus at ~0.23 held-out p@1 (0.213 @32k, 0.234 @48k, 0.232 @64k). The best KD student ends at 0.258 (tokKD on GT
   sequences, 64k) and the rest at 0.213–0.249, all far below the teacher's 0.461. The ~0.2 gap to the teacher is a
   capacity gap that KD barely touches. (Note the plateau that matters here is the wide-pool one, ~0.23; the narrow-pool
   ladder's ~0.12–0.13 plateau was fixed by data, not by distillation.)
2. **Token-level KD speeds up early training, by about 1.5× in steps.** At 8k/16k, tokKD reaches 0.140–0.144 / 0.193–0.199
   vs A's 0.119 / 0.169. KD at 16k ≈ A at ~24k. The advantage shrinks to ≈0 (tokKD on teacher samples) or ~+0.025
   (tokKD on GT seqs, within plausible seed noise) by 48–64k.
3. **Which KD form: token-level beats sequence-level.** Full-distribution targets (tokKD) beat sampled targets (seqKD) at
   every save. seqKD on teacher samples is *below* GT SFT at every step (0.213 vs 0.232 at 64k). On the SFT-pool specs,
   which the teacher was trained on, ~11% of teacher samples are wrong programs (measured: 89.4% correct, 500 specs × 16
   samples). Its correct ones also follow the teacher's non-uniform program distribution instead of uniform. So seqKD is CE
   on noisier, sharper labels than A's, with none of tokKD's dark-knowledge benefit.
   tokKD teacher-forced on GT sequences did at least as well as tokKD on teacher samples, so on-teacher-policy sequences
   bring nothing extra here.
4. **Unlabeled prompts help a little, mostly seqKD.** Adding the 1,074 RL-split specs (+12% prompts) lifts seqKD from
   0.213 to 0.243 at 64k and tokKD from 0.237 to 0.249. That is the only route by which KD-with-teacher-samples beats A,
   and it uses prompts A can't (A would need their ground truth). Teacher labels on those RL specs are mostly *wrong*
   (44% correct, same measurement as above), yet seqKD still gains. The benefit seems to come from seeing more of the spec
   distribution, plus the teacher's partially generalizing behavior there, not from label correctness.
5. **Diversity survives; students don't collapse, and they don't inherit the teacher's sharpness either.** Every student
   keeps pass@512 ≈ 0.98–1.00 and semantic coverage 0.70–0.76 (A 0.727, teacher 0.782). Their KL(U‖P) is 1.48–1.73,
   lower (more uniform over satisfying functions) than the teacher's 1.89. seqKD is the most diverse student: highest
   coverage, lowest KL(U‖P) and syn_kl, because its stochastic targets act like label smoothing. tokKD students track A
   closely on every diversity metric. Students cover fewer spellings (spell/func 7.3–8.9 vs 11.7; syn_cov ~0.35 vs 0.49), which
   follows from their lower accuracy, not from mode collapse. KL(U‖P) and syn_kl rise with training in every condition,
   GT and KD alike. As accuracy grows, mass concentrates.

## Notes / deviations

- "Forward KL on ground-truth sequences" was run as a full training condition (tokKD on GT seqs). It was not run as a
  diagnostic measuring teacher‖student KL on held-out GT sequences.
- Teacher sample accuracy (T=1, CPU check, 500 specs × 16): 0.894 on `sft_pool all` specs, 0.444 on RL specs
  (held-out eval: 0.461). The teacher has largely memorized its training specs.
- Wall time for 64k steps with all 6 jobs sharing the GPU: GT 600 s, tokKD-GT 1137 s, seqKD 1599 s, tokKD 1842 s
  (teacher sampling + forward costs 2–3×). The whole run took 32 min of GPU.
- During the run another session edited `core/rl.py` (RL-loop bookkeeping only: `self.draws`, `rl_draws`); the SFT/eval
  path used here is unchanged.
