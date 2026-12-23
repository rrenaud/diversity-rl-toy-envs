# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.209 | 0.405 | 0.547 | 0.640 | 1.430 | 2.900 | 0.553 | 0.957 | 1.572 | 0.002 |
| grpo | 0.615 ± 0.003 | 0.749 ± 0.004 | 0.826 ± 0.003 | 0.877 ± 0.005 | 1.548 ± 0.003 | 2.404 ± 0.015 | 0.736 ± 0.005 | 1.551 ± 0.010 | 1.259 ± 0.016 | 0.180 ± 0.013 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.211 | 0.407 | 0.544 | 0.647 | 1.353 | 2.512 | 0.548 | 0.970 | 1.534 | 0.002 |
| grpo | 0.796 ± 0.012 | 0.830 ± 0.013 | 0.846 ± 0.011 | 0.873 ± 0.008 | 1.519 ± 0.005 | 2.150 ± 0.008 | 0.719 ± 0.006 | 1.796 ± 0.004 | 1.228 ± 0.014 | 0.180 ± 0.013 |

## val (177 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.164 | 0.349 | 0.479 | 0.593 | 1.181 | 2.436 | 0.507 | 0.950 | 1.511 | 0.002 |
| grpo | 0.576 ± 0.006 | 0.711 ± 0.011 | 0.778 ± 0.013 | 0.844 ± 0.007 | 1.476 ± 0.015 | 2.049 ± 0.076 | 0.707 ± 0.008 | 1.556 ± 0.023 | 1.266 ± 0.010 | 0.180 ± 0.013 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

