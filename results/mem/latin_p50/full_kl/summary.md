# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.492 | 0.961 | 1.000 | 1.000 | 7.700 | 8.347 | 0.997 | 0.156 | 6.662 | 0.004 |
| grpo | 0.595 ± 0.005 | 0.960 ± 0.002 | 0.998 ± 0.000 | 1.000 ± 0.000 | 7.228 ± 0.038 | 7.959 ± 0.078 | 0.952 ± 0.005 | 0.667 ± 0.025 | 4.835 ± 0.068 | 0.030 ± 0.000 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.496 | 0.959 | 1.000 | 1.000 | 7.845 | 8.385 | 0.999 | 0.147 | 6.795 | 0.004 |
| grpo | 0.624 ± 0.005 | 0.969 ± 0.001 | 0.997 ± 0.001 | 1.000 ± 0.000 | 7.424 ± 0.040 | 8.026 ± 0.041 | 0.959 ± 0.003 | 0.630 ± 0.009 | 4.991 ± 0.026 | 0.030 ± 0.000 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.504 | 0.963 | 1.000 | 1.000 | 7.940 | 8.569 | 0.997 | 0.168 | 6.792 | 0.004 |
| grpo | 0.623 ± 0.004 | 0.976 ± 0.001 | 0.999 ± 0.000 | 1.000 ± 0.000 | 7.445 ± 0.039 | 8.106 ± 0.038 | 0.951 ± 0.004 | 0.715 ± 0.025 | 4.868 ± 0.043 | 0.030 ± 0.000 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

