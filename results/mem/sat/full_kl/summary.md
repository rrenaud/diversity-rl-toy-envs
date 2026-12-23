# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.142 | 0.644 | 0.989 | 1.000 | 15.485 | 26.372 | 0.899 | 0.218 | 14.057 | 0.013 |
| grpo | 0.265 ± 0.002 | 0.733 ± 0.004 | 0.973 ± 0.002 | 0.999 ± 0.001 | 9.848 ± 0.193 | 16.601 ± 0.207 | 0.583 ± 0.011 | 1.797 ± 0.068 | 5.522 ± 0.198 | 0.044 ± 0.002 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.155 | 0.661 | 0.987 | 1.000 | 16.005 | 27.217 | 0.903 | 0.224 | 14.240 | 0.013 |
| grpo | 0.308 ± 0.001 | 0.751 ± 0.007 | 0.961 ± 0.004 | 0.996 ± 0.002 | 10.078 ± 0.204 | 16.585 ± 0.378 | 0.581 ± 0.011 | 1.848 ± 0.064 | 5.390 ± 0.113 | 0.044 ± 0.002 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.152 | 0.668 | 0.990 | 1.000 | 16.172 | 25.800 | 0.906 | 0.216 | 14.528 | 0.013 |
| grpo | 0.294 ± 0.004 | 0.767 ± 0.004 | 0.976 ± 0.002 | 0.998 ± 0.001 | 10.501 ± 0.255 | 17.030 ± 0.195 | 0.596 ± 0.016 | 1.797 ± 0.070 | 5.624 ± 0.200 | 0.044 ± 0.002 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

