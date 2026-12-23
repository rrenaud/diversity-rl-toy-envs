# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.190 | 0.395 | 0.550 | 0.662 | 1.400 | 2.927 | 0.564 | 0.896 | 1.516 | 0.002 |
| grpo | 0.627 ± 0.001 | 0.766 ± 0.004 | 0.833 ± 0.003 | 0.873 ± 0.003 | 1.476 ± 0.020 | 2.217 ± 0.041 | 0.721 ± 0.004 | 1.602 ± 0.041 | 1.212 ± 0.009 | 0.196 ± 0.023 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.192 | 0.390 | 0.534 | 0.652 | 1.310 | 2.455 | 0.536 | 0.875 | 1.555 | 0.002 |
| grpo | 0.824 ± 0.022 | 0.869 ± 0.021 | 0.887 ± 0.019 | 0.911 ± 0.015 | 1.505 ± 0.027 | 2.072 ± 0.014 | 0.751 ± 0.018 | 1.833 ± 0.026 | 1.184 ± 0.006 | 0.196 ± 0.023 |

## val (177 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.142 | 0.354 | 0.513 | 0.616 | 1.130 | 2.316 | 0.512 | 0.858 | 1.476 | 0.002 |
| grpo | 0.607 ± 0.009 | 0.765 ± 0.008 | 0.827 ± 0.003 | 0.879 ± 0.004 | 1.518 ± 0.033 | 1.992 ± 0.066 | 0.742 ± 0.012 | 1.522 ± 0.064 | 1.254 ± 0.013 | 0.196 ± 0.023 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

