# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.143 | 0.673 | 0.993 | 1.000 | 14.290 | 12.571 | 0.902 | 0.232 | 13.256 | -0.005 |
| grpo | 0.178 ± 0.006 | 0.743 ± 0.014 | 0.995 ± 0.001 | 1.000 ± 0.000 | 13.339 ± 0.269 | 11.549 ± 0.282 | 0.848 ± 0.016 | 0.536 ± 0.042 | 10.546 ± 0.201 | -0.004 ± 0.000 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.137 | 0.664 | 0.994 | 1.000 | 14.377 | 15.385 | 0.902 | 0.220 | 13.392 | -0.005 |
| grpo | 0.174 ± 0.006 | 0.737 ± 0.012 | 0.995 ± 0.002 | 1.000 ± 0.000 | 13.348 ± 0.251 | 13.333 ± 0.337 | 0.844 ± 0.015 | 0.537 ± 0.037 | 10.535 ± 0.258 | -0.004 ± 0.000 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.138 | 0.662 | 0.989 | 0.998 | 13.873 | 18.278 | 0.899 | 0.227 | 12.955 | -0.005 |
| grpo | 0.169 ± 0.007 | 0.723 ± 0.016 | 0.988 ± 0.003 | 0.998 ± 0.001 | 12.938 ± 0.228 | 17.293 ± 0.540 | 0.843 ± 0.015 | 0.537 ± 0.034 | 10.214 ± 0.158 | -0.004 ± 0.000 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

