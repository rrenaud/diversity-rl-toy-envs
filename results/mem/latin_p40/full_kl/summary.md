# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.399 | 0.921 | 0.999 | 1.000 | 7.630 | 8.755 | 0.990 | 0.219 | 6.444 | -0.004 |
| grpo | 0.478 ± 0.002 | 0.917 ± 0.001 | 0.996 ± 0.001 | 1.000 ± 0.000 | 7.073 ± 0.088 | 8.416 ± 0.087 | 0.932 ± 0.010 | 0.729 ± 0.049 | 4.812 ± 0.095 | 0.011 ± 0.002 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.395 | 0.921 | 0.997 | 1.000 | 7.747 | 8.693 | 0.990 | 0.236 | 6.419 | -0.004 |
| grpo | 0.489 ± 0.002 | 0.934 ± 0.001 | 0.995 ± 0.002 | 0.999 ± 0.001 | 7.199 ± 0.055 | 8.217 ± 0.065 | 0.933 ± 0.005 | 0.723 ± 0.039 | 4.875 ± 0.085 | 0.011 ± 0.002 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.430 | 0.932 | 0.998 | 1.000 | 7.848 | 8.616 | 0.986 | 0.244 | 6.552 | -0.004 |
| grpo | 0.514 ± 0.002 | 0.936 ± 0.004 | 0.993 ± 0.001 | 1.000 ± 0.000 | 7.272 ± 0.063 | 8.103 ± 0.052 | 0.931 ± 0.006 | 0.739 ± 0.047 | 4.889 ± 0.107 | 0.011 ± 0.002 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

