# s54

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.248 | 0.398 | 0.504 | 0.610 | 1.295 | 2.702 | 0.512 | 1.046 | 1.599 | -0.027 |
| grpo | 0.398 ± 0.001 | 0.563 ± 0.002 | 0.650 ± 0.002 | 0.708 ± 0.001 | 1.527 ± 0.023 | 2.745 ± 0.028 | 0.619 ± 0.004 | 1.097 ± 0.002 | 1.554 ± 0.005 | 0.059 ± 0.002 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.221 | 0.382 | 0.501 | 0.585 | 1.212 | 2.425 | 0.493 | 1.219 | 1.587 | -0.027 |
| grpo | 0.457 ± 0.003 | 0.604 ± 0.006 | 0.686 ± 0.005 | 0.738 ± 0.009 | 1.531 ± 0.020 | 2.398 ± 0.035 | 0.639 ± 0.010 | 1.181 ± 0.035 | 1.550 ± 0.012 | 0.059 ± 0.002 |

## val (177 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.182 | 0.313 | 0.425 | 0.537 | 1.040 | 2.432 | 0.452 | 1.214 | 1.539 | -0.027 |
| grpo | 0.334 ± 0.004 | 0.521 ± 0.008 | 0.640 ± 0.010 | 0.721 ± 0.011 | 1.446 ± 0.033 | 2.628 ± 0.064 | 0.635 ± 0.013 | 1.019 ± 0.023 | 1.548 ± 0.019 | 0.059 ± 0.002 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

