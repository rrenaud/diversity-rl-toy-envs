# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.245 | 0.405 | 0.495 | 0.565 | 1.292 | 2.821 | 0.486 | 1.070 | 1.590 | -0.010 |
| grpo | 0.599 ± 0.007 | 0.716 ± 0.009 | 0.793 ± 0.010 | 0.857 ± 0.010 | 1.494 ± 0.019 | 2.372 ± 0.037 | 0.705 ± 0.009 | 1.666 ± 0.030 | 1.304 ± 0.006 | 0.201 ± 0.003 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.235 | 0.417 | 0.533 | 0.618 | 1.333 | 2.710 | 0.521 | 1.098 | 1.521 | -0.010 |
| grpo | 0.800 ± 0.010 | 0.823 ± 0.011 | 0.835 ± 0.010 | 0.859 ± 0.008 | 1.543 ± 0.011 | 2.333 ± 0.029 | 0.712 ± 0.007 | 1.784 ± 0.038 | 1.300 ± 0.003 | 0.201 ± 0.003 |

## val (177 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.201 | 0.363 | 0.477 | 0.593 | 1.056 | 2.157 | 0.479 | 1.214 | 1.459 | -0.010 |
| grpo | 0.600 ± 0.004 | 0.712 ± 0.011 | 0.784 ± 0.012 | 0.821 ± 0.008 | 1.414 ± 0.024 | 1.958 ± 0.021 | 0.687 ± 0.011 | 1.666 ± 0.059 | 1.319 ± 0.009 | 0.201 ± 0.003 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

