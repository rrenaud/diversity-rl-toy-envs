# s134

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.230 | 0.747 | 0.988 | 1.000 | 8.848 | 10.664 | 0.853 | 0.697 | 6.422 | 0.053 |
| grpo | 0.328 ± 0.005 | 0.683 ± 0.004 | 0.888 ± 0.002 | 0.967 ± 0.003 | 4.390 ± 0.138 | 6.618 ± 0.202 | 0.435 ± 0.013 | 3.813 ± 0.192 | 2.575 ± 0.111 | 0.175 ± 0.017 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.283 | 0.821 | 0.995 | 1.000 | 8.355 | 9.626 | 0.927 | 0.525 | 6.160 | 0.053 |
| grpo | 0.504 ± 0.012 | 0.817 ± 0.013 | 0.942 ± 0.008 | 0.986 ± 0.005 | 4.669 ± 0.144 | 6.049 ± 0.074 | 0.527 ± 0.017 | 3.549 ± 0.187 | 2.430 ± 0.039 | 0.175 ± 0.017 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.236 | 0.745 | 0.987 | 1.000 | 8.617 | 9.962 | 0.865 | 0.671 | 6.366 | 0.053 |
| grpo | 0.338 ± 0.003 | 0.681 ± 0.005 | 0.882 ± 0.008 | 0.963 ± 0.005 | 4.329 ± 0.205 | 6.662 ± 0.183 | 0.450 ± 0.019 | 3.695 ± 0.194 | 2.594 ± 0.098 | 0.175 ± 0.017 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

