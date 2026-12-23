# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.231 | 0.839 | 0.999 | 1.000 | 15.540 | 17.827 | 0.972 | 0.154 | 14.017 | -0.013 |
| grpo | 0.341 ± 0.007 | 0.907 ± 0.005 | 0.998 ± 0.001 | 1.000 ± 0.000 | 13.718 ± 0.162 | 16.175 ± 0.168 | 0.867 ± 0.009 | 0.772 ± 0.036 | 8.996 ± 0.274 | -0.011 ± 0.003 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.218 | 0.825 | 0.996 | 1.000 | 15.648 | 19.250 | 0.972 | 0.144 | 14.232 | -0.013 |
| grpo | 0.329 ± 0.009 | 0.905 ± 0.006 | 0.997 ± 0.001 | 1.000 ± 0.000 | 13.739 ± 0.186 | 17.225 ± 0.224 | 0.863 ± 0.008 | 0.781 ± 0.036 | 9.063 ± 0.272 | -0.011 ± 0.003 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.221 | 0.823 | 0.996 | 1.000 | 15.175 | 18.408 | 0.972 | 0.142 | 13.799 | -0.013 |
| grpo | 0.326 ± 0.009 | 0.893 ± 0.007 | 0.991 ± 0.001 | 0.996 ± 0.001 | 13.429 ± 0.183 | 16.930 ± 0.308 | 0.869 ± 0.011 | 0.757 ± 0.035 | 8.809 ± 0.244 | -0.011 ± 0.003 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

