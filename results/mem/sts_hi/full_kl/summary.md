# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | cov_multiset | cov_seq | distinct1 | distinct2 | pad_rate | pair_edit | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.491 | 0.910 | 0.985 | 0.995 | 4.155 | 4.426 | 0.973 | 0.361 | 2.151 | 0.974 | 0.935 | 0.016 | 0.036 | 0.271 | 0.509 | -0.008 |
| grpo | 0.707 ± 0.011 | 0.944 ± 0.001 | 0.985 ± 0.002 | 0.994 ± 0.002 | 3.626 ± 0.012 | 3.899 ± 0.013 | 0.906 ± 0.004 | 1.026 ± 0.045 | 1.735 ± 0.017 | 0.883 ± 0.001 | 0.769 ± 0.001 | 0.011 ± 0.001 | 0.027 ± 0.002 | 0.196 ± 0.008 | 0.351 ± 0.005 | 0.014 ± 0.002 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | cov_multiset | cov_seq | distinct1 | distinct2 | pad_rate | pair_edit | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.483 | 0.903 | 0.989 | 1.000 | 3.998 | 4.273 | 0.980 | 0.319 | 2.174 | 0.978 | 0.927 | 0.013 | 0.036 | 0.248 | 0.518 | -0.008 |
| grpo | 0.721 ± 0.012 | 0.949 ± 0.001 | 0.987 ± 0.001 | 0.995 ± 0.001 | 3.462 ± 0.013 | 3.744 ± 0.010 | 0.896 ± 0.003 | 1.117 ± 0.039 | 1.675 ± 0.015 | 0.878 ± 0.003 | 0.757 ± 0.003 | 0.010 ± 0.001 | 0.027 ± 0.002 | 0.156 ± 0.013 | 0.354 ± 0.006 | 0.014 ± 0.002 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | cov_multiset | cov_seq | distinct1 | distinct2 | pad_rate | pair_edit | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.482 | 0.911 | 0.984 | 0.993 | 4.370 | 4.620 | 0.966 | 0.368 | 2.244 | 0.968 | 0.923 | 0.013 | 0.036 | 0.285 | 0.521 | -0.008 |
| grpo | 0.702 ± 0.014 | 0.937 ± 0.004 | 0.985 ± 0.000 | 0.997 ± 0.001 | 3.788 ± 0.005 | 4.003 ± 0.012 | 0.893 ± 0.006 | 1.101 ± 0.065 | 1.764 ± 0.023 | 0.875 ± 0.002 | 0.745 ± 0.004 | 0.015 ± 0.001 | 0.031 ± 0.001 | 0.195 ± 0.009 | 0.356 ± 0.001 | 0.014 ± 0.002 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

