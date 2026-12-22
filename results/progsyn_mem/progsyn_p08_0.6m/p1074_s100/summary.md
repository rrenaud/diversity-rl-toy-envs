# p1074_s100

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.078 | 0.360 | 0.722 | 0.892 | 3.010 | 5.036 | 0.463 | 2.055 | 2.428 | 0.010 | 0.448 | 0.199 | 5.800 | 0.158 | 2.905 | -0.007 |
| grpo | 0.152 ± 0.007 | 0.358 ± 0.004 | 0.555 ± 0.011 | 0.713 ± 0.009 | 1.563 ± 0.020 | 3.224 ± 0.014 | 0.239 ± 0.004 | 5.263 ± 0.058 | 1.682 ± 0.008 | 0.022 ± 0.001 | 0.212 ± 0.005 | 0.121 ± 0.007 | 3.906 ± 0.036 | 0.059 ± 0.001 | 9.420 ± 0.105 | 0.111 ± 0.015 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.071 | 0.317 | 0.688 | 0.912 | 2.950 | 5.519 | 0.454 | 1.853 | 2.516 | 0.013 | 0.463 | 0.218 | 4.993 | 0.143 | 2.949 | -0.007 |
| grpo | 0.263 ± 0.010 | 0.477 ± 0.017 | 0.623 ± 0.018 | 0.752 ± 0.017 | 1.577 ± 0.072 | 3.526 ± 0.149 | 0.246 ± 0.012 | 5.694 ± 0.062 | 1.572 ± 0.009 | 0.051 ± 0.002 | 0.260 ± 0.011 | 0.172 ± 0.007 | 4.525 ± 0.294 | 0.070 ± 0.005 | 10.225 ± 0.080 | 0.111 ± 0.015 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.070 | 0.323 | 0.676 | 0.877 | 2.795 | 5.280 | 0.454 | 1.885 | 2.454 | 0.013 | 0.422 | 0.215 | 5.094 | 0.149 | 2.855 | -0.007 |
| grpo | 0.126 ± 0.001 | 0.326 ± 0.004 | 0.536 ± 0.009 | 0.691 ± 0.007 | 1.438 ± 0.051 | 2.598 ± 0.144 | 0.233 ± 0.009 | 4.864 ± 0.118 | 1.680 ± 0.032 | 0.022 ± 0.001 | 0.245 ± 0.015 | 0.145 ± 0.011 | 4.094 ± 0.187 | 0.059 ± 0.002 | 9.113 ± 0.179 | 0.111 ± 0.015 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

