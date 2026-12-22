# p1074_s100

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.320 | 0.797 | 0.965 | 0.998 | 4.832 | 5.647 | 0.776 | 1.570 | 2.749 | 0.065 | 0.772 | 0.521 | 10.584 | 0.448 | 2.587 | -0.019 |
| grpo | 0.517 ± 0.004 | 0.761 ± 0.004 | 0.883 ± 0.009 | 0.945 ± 0.009 | 2.698 ± 0.014 | 3.306 ± 0.033 | 0.465 ± 0.003 | 5.080 ± 0.076 | 1.700 ± 0.008 | 0.100 ± 0.001 | 0.463 ± 0.003 | 0.344 ± 0.002 | 7.652 ± 0.051 | 0.214 ± 0.004 | 9.260 ± 0.206 | 0.229 ± 0.008 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.301 | 0.777 | 0.955 | 0.988 | 4.952 | 5.917 | 0.778 | 1.497 | 2.874 | 0.059 | 0.772 | 0.523 | 9.136 | 0.419 | 2.707 | -0.019 |
| grpo | 0.746 ± 0.011 | 0.874 ± 0.005 | 0.918 ± 0.003 | 0.949 ± 0.001 | 2.667 ± 0.048 | 3.138 ± 0.053 | 0.433 ± 0.009 | 5.954 ± 0.127 | 1.548 ± 0.017 | 0.154 ± 0.010 | 0.442 ± 0.008 | 0.337 ± 0.004 | 9.091 ± 0.197 | 0.217 ± 0.004 | 10.288 ± 0.233 | 0.229 ± 0.008 |

## val (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gen_p@1 | gen_p@512 | gen_p@64 | spell_per_func | syn_cov | syn_kl | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.318 | 0.787 | 0.956 | 0.990 | 4.620 | 5.518 | 0.783 | 1.530 | 2.641 | 0.057 | 0.795 | 0.530 | 10.579 | 0.440 | 2.629 | -0.019 |
| grpo | 0.513 ± 0.006 | 0.768 ± 0.004 | 0.877 ± 0.008 | 0.927 ± 0.006 | 2.617 ± 0.051 | 3.232 ± 0.050 | 0.461 ± 0.010 | 4.824 ± 0.082 | 1.687 ± 0.029 | 0.099 ± 0.000 | 0.466 ± 0.015 | 0.343 ± 0.007 | 8.994 ± 0.249 | 0.205 ± 0.004 | 9.259 ± 0.187 | 0.229 ± 0.008 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

