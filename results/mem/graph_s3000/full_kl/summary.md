# full_kl

n = 512 samples per problem. Seeds per method: grpo 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.203 | 0.421 | 0.584 | 0.682 | 1.480 | 2.835 | 0.592 | 0.902 | 1.584 | -0.009 |
| grpo | 0.616 ± 0.009 | 0.757 ± 0.006 | 0.822 ± 0.011 | 0.877 ± 0.009 | 1.550 ± 0.029 | 2.310 ± 0.060 | 0.738 ± 0.010 | 1.538 ± 0.036 | 1.242 ± 0.004 | 0.189 ± 0.003 |

## rl (400 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.194 | 0.400 | 0.542 | 0.642 | 1.343 | 2.542 | 0.541 | 0.886 | 1.547 | -0.009 |
| grpo | 0.805 ± 0.007 | 0.856 ± 0.004 | 0.876 ± 0.003 | 0.900 ± 0.004 | 1.600 ± 0.053 | 2.244 ± 0.047 | 0.758 ± 0.011 | 1.652 ± 0.083 | 1.243 ± 0.013 | 0.189 ± 0.003 |

## val (177 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@512 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.162 | 0.379 | 0.521 | 0.627 | 1.198 | 2.271 | 0.535 | 0.832 | 1.538 | -0.009 |
| grpo | 0.585 ± 0.014 | 0.734 ± 0.007 | 0.806 ± 0.006 | 0.864 ± 0.007 | 1.508 ± 0.050 | 1.897 ± 0.045 | 0.730 ± 0.020 | 1.418 ± 0.089 | 1.292 ± 0.003 | 0.189 ± 0.003 |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) split minus held-out pass@1 of the same model (memorization; same value in every split's table).

