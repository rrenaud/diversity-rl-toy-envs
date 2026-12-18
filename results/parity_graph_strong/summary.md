# parity_graph_strong

n = 128 samples per problem. Seeds per method: grpo 3, novelty 3.
Δ = method − grpo, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ 3 SE (with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is rough (2 degrees of freedom).

## heldout (300 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@128 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols |
|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.724 | 0.934 | 0.972 | 0.977 | 2.393 | 2.573 | 0.938 | 0.308 | 1.973 |
| grpo | 0.879 ± 0.005 | 0.949 ± 0.002 | 0.966 ± 0.005 | 0.970 ± 0.006 | 2.034 ± 0.017 | 2.186 ± 0.021 | 0.866 ± 0.003 | 0.770 ± 0.020 | 1.538 ± 0.031 |
| novelty | 0.875 (Δ -0.004 ± 0.004) | 0.957 (Δ +0.008 ± 0.004) | 0.971 (Δ +0.005 ± 0.006) | 0.977 (Δ +0.007 ± 0.005) | **2.379 (Δ +0.344 ± 0.029)** | **2.576 (Δ +0.389 ± 0.037)** | **0.934 (Δ +0.068 ± 0.003)** | **0.371 (Δ -0.399 ± 0.032)** | **1.994 (Δ +0.456 ± 0.047)** |

## rl (300 problems)

| Method | pass@1 | pass@8 | pass@64 | pass@128 | distinct | distinct|acc | coverage | KL(U||P) | eff. sols |
|---|---|---|---|---|---|---|---|---|---|
| base (SFT) | 0.698 | 0.935 | 0.982 | 0.987 | 2.110 | 2.268 | 0.958 | 0.244 | 1.812 |
| grpo | 0.968 ± 0.004 | 0.994 ± 0.001 | 0.996 ± 0.001 | 0.997 ± 0.000 | 1.786 ± 0.034 | 1.891 ± 0.037 | 0.901 ± 0.009 | 0.801 ± 0.050 | 1.362 ± 0.028 |
| novelty | 0.953 (Δ -0.015 ± 0.006) | 0.994 (Δ -0.000 ± 0.002) | 0.996 (Δ -0.001 ± 0.001) | 0.996 (Δ -0.001 ± 0.001) | **2.081 (Δ +0.296 ± 0.021)** | **2.229 (Δ +0.335 ± 0.023)** | **0.959 (Δ +0.058 ± 0.006)** | **0.308 (Δ -0.493 ± 0.045)** | **1.837 (Δ +0.475 ± 0.022)** |

Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; distinct|acc = same, on problems where base, grpo and the method each have ≥ n/4 correct (base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL from uniform over valid solutions to the model renormalized on them (exact, lower = more uniform); eff. sols = exp(entropy) of that renormalized distribution.

