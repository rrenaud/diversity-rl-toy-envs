| run | pass@1 | pass@64 | gen pass@1 | gen pass@64 | gen pass@512 | syn cov | sem cov | spell/func | syn KL | sem KL |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 7.6 | 71.5 | 1.0 | 19.3 | 41.5 | 0.154 | 0.446 | 5.64 | 2.91 | 2.05 |
| GRPO | 14.9 | 41.7 | 1.9 | 8.0 | 12.2 | 0.023 | 0.125 | 2.69 | 15.50 | 8.42 |
| Δ novelty, syntactic | +2.9 ±1.3 | +4.3 ±2.0 | +0.9 ±0.6 | +1.7 ±1.3 | +1.5 ±1.7 | +0.016 ±0.003 | +0.025 ±0.009 | +2.29 ±0.39 | −2.90 ±0.24 | −1.07 ±0.20 |
| Δ novelty, semantic | +2.3 ±1.4 | +4.3 ±2.0 | +0.2 ±0.5 | +0.9 ±1.1 | +2.0 ±1.6 | +0.007 ±0.003 | +0.023 ±0.009 | +0.33 ±0.24 | −0.95 ±0.22 | −0.57 ±0.20 |
| Δ novelty, semantic (full-domain distance) | +0.0 ±1.2 | +3.3 ±1.9 | −0.3 ±0.4 | +0.4 ±1.2 | +1.0 ±1.7 | +0.004 ±0.002 | +0.028 ±0.008 | +0.30 ±0.21 | −1.17 ±0.22 | −0.76 ±0.18 |
| Δ KL to base 0.05 | −0.5 ±1.1 | +19.7 ±2.1 | +0.1 ±0.4 | +6.9 ±1.4 | +16.8 ±2.2 | +0.057 ±0.005 | +0.180 ±0.011 | +3.27 ±0.43 | −9.65 ±0.29 | −4.69 ±0.21 |

pass columns in percent; gen = computes the hidden target on all of Z_P; spell/func = distinct correct programs per distinct correct function (problems with ≥1 correct); KL = KL(uniform ‖ model) on valid solutions.
