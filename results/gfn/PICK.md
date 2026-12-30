# GFlowNet setting picked on val (3 seeds, held-out numbers)

## graph_s24000

Picked on val: `gfn_replay_a0_b8` (no setting within 2 points of GRPO's val pass@1; highest val pass@1 used)

| run | pass@1 | coverage | mean pass@k | Δ pass@1 | Δ coverage |
|---|---|---|---|---|---|
| GRPO | 0.604 | 0.698 | 0.735 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| GRPO + tuned KL | 0.604 | 0.698 | 0.735 |  |  |
| GFlowNet (gfn_replay_a0_b8) | 0.490 | 0.660 | 0.642 | -0.114 ± 0.002 | -0.038 ± 0.011 |
| eigbase + tuned KL | 0.608 | 0.750 | 0.748 | +0.004 ± 0.004 | +0.052 ± 0.005 |
| eiggrad + tuned KL | 0.604 | 0.747 | 0.742 | +0.000 ± 0.009 | +0.049 ± 0.009 |
| fake + tuned KL | 0.608 | 0.729 | 0.743 | +0.004 ± 0.011 | +0.031 ± 0.006 |
| gdw + tuned KL | 0.605 | 0.693 | 0.731 | +0.001 ± 0.009 | -0.005 ± 0.008 |
| novelty + tuned KL | 0.603 | 0.747 | 0.745 | -0.001 ± 0.006 | +0.049 ± 0.005 |
| unlikely + tuned KL | 0.598 | 0.757 | 0.744 | -0.006 ± 0.001 | +0.059 ± 0.008 |

## latin_p60

Picked on val: `gfn_replay_a0_b8`

| run | pass@1 | coverage | mean pass@k | Δ pass@1 | Δ coverage |
|---|---|---|---|---|---|
| GRPO | 0.710 | 0.703 | 0.914 | +0.012 ± 0.006 | -0.279 ± 0.024 |
| GRPO + tuned KL | 0.698 | 0.982 | 0.948 |  |  |
| GFlowNet (gfn_replay_a0_b8) | 0.705 | 0.989 | 0.950 | +0.006 ± 0.008 | +0.007 ± 0.002 |
| eigbase + tuned KL | 0.692 | 0.995 | 0.949 | -0.006 ± 0.006 | +0.012 ± 0.002 |
| eiggrad + tuned KL | 0.693 | 0.992 | 0.949 | -0.005 ± 0.009 | +0.010 ± 0.002 |
| fake + tuned KL | 0.697 | 0.990 | 0.949 | -0.001 ± 0.013 | +0.008 ± 0.002 |
| gdw + tuned KL | 0.709 | 0.981 | 0.950 | +0.010 ± 0.009 | -0.001 ± 0.003 |
| novelty + tuned KL | 0.697 | 0.993 | 0.950 | -0.001 ± 0.002 | +0.011 ± 0.003 |
| unlikely + tuned KL | 0.690 | 0.996 | 0.949 | -0.009 ± 0.008 | +0.014 ± 0.001 |

## queens_p23

Picked on val: `gfn_replay_a0_b4`

| run | pass@1 | coverage | mean pass@k | Δ pass@1 | Δ coverage |
|---|---|---|---|---|---|
| GRPO | 0.351 | 0.264 | 0.660 | +0.019 ± 0.028 | -0.370 ± 0.010 |
| GRPO + tuned KL | 0.331 | 0.634 | 0.797 |  |  |
| GFlowNet (gfn_replay_a0_b4) | 0.365 | 0.790 | 0.837 | +0.034 ± 0.017 | +0.155 ± 0.014 |
| eigbase + tuned KL | 0.331 | 0.683 | 0.806 | +0.000 ± 0.006 | +0.049 ± 0.012 |
| eiggrad + tuned KL | 0.323 | 0.694 | 0.806 | -0.009 ± 0.020 | +0.060 ± 0.008 |
| fake + tuned KL | 0.351 | 0.647 | 0.809 | +0.019 ± 0.009 | +0.013 ± 0.015 |
| gdw + tuned KL | 0.340 | 0.650 | 0.804 | +0.008 ± 0.018 | +0.015 ± 0.007 |
| novelty + tuned KL | 0.353 | 0.662 | 0.812 | +0.022 ± 0.020 | +0.028 ± 0.016 |
| unlikely + tuned KL | 0.343 | 0.709 | 0.813 | +0.012 ± 0.021 | +0.074 ± 0.022 |

## sts_mid

Picked on val: `gfn_a0.5_b8` (no setting within 2 points of GRPO's val pass@1; highest val pass@1 used)

| run | pass@1 | coverage | mean pass@k | Δ pass@1 | Δ coverage |
|---|---|---|---|---|---|
| GRPO | 0.597 | 0.674 | 0.816 | +0.033 ± 0.008 | -0.118 ± 0.008 |
| GRPO + tuned KL | 0.564 | 0.792 | 0.842 |  |  |
| GFlowNet (gfn_a0.5_b8) | 0.540 | 0.874 | 0.857 | -0.025 ± 0.010 | +0.082 ± 0.009 |
| eigbase + tuned KL | 0.549 | 0.852 | 0.855 | -0.015 ± 0.011 | +0.060 ± 0.006 |
| eiggrad + tuned KL | 0.533 | 0.864 | 0.851 | -0.031 ± 0.010 | +0.073 ± 0.003 |
| fake + tuned KL | 0.558 | 0.836 | 0.850 | -0.006 ± 0.009 | +0.044 ± 0.006 |
| gdw + tuned KL | 0.563 | 0.812 | 0.848 | -0.001 ± 0.005 | +0.020 ± 0.005 |
| novelty + tuned KL | 0.548 | 0.851 | 0.855 | -0.016 ± 0.008 | +0.060 ± 0.009 |
| unlikely + tuned KL | 0.541 | 0.856 | 0.850 | -0.024 ± 0.013 | +0.064 ± 0.005 |
