# rl-diversity-toy-envs

Small verifiable environments for studying the RLVR pass@1-vs-pass@k tradeoff and methods that fight
mode collapse. Each environment has a solution set that can be counted exactly, so diversity is
measured, not estimated.

| Environment | Status | Files |
|---|---|---|
| Graph path-finding | 14 RL methods compared on one base, one seed | `passk_graph.py` and everything below |
| Subset sum, 5x5 Latin square, 3-SAT, 10-queens | SFT bases trained, to be ported | see [PLAN.md](PLAN.md) |

## Environment 1: graph path-finding

A 0.65M-parameter transformer memorizes a random 200-node DAG. Given a start and a target node, it
writes a path. A verifier checks that every hop is an edge and that the path ends at the target.
Because the graph is known, we can count exactly how many *distinct* correct paths the model finds.

Write-up: [Diversity rewards for RLVR: graph path-finding toy results](https://claude.ai/artifact/9qCmCEWV54np6JSLvw7V5T) (private until shared).

Everything here runs on 2 CPU cores: about 7 minutes to pretrain the base model once, then about
2.5 minutes of RL plus about 7 minutes of evaluation per method.

![Δ vs GRPO](figures/summary_vs_grpo.png)

## Setup

- **Task** (ALPINE-style, Wang et al. 2024): prompt `[s, t, s]`; the model emits nodes until it hits `t`,
  EOS, or 24 tokens. Reward 1 if every hop is an edge and it reaches `t`.
- **Graph:** 200 nodes, random DAG with edge probability 0.03, node ids shuffled so topological order
  is hidden. Problems are (s, t) pairs at shortest distance ≥ 3, split three ways: SFT pairs (25%),
  RL pairs, and held-out pairs.
- **Base model:** 3-layer, d=128 GPT, SFT for 2,000 steps on uniformly random valid paths for the SFT
  pairs plus single edges. Saved as `checkpoints/base1.pt` ("strong base": pass@1 0.72, pass@128 0.98
  on held-out pairs).
- **RL:** 400 steps, 32 prompts × group of 8, lr 3e-4, AdamW, no KL. GRPO = group-normalized REINFORCE.
- **Eval:** 128 samples per problem at temperature 1 on 300 held-out pairs and 300 RL-training pairs.
  pass@k uses the unbiased estimator (Chen et al. 2021).
- **Diversity metric:** distinct correct paths among the 128 samples. It is reported on problems where
  the base, GRPO and the method each solve at least 32/128 ("matched accuracy"), so a less accurate
  model doesn't look less diverse just because it has fewer correct samples.

## Methods tried

| Method | Flag | What it does |
|---|---|---|
| GRPO | (default) | Reference |
| Hard Q-learning (Wang et al. 2025) | `--algo q --q_reward 12` | Logits are Q-values; regress the taken token toward r + max next logit. Process reward: ±R for reaching t / taking a non-edge |
| Soft Q-learning | `--algo q --soft_q --q_reward 12` | logsumexp instead of max |
| Novelty bonus | `--novelty 0.5` | +λ(1 − mean edge-Jaccard overlap with the other correct rollouts in the group) |
| Gradient-distance weight | `--grad_div 1.0` | Scale positive advantages by the cosine distance of each rollout's head gradient to the leave-one-out mean |
| Gradient-distance bonus | `--grad_div 0.5 --grad_div_add` | Same distance, added to the reward |
| Fake reward | `--fake 1.0` | In all-correct groups (where GRPO's advantage is 0), advantage = min-max scaled ‖gᵢ − ḡ‖, positive only. ḡ − gᵢ is exactly the gradient you get by pretending rollout i was wrong |
| LOO-EigenScore, base states | `--eigen 0.5` | Bonus = marginal log-det of the rollout's embedding vs the other correct ones, log(residual² + α), rescaled to [0,1]. Embedding = frozen base model's mean-pooled hidden states |
| LOO-EigenScore, policy states | `--eigen 0.5 --eigen_src policy` | Same, with the current policy's states, re-centered per batch |
| LOO-EigenScore, gradients | `--eigen 0.5 --eigen_src grad` | Same, with unit-normalized per-rollout head gradients |
| PKPO | `--pkpo_k 4 --pkpo_anneal` | Unbiased pass@k reward transform for binary rewards, k annealed 4 → 1 |
| Unlikeliness (He, Fried & Welleck) | `--unlikely 0.25` | Correct rollouts ranked by log p; the most likely gets reward × (1 − β) |
| NSR / W-REINFORCE (Zhu et al.) | `--nsr 0.1` | +λ for correct, −1 for wrong, no baseline |
| Historical UCB (Song, Kempe & Munos) | `--ucb 0.5` | +c/√(1 + times this path was seen for this problem) on correct rollouts |

## Results (strong base, one RL seed)

Full tables for both splits are in [`results/summary.md`](results/summary.md). Held-out pairs, change vs GRPO:

| Method | Δ pass@1 | Δ distinct paths, matched accuracy |
|---|---|---|
| LOO-Eigen, gradients + fake | +0.003 ± 0.008 | +0.39 ± 0.07 |
| LOO-Eigen, gradients | −0.002 ± 0.007 | +0.38 ± 0.07 |
| Unlikeliness | −0.018 ± 0.008 | +0.36 ± 0.07 |
| Novelty (edge Jaccard) | +0.005 ± 0.007 | +0.34 ± 0.06 |
| Soft Q-learning | −0.129 ± 0.013 | +0.34 ± 0.07 |
| LOO-Eigen, policy states | −0.018 ± 0.007 | +0.34 ± 0.06 |
| LOO-Eigen, base states | −0.001 ± 0.008 | +0.31 ± 0.06 |
| Hard Q-learning | −0.226 ± 0.020 | +0.30 ± 0.06 |
| Fake reward | +0.004 ± 0.008 | +0.28 ± 0.05 |
| UCB counts | −0.024 ± 0.009 | +0.15 ± 0.05 |
| PKPO (k 4→1) | −0.004 ± 0.007 | +0.06 ± 0.04 |
| Gradient-distance bonus | +0.007 ± 0.009 | +0.00 ± 0.04 |
| Gradient-distance weight | −0.002 ± 0.007 | −0.04 ± 0.04 |
| NSR | diverged to NaN | — |

± is one standard error over problems. GRPO itself: pass@1 0.717 → 0.885, pass@128 0.980 → 0.977,
and distinct correct paths per problem 2.40 → 2.08.

## What we learned

1. **GRPO collapses diversity even when pass@k holds.** Pass@128 stays at about 0.98, but distinct correct
   paths drop about 15%. The weak base (`results/run2.json`, `figures/passk_weak_base_grpo.png`) shows the
   opposite regime: RL *raises* pass@128 by 21 points. It solved 103 new held-out problems and lost 17.
   Whether RL narrows or widens what the model can solve depends on how strong the base is.
2. **All-correct groups dominate.** The share of GRPO groups that are all correct (zero advantage) goes
   28% → 64% (step 100) → 87% (step 400). Any diversity signal that only rescales advantages does nothing
   there.
3. **Additive bonuses that score "is there a copy of me" work; "am I far from the average" doesn't.**
   LOO log-det gives a duplicate exactly zero bonus regardless of what else is in the group. The cosine
   distance to the leave-one-out mean doesn't, even on the same gradients.
4. **Domain-agnostic signals match the domain-specific one.** LOO-EigenScore on base states, policy
   states or gradients matches the edge-overlap novelty bonus, with no knowledge of the graph.
5. **Q-learning keeps diversity but trains slowly here**, and it needs the reward scaled to the
   logit scale. With reward ±1 it collapsed to zero reward: after SFT, feasible logits are about +12 and
   non-edges about −0.5, so untouched non-edge tokens took over the softmax. Reward scale acts as an
   inverse temperature.
6. **Cost.** All bonus methods add at most a few percent per step at this scale. A frozen-base prefill
   is about 11% of a step. At LLM scale, gradient-based signals need the group's Gram matrix computed
   without materializing V×d gradients.

## Caveats

- **One RL seed.** The ± covers evaluation noise only; RL seed-to-seed variance is usually larger. With
  about 12 methods compared against GRPO at 2 SE, expect about 0.6 false wins by chance.
- **Ceiling.** The best methods land at about the base model's own diversity (≈2.7 matched-accuracy
  paths), and pass@128 is at about 0.98, so the strong base can't rank the top methods or show pass@k
  gains.
- `--seed` changes the graph and the base model too. A separate RL seed flag is still to do.
- Distinct paths is close to what the novelty bonus optimizes, so it may overstate that method. Small
  detours count as distinct.

## Next

Weak base (`run2.json` config) × 3 RL seeds × {GRPO, novelty, eigen-grad, unlikeliness}, with n=512
samples, plus exact solution-set coverage and KL to the uniform distribution over valid paths via DP.
Then move beyond graphs: random 3-SAT with 8–10 variables, or subset sum, both with exactly countable
solution sets.

## Layout

```
passk_graph.py      task, model, SFT, all RL variants, eval (single file; see --help)
compare.py          paired comparison table: python3 compare.py NAME=results/x.json ...
plot_passk.py       pass@k curves + paired-difference panel for one run
summarize.py        builds results/summary.md, figures/summary_vs_grpo.png, scripts/run_all.sh
scripts/run_all.sh  exact commands for every saved result
checkpoints/        base1.pt: strong-base SFT model + its cached eval
results/            per-run JSON: args, per-problem correct counts and distinct-path counts
logs/               training logs (reward, distinct paths/group, all-correct fraction)
tools/              diagnostics: grad-distance and eigen separation, logit scale, timing
```

Requires `torch`, `numpy`, `matplotlib`. Run from the repo root.
