# diversity-rl-toy-envs

Small verifiable environments for studying the RLVR pass@1-vs-pass@k tradeoff and methods that fight
mode collapse. Each environment has a solution set that can be counted exactly, so diversity is
measured, not estimated.

| Environment | Status | Files |
|---|---|---|
| Graph path-finding | 14 RL methods on the strong base (one seed); Phase 1 weak-base sweep (3 seeds) | `envs/graph_paths/` |
| Subset sum, 5x5 Latin square, 3-SAT, 10-queens | SFT bases trained, to be ported | see [PLAN.md](PLAN.md) |

## Environment 1: graph path-finding

A 0.65M-parameter transformer memorizes a random 200-node DAG. Given a start and a target node, it
writes a path. A verifier checks that every hop is an edge and that the path ends at the target.
Because the graph is known, we can count exactly how many *distinct* correct paths the model finds.

Write-up: [Diversity rewards for RLVR: graph path-finding toy results](https://claude.ai/artifact/9qCmCEWV54np6JSLvw7V5T) (private until shared).

Cost per run (400 RL steps + eval): about 2.5 minutes on 2 CPU cores at n=128 and about 7 minutes at n=512,
or about 15 seconds on an RTX 4090 (`results/bench/`). The base model trains in under a minute.
The legacy single-file script took about 10 minutes per run on CPU.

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

## Results: weak base, 3 RL seeds (Phase 1)

`results/phase1_graph_weak/summary.md` has both splits and every metric. Base `checkpoints/weak0.pt`
(`run2.json` config, retrained: pass@1 0.19, pass@512 0.67). n=512 samples per problem on 400 held-out
pairs. Δ vs GRPO, mean over 3 RL seeds ± SE over seeds; **bold** = at least 3 SE.

| Method | pass@1 | pass@8 | pass@512 | distinct, matched acc. | coverage | KL(U‖P) |
|---|---|---|---|---|---|---|
| GRPO | 0.615 | 0.755 | 0.873 | 2.11 | 0.714 | 1.68 |
| LOO-Eigen, base states | **+0.027 ± 0.001** | **+0.046 ± 0.013** | +0.020 ± 0.012 | **+0.96 ± 0.03** | **+0.096 ± 0.012** | **−0.71 ± 0.05** |
| LOO-Eigen, gradients | +0.006 ± 0.003 | **+0.041 ± 0.013** | +0.023 ± 0.010 | **+0.97 ± 0.03** | **+0.090 ± 0.014** | **−0.70 ± 0.03** |
| Novelty (edge Jaccard) | **+0.019 ± 0.006** | **+0.053 ± 0.012** | +0.028 ± 0.017 | **+0.90 ± 0.04** | **+0.095 ± 0.015** | **−0.63 ± 0.05** |
| Unlikeliness | +0.022 ± 0.012 | +0.041 ± 0.018 | +0.026 ± 0.009 | **+0.86 ± 0.03** | **+0.089 ± 0.017** | **−0.66 ± 0.08** |
| Fake reward | +0.026 ± 0.009 | +0.038 ± 0.023 | +0.017 ± 0.022 | **+0.77 ± 0.07** | +0.074 ± 0.032 | **−0.54 ± 0.12** |

Base model: coverage 0.571, KL(U‖P) 0.90.

1. **On a weak base, diversity bonuses help pass@k, not just diversity.** Every method gains 4–5 points of
   pass@8 over GRPO (at least 3 SE for both eigen variants and novelty), and none costs pass@1. Pass@512 gains (+2–3 points) are about 2 SE: suggestive,
   not established.
2. **GRPO concentrates mass even as it widens coverage.** It moves coverage 0.57 → 0.71 but KL from
   uniform 0.90 → 1.68. The bonuses keep KL near the base model's (0.97–1.14) while reaching 0.79–0.81
   coverage.
3. **The ranking is flat.** The domain-agnostic eigen signals match the task-specific novelty bonus
   again. Fake reward is the weakest and the noisiest.
4. **Parity.** Rerun through the new code with 3 seeds on the strong base (`results/parity_graph_strong/`),
   GRPO gets held-out pass@1 0.879 ± 0.005 (legacy single seed 0.885). Novelty vs GRPO: Δ pass@1
   −0.004 ± 0.004 and Δ distinct at matched accuracy +0.39 ± 0.04 (legacy +0.34 ± 0.06 over problems).

## Results: four more tasks, weak bases, 3 RL seeds (Phase 3)

3-SAT (8 vars, 20 clauses), subset sum (10 ints), 5x5 Latin square (8 givens) and 10-queens (2 rows
given), ported from `tiny-passk-tasks` into `envs/tiny_tasks/`. Bases are that package's checkpoints at
held-out pass@1 0.14–0.17; bonus weights are the graph-tuned ones, unchanged. Full tables:
`results/phase3_<task>/summary.md`. Held out, 512 samples per problem:

| Task | Coverage: base → GRPO | pass@512: base → GRPO | Bonuses vs GRPO |
|---|---|---|---|
| 3-SAT | 0.90 → 0.09 | 1.00 → 0.69 | Every bonus wins on pass@512 and coverage at ≥ 3 SE; unlikeliness 0.98 pass@512, coverage 0.34 |
| 10-queens | 0.74 → 0.15 | 1.00 → 0.73 | LOO-Eigen base: +0.07 pass@512, +0.04 coverage (≥ 3 SE); novelty wins on coverage |
| Subset sum | 0.90 → 0.42 | 1.00 → 0.94 | All positive, none at 3 SE: one GRPO seed collapsed (pass@1 0.04), no bonus run did |
| Latin square | 0.93 → 0.42 | 0.995 → 0.87 | Nothing at 3 SE; novelty costs 3.4 pts of pass@1 |

1. **GRPO collapses diversity on every new task**, far more than on graphs (where weak-base GRPO raised
   pass@512). Final-answer-only reward and large solution sets make the narrowing stark.
2. **The bonuses slow it down but don't stop it.** Even the best keeps a third to two-thirds of the base
   coverage. No bonus costs pass@1 except novelty on Latin squares.
3. **Soft Q at its graph setting (R = 12) goes to pass@1 0** on all four tasks (no process reward there).
4. Running: the same methods across base quality (Latin 5 levels, queens 3, subset 2, graph 2) and
   bonuses at 2x / 4x weight plus a GRPO + KL-to-base reference (`--kl_base`).

The bases the sweeps use are checked in under `checkpoints/tiny/<task>/passNN.pt` (NN ≈ held-out
pass@1 in %), with one `summary.json` per task (model config, measured pass@1 / pass@16 / coverage, and
how each base was trained: the package's own checkpoints, or Latin and subset bases resumed with 2M
examples). The full `tiny-passk-tasks/` package (2.3 GB of SFT checkpoints and resume state) is
gitignored; `envs/tiny_tasks/tasks.py` is a verbatim copy of its task code. Phase 3 result JSONs record
the bases' original paths inside that package; the files are byte-identical. `scripts/check_tiny_bases.py` checks
the ported envs against the package's own numbers; all 7 shipped bases match within noise.

## Caveats

- **Strong-base table: one RL seed.** Its ± covers evaluation noise only. The weak-base table uses SE
  over 3 seeds, which is itself rough with 2 degrees of freedom.
- **Ceiling.** On the strong base the best methods land at about the base model's own diversity (≈2.7
  matched-accuracy paths), and pass@128 is at about 0.98, so it can't rank the top methods or show pass@k
  gains. The weak base doesn't have this problem.
- Distinct paths is close to what the novelty bonus optimizes, so it may overstate that method. Coverage
  and KL(U‖P) are exact and don't share that bias. On graphs canonical = the path itself (no aliasing).
- Graph solution sets are small (median 1–2 paths per pair, max 26), so "distinct" saturates quickly.

## Next

See PLAN.md: base-quality and bonus-strength sweeps (queued), soft Q tuned for final-answer rewards.

## Layout

```
train.py                 entry point: SFT base (or load --base_ckpt), RL with any method flag, eval
core/model.py            GPT with a KV-cached sampler (loads the original checkpoints unchanged)
core/rl.py               RL loop and every method flag; --seed builds the env, --rl_seed seeds RL
core/bonuses.py          novelty, LOO-EigenScore (batched), head gradients, fake reward, unlikeliness, PKPO
core/eval.py             pass@k, distinct correct (canonical), coverage, exact KL to uniform / P(valid)
envs/base.py             environment interface (prompt, verify, canonical, solutions, sft_example, distance)
envs/graph_paths/        graph env; legacy/ holds the original single-file script, its tools and run_all.sh
envs/tiny_tasks/         3-SAT, subset sum, Latin square, N-queens (task code copied from tiny-passk-tasks)
scripts/sweep.py         method x RL-seed sweeps as a parallel process pool (CPU or inside one gpuq job)
scripts/summarize_sweep.py  mean and SE over seeds, wins at 3 SE vs GRPO -> <sweep>/summary.md, .png
scripts/parity.py        new code vs a saved legacy result, paired by problem
scripts/bench.py         per-part timings (sampling, update, eval) on CPU or GPU
scripts/phase3.sh        run a list of sweeps ($SWEEPS) one after another; DEVICE=cuda (in a gpuq job) or cpu
scripts/check_tiny_bases.py  ported tiny-task envs vs the package's own base numbers
results/report/          partial-results page: build_data.py + template -> partial_results.html (render.sh)
checkpoints/             graph bases base1.pt (strong), weak0.pt (weak) + cached base evals;
                         tiny/<task>/passNN.pt the tiny-task bases at several pass@1 levels
results/                 legacy run1*/run2 JSONs; one folder per sweep
tests/                   vectorized bonuses == reference loops
```

Example: `python3 train.py --env graph_paths --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3
--rl_lr 3e-4 --base_ckpt checkpoints/base1.pt --novelty 0.5 --rl_seed 1 --out results/x.json`.
Unknown `--key value` flags go to the environment constructor.

Requires `torch`, `numpy`, `matplotlib`. Run from the repo root. Uses CUDA when available (`--device cpu` to force CPU).
