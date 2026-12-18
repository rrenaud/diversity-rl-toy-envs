#!/usr/bin/env bash
# Reproduce every saved run (2 CPU cores: ~10 min each; the strong-base checkpoint is
# trained once by the first command and reused). Commands are generated from each result's saved args.
set -e
cd "$(dirname "$0")/../../.."
# GRPO
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --base_ckpt checkpoints/base1.pt --out results/run1.json
# Hard Q-learning (Wang)
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --algo q --q_reward 12.0 --base_ckpt checkpoints/base1.pt --out results/run1_q12.json
# Soft Q-learning
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --algo q --q_reward 12.0 --soft_q --base_ckpt checkpoints/base1.pt --out results/run1_softq.json
# Novelty (edge Jaccard)
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --novelty 0.5 --base_ckpt checkpoints/base1.pt --out results/run1_nov05.json
# Grad-distance weight
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --grad_div 1.0 --base_ckpt checkpoints/base1.pt --out results/run1_gd1.json
# Grad-distance bonus
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --grad_div 0.5 --grad_div_add --base_ckpt checkpoints/base1.pt --out results/run1_gdadd.json
# Fake reward
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --fake 1.0 --base_ckpt checkpoints/base1.pt --out results/run1_fake1.json
# LOO-Eigen, base states
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --eigen 0.5 --base_ckpt checkpoints/base1.pt --out results/run1_eig05.json
# LOO-Eigen, policy states
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --eigen 0.5 --eigen_src policy --base_ckpt checkpoints/base1.pt --out results/run1_eigpol.json
# LOO-Eigen, gradients
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --eigen 0.5 --eigen_src grad --base_ckpt checkpoints/base1.pt --out results/run1_eiggrad.json
# LOO-Eigen grads + fake
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --eigen 0.5 --eigen_src grad --fake 1.0 --base_ckpt checkpoints/base1.pt --out results/run1_eiggrad_fake.json
# PKPO (k 4->1)
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --pkpo_k 4 --pkpo_anneal --base_ckpt checkpoints/base1.pt --out results/run1_pkpo.json
# Unlikeliness
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --unlikely 0.25 --base_ckpt checkpoints/base1.pt --out results/run1_unlikely.json
# UCB counts
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 0.0003 --max_eval_problems 300 --ucb 0.5 --base_ckpt checkpoints/base1.pt --out results/run1_ucb.json
# Weak base (fewer pretraining pairs, longer paths), plain GRPO
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.1 --min_dist 4 --sft_steps 1500 --rl_lr 0.0003 --out results/run2.json
# NSR / W-REINFORCE (diverges to NaN; kept for the record)
python3 envs/graph_paths/legacy/passk_graph.py --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --sft_steps 2000 --rl_lr 0.0003 --max_eval_problems 300 --nsr 0.1 --clip_grad 1.0 --base_ckpt checkpoints/base1.pt --out results/run1_nsr.json || true
python3 envs/graph_paths/legacy/summarize.py
