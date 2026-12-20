#!/usr/bin/env bash
# Phase 6: train graph-paths bases with longer SFT on the weak-base task setup (one at a time, so parallel RL runs
# never race to train the same base), cache their evals, then run the method sweep at each.
set -e
cd "$(dirname "$0")/.."
PY=$HOME/envs/pytorch/bin/python
STEPS=${STEPS:-"3000 6000 12000 24000"}
for n in $STEPS; do
  echo "== SFT $n steps $(date)"
  $PY train.py --env graph_paths --n_nodes 200 --edge_p 0.03 --sft_frac 0.1 --min_dist 4 --sft_steps $n \
     --n_eval 512 --max_eval_problems 400 --base_ckpt checkpoints/graph/weak_s$n.pt --sft_only --device cuda
done
SWEEPS="$(for n in $STEPS; do printf 'phase6_graph_s%s ' $n; done)" exec bash scripts/phase3.sh "$@"
