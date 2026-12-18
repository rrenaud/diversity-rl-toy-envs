#!/usr/bin/env bash
# Phase 3: every method x 3 RL seeds on the four tiny tasks (plus soft Q on the weak graph base), one GPU.
# Extra args go to each sweep.py call (e.g. --seeds 0 --only grpo,softq for a smoke test).
set -e
cd "$(dirname "$0")/.."
PY=$HOME/envs/pytorch/bin/python
for sw in ${SWEEPS:-phase3_sat phase3_subset phase3_latin phase3_queens phase3_graph_softq}; do
  echo "== $sw $(date)"
  $PY scripts/sweep.py $sw --device cuda --parallel 4 "$@"
done
echo done
