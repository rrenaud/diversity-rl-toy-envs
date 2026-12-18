#!/usr/bin/env bash
# Run a list of sweeps ($SWEEPS, default: Phase 3 + graph soft Q) one after another.
# DEVICE=cuda (default; run inside one gpuq job, 4 runs at a time) or DEVICE=cpu (12 at a time, 2 threads each).
# Extra args go to each sweep.py call (e.g. --seeds 0 --only grpo,softq for a smoke test).
set -e
cd "$(dirname "$0")/.."
PY=$HOME/envs/pytorch/bin/python
DEVICE=${DEVICE:-cuda}
[ "$DEVICE" = cpu ] && PAR=12 || PAR=4
for sw in ${SWEEPS:-phase3_sat phase3_subset phase3_latin phase3_queens phase3_graph_softq}; do
  echo "== $sw $(date)"
  $PY scripts/sweep.py $sw --device $DEVICE --parallel $PAR --threads 2 "$@"
done
echo done
