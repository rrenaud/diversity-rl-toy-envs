#!/usr/bin/env bash
# Phase 3 on CPU (when the GPU queue is long): same sweeps, 12 runs at a time, 2 threads each.
set -e
cd "$(dirname "$0")/.."
PY=$HOME/envs/pytorch/bin/python
for sw in ${SWEEPS:-phase3_sat phase3_subset phase3_latin phase3_queens}; do
  echo "== $sw $(date)"
  $PY scripts/sweep.py $sw --device cpu --parallel 12 --threads 2 "$@"
done
echo done
