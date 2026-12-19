#!/usr/bin/env bash
# Thicket vs single vs clones on the toy envs, inside one gpuq job: GPU smoke of every env x arm, then the sweep.
set -e
cd "$(dirname "$0")/.."
PY=$HOME/envs/pytorch/bin/python
echo "== smoke $(date)"
$PY scripts/thicket_sweep.py --smoke --device cuda --parallel 6 "$@"
echo "== sweep $(date)"
$PY scripts/thicket_sweep.py --device cuda --parallel 6 "$@"
echo THICKET_SWEEP_OK
