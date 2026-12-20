#!/usr/bin/env bash
# Baseline = GRPO + tuned KL. Per rung: KL grid -> pick_kl.py (RL split) -> diversity methods on top of the tuned KL.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cpu}; PAR=${PAR:-14}; TH=${TH:-2}
rc=0
$PY scripts/sweep.py sts_softq_scale --device $DEV --parallel $PAR --threads $TH || rc=1
for r in mid lo hi; do
  echo "== KL grid $r"; $PY scripts/sweep.py sts_kl_$r --device $DEV --parallel $PAR --threads $TH || rc=1
  $PY scripts/pick_kl.py results/sts/lethal_$r || { rc=1; continue; }
done
for r in mid lo hi; do
  echo "== methods on tuned KL, $r"; $PY scripts/sweep.py sts_onkl_$r --device $DEV --parallel $PAR --threads $TH || rc=1
  $PY scripts/summarize_sweep.py results/sts/lethal_${r}_kl > /dev/null || rc=1
done
exit $rc
