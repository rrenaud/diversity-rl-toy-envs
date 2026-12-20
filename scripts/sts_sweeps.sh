#!/usr/bin/env bash
# All StS lethal RL sweeps (PLAN.md step 5), middle rung first. Resumable: finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cpu}; PAR=${PAR:-14}; TH=${TH:-2}
rc=0
for s in sts_p3_mid sts_alias sts_p5 sts_p3_lo sts_p3_hi; do
  echo "== $s"; $PY scripts/sweep.py $s --device $DEV --parallel $PAR --threads $TH || rc=1
done
for d in results/sts/lethal_lo results/sts/lethal_mid results/sts/lethal_hi; do
  $PY scripts/summarize_sweep.py $d > /dev/null || rc=1
done
exit $rc
