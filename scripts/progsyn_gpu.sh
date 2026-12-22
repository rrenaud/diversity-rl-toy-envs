#!/usr/bin/env bash
# gpuq payload: program-synthesis env, full method set on the standing baseline (GRPO + tuned KL), per base.
#   scripts/progsyn_gpu.sh [base names from sweep.PROGSYN_BASES; default all]
# Per base: kl_<b> grid -> pick_kl.py (RL split) -> onkl_<b> + onkl_sem_<b> (every method on the tuned KL, <dir>_kl)
# -> p1_<b> (every method on plain GRPO, <dir>) -> summaries. Resumable: finished runs are skipped.
# Superseded as the reference: picking on the RL split rewards memorization. scripts/progsyn_mem.sh picks on val.
# SMOKE=1 only prints the plan (dry runs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cuda}; PAR=${PAR:-8}; TH=${TH:-2}   # PAR=3 for the d256/L6 ladder bases (~6 GB peak each on a 24 GB card)
DRY=""; [ "${SMOKE:-0}" = 1 ] && DRY=--dry_run
bases=$($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; want='$*'.split(); print(' '.join(f'{n}:{o}' for n,_,o in sweep.PROGSYN_BASES if not want or n in want))")
rc=0
sw() { echo "== $1"; $PY scripts/sweep.py "$@" --device $DEV --parallel $PAR --threads $TH $DRY || rc=1; }
for no in $bases; do
  n=${no%%:*}; d=${no#*:}
  sw p1_$n --only grpo                     # the plain-GRPO reference pick_kl needs
  rc0=$rc; rc=0
  sw kl_$n
  # pick only from a complete grid (pick_kl falls back to KL 0 when no KL has all seeds)
  if [ $rc != 0 ]; then echo "kl_$n had failures: not picking a KL for $n"; continue; fi
  rc=$rc0
  if [ -z "$DRY" ]; then $PY scripts/pick_kl.py $d || { rc=1; continue; }; fi
  sw onkl_$n
  sw onkl_sem_$n
  sw p1_$n
  if [ -z "$DRY" ]; then
    $PY scripts/summarize_sweep.py $d > /dev/null || rc=1
    $PY scripts/summarize_sweep.py ${d}_kl > /dev/null || rc=1
  fi
done
echo "PROGSYN GPU DONE rc=$rc"
exit $rc
