#!/usr/bin/env bash
# gpuq payload: re-run the whole project against the standing baseline, GRPO + KL tuned with pass@1 at most
# 2 points below GRPO (scripts/pick_kl.py). Per base in sweep.TUNEDKL_BASES: KL grid -> pick (RL split) ->
# methods on the tuned KL (<dir>_kl, reference grpo = tuned-KL runs) -> summary. Then StS extras and plots.
# Resumable: finished runs are skipped; a with-KL dir made under a different KL is moved to <dir>_kl_stale_kl<v>.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cuda}; TH=${TH:-2}
rc=0
# SUITE=core|backup|all (default all): which bases to run; see CORE_BASES in scripts/sweep.py.
SUITE=${SUITE:-all}
bases=$($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; S={'core': sweep.CORE_BASES, 'backup': sweep.BACKUP_BASES}.get('$SUITE'); print(' '.join(f'{n}:{o}' for n,_,o in sweep.SUITE_ORDERED if S is None or n in S))")
for no in $bases; do
  n=${no%%:*}; d=${no#*:}
  par=6; case $n in sts_*) par=4;; esac
  if [ $(ls $d/grpo_s[0-9].json 2>/dev/null | wc -l) -lt 3 ]; then echo "== skip $n: no plain-GRPO runs in $d"; continue; fi
  echo "== $n ($d)"
  $PY scripts/sweep.py kl_$n --device $DEV --parallel $par --threads $TH || rc=1
  $PY scripts/pick_kl.py $d || { rc=1; continue; }
  $PY scripts/sweep.py onkl_$n --device $DEV --parallel $par --threads $TH || rc=1
  $PY scripts/summarize_sweep.py ${d}_kl > /dev/null || rc=1
done
echo "== sts_onkl_x_mid"
$PY scripts/sweep.py sts_onkl_x_mid --device $DEV --parallel 4 --threads $TH || rc=1
$PY scripts/summarize_sweep.py results/sts/lethal_mid_kl > /dev/null || rc=1
$PY scripts/plot_sts_passk.py && $PY scripts/plot_kl_frontier.py && $PY scripts/kl_frontier_gaps.py > results/sts/kl_frontier_gaps.txt || rc=1
echo "TUNEDKL PROJECT DONE rc=$rc"
exit $rc
