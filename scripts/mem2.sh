#!/usr/bin/env bash
# gpuq payload: memorization due diligence, Phase 2 (PLAN_memorization.md), non-progsyn bases; sweeps in MEM2_SWEEPS.
#   scripts/mem2.sh core     core suite: every method on the val-picked KL, latin_p60 with a 1,000-prompt pool, and the
#                            matched-exposure arms (queens_p23, graph_s24000)
#   scripts/mem2.sh backup   the other bases: KL grid + pick on val; methods re-run only where the pick differs from the
#                            older RL-split pick (otherwise the older <dir>_kl method runs stand)
# MEM2_SMOKE=1: 3 RL steps, 16 samples, 20 problems, writes results/mem_smoke. Resumable: finished runs are skipped.
# A cell whose KL grid had failures is not picked (pick_kl would fall back to KL 0).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cuda}; TH=${TH:-2}; SUITE=${1:?core or backup}; ONLY=${ONLY:-}   # ONLY="base base": subset of the suite
rc=0
q() { $PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; $1"; }
par() { case $1 in sts_*) echo ${PAR:-4};; *) echo ${PAR:-6};; esac; }   # peak memory on a 24 GB card
sw() { local p=$1; shift; echo "== $1 $(date +%T)"; $PY scripts/sweep.py "$1" --device $DEV --parallel $p --threads $TH; }
bases=$(q "S=sweep.CORE_BASES if '$SUITE'=='core' else sweep.BACKUP_BASES; O='$ONLY'.split(); print(' '.join(n for n in sweep.MEM2_BASES if n in S and (not O or n in O)))")
[ -n "$bases" ] || { echo "no bases for $SUITE"; exit 2; }
echo "bases: $bases"

cell() {   # base cell sweep-suffix
  local b=$1 d=$2 s=$3 P; P=$(par $b)
  if ! sw $P mem2_kl_$s; then rc=1; echo "mem2_kl_$s had failures: not picking"; return; fi
  $PY scripts/pick_kl.py $d --split val || { rc=1; return; }
  if [ $SUITE = backup ] && [ "$(q "print(sweep.tuned_kl('$d') == sweep.tuned_kl(sweep.MEM2_BASES['$b'][1]))")" = True ]; then
    echo "$b: same KL as the RL-split pick, older method runs stand"
  else
    sw $P mem2_onkl_$s || rc=1
  fi
}

root=$(q "print(sweep.MEM2_ROOT)")
for b in $bases; do
  # base eval once (cached next to the checkpoint), so parallel runs don't each repeat it
  $PY train.py $(q "print(sweep.MEM2_BASES['$b'][0])") --device $DEV --threads $TH --sft_only --out /dev/null > /dev/null || { rc=1; echo "base eval failed: $b"; continue; }
  cell $b $root/$b/full $b
  if [ $SUITE = core ]; then
    for p in $(q "print(sweep.MEM2_POOLS.get('$b', ''))"); do cell $b $root/$b/p$p ${b}_p$p; done
    for n in $(q "print(sweep.MEM2_STEPS.get('$b', ''))"); do
      sw $(par $b) mem2_s_$b || rc=1
      sw $(par $b) mem2_skl_$b || rc=1
    done
  fi
  for d in $root/$b/*; do
    [ -n "$(ls $d/grpo_s*.json 2>/dev/null)" ] && { $PY scripts/summarize_sweep.py $d > /dev/null || rc=1; }
  done
done
echo "MEM2 $SUITE DONE rc=$rc"
exit $rc
