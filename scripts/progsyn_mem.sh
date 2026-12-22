#!/usr/bin/env bash
# gpuq payload: memorization due diligence, Phase 1 (PLAN_memorization.md), progsyn only.
#   1. base evals with the val split (cached next to each checkpoint)
#   2. per cell (base x RL pool): plain GRPO + KL grid -> pick_kl.py --split val -> methods on that KL
#   3. matched exposure (pool 1,074, 100 RL steps) on the p1074 cell's val-tuned KL
#   4. summaries (summary.md per dir, with the memorization gap column)
# Resumable: finished runs are skipped. A cell whose KL grid had failures is not picked (pick_kl would fall back to 0).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cuda}; TH=${TH:-2}
rc=0
par() { case $1 in progsyn_p08_0.6m) echo 8;; *) echo 3;; esac; }   # d256/L6 bases peak ~6 GB per run on a 24 GB card
sw() { local p=$1; shift; echo "== $1"; $PY scripts/sweep.py "$@" --device $DEV --parallel $p --threads $TH; }
cells=$($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; print(' '.join(f'{b}:{p}' for b,p in sweep.MEM_CELLS))")

for b in progsyn_p08_0.6m progsyn_p15_4.8m progsyn_p32_4.8m progsyn_p46_4.8m; do
  ck=$($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; t=sweep.MEM_BASES['$b'].split(); print(t[t.index('--base_ckpt')+1])")
  $PY train.py --env progsyn --n_eval 512 --max_eval_problems 400 --eval_splits heldout,rl,val --base_ckpt $ck \
      --device $DEV --sft_only --out /dev/null > /dev/null || rc=1
done

for bp in $cells; do
  b=${bp%%:*}; p=${bp#*:}; d=results/progsyn_mem/$b/p$p; P=$(par $b)
  if ! sw $P mem_kl_${b}_p$p; then rc=1; echo "mem_kl_${b}_p$p had failures: not picking"; continue; fi
  $PY scripts/pick_kl.py $d --split val || { rc=1; continue; }
  sw $P mem_onkl_${b}_p$p || rc=1
done

for b in progsyn_p08_0.6m progsyn_p32_4.8m; do
  P=$(par $b)
  sw $P mem_s100_$b || rc=1
  sw $P mem_s100kl_$b || rc=1
done

for d in results/progsyn_mem/*/p*; do
  [ -d "$d" ] && [ -n "$(ls $d/grpo_s*.json 2>/dev/null)" ] && { $PY scripts/summarize_sweep.py $d > /dev/null || rc=1; }
done
echo "PROGSYN MEM DONE rc=$rc"
exit $rc
