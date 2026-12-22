#!/usr/bin/env bash
# gpuq payload: distillation experiment G (PLAN_distillation.md), sweeps in scripts/sweep.py (G_SWEEPS).
#   1. RL-trained teacher: plain GRPO on progsyn_p32_4.8m (big_s24000), seed 0, --save_model
#   2. in the background: token-KD and seq-KD d128/L3 students of that teacher and of its SFT parent (64k steps),
#      each followed by a cached base eval on heldout,rl,val
#   3. meanwhile G1: per base, GRPO + KL grid -> pick_kl.py --split val -> methods on that KL
#   4. after the students finish, the same for the four G2 bases; then summaries
# SMOKE=1: tiny everything (300 distill steps, 3 RL steps, n_eval 16), writes *_smoke dirs. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
DEV=${DEV:-cuda}; TH=${TH:-2}; PAR=${PAR:-8}
if [ "${SMOKE:-0}" = 1 ]; then
  export PROGSYN_G_SMOKE=1; STEPS=300; SAVE=100; EV="--n_eval 16 --max_eval_problems 20"; RLX="--rl_steps 3"; SFX=_smoke
else
  STEPS=64000; SAVE=32000; EV="--n_eval 512 --max_eval_problems 400"; RLX=""; SFX=""
fi
CK=checkpoints/progsyn/g2$SFX; OUT=results/progsyn_g$SFX
mkdir -p $CK $OUT logs
rc=0
EVAL="--env progsyn --eval_splits heldout,rl,val --device $DEV $EV --sft_only --out /dev/null"
sw() { echo "== $1"; $PY scripts/sweep.py "$1" --device $DEV --parallel $PAR --threads $TH; }

# 1. teacher
T=$CK/teacher_grpo.pt
if [ ! -f $T ]; then
  $PY train.py --env progsyn --rl_lr 3e-4 $EV --eval_splits heldout,rl,val --base_ckpt checkpoints/progsyn/big_s24000.pt \
      $RLX --rl_seed 0 --device $DEV --threads $TH --save_model $T --out $OUT/teacher_grpo.json \
      > logs/g2_teacher$SFX.log 2>&1 || { echo "teacher failed"; exit 1; }
fi
echo "teacher done: $T"

# 2. students (background)
student() {   # mode teacher-tag teacher-ckpt
  local name=${1}_$2 log=logs/g2_${1}_$2$SFX.log
  if [ ! -f $CK/${name}_final.pt ]; then
    $PY scripts/progsyn_distill.py --mode $1 --pool all --teacher $3 --stem $CK/$name --steps $STEPS --save_at $SAVE \
        --device $DEV > $log 2>&1 || return 1
    cp $CK/${name}_s$STEPS.pt $CK/${name}_final.pt
  fi
  $PY train.py $EVAL --base_ckpt $CK/${name}_final.pt 2>&1 | grep '^\[base\]' >> $log
  [ ${PIPESTATUS[0]} -eq 0 ] || return 1
  echo "$name DONE" >> $log
}
pids=()
for m in tokkd seqkd; do
  student $m sft checkpoints/progsyn/big_s24000.pt & pids+=($!)
  student $m rlt $T & pids+=($!)
done

# 3. G1 while the students train
pipeline() {
  local b=$1 d=$OUT/$1
  for ck in $($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import sweep; print(sweep.G_BASES['$b'])"); do
    $PY train.py $EVAL --base_ckpt $ck > /dev/null 2>&1 || rc=1
  done
  if ! sw g_kl_$b; then rc=1; echo "g_kl_$b had failures: not picking"; return; fi
  $PY scripts/pick_kl.py $d --split val || { rc=1; return; }
  sw g_onkl_$b || rc=1
}
for b in g1_gt g1_tokkd; do pipeline $b; done

# 4. G2
for p in "${pids[@]}"; do wait $p || { rc=1; echo "a student failed"; }; done
for b in g2_tokkd_sft g2_tokkd_rlt g2_seqkd_sft g2_seqkd_rlt; do
  [ -f $CK/${b#g2_}_final.pt ] && pipeline $b || { rc=1; echo "skip $b: no checkpoint"; }
done

for d in $OUT/*/; do
  [ -n "$(ls $d/grpo_s*.json 2>/dev/null)" ] && { $PY scripts/summarize_sweep.py $d > /dev/null || rc=1; }
done
echo "PROGSYN G DONE rc=$rc"
exit $rc
