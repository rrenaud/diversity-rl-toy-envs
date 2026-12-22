#!/usr/bin/env bash
# gpuq payload: distill big_s96000 (d256/L6) into d128/L3 students vs ground-truth SFT, all in parallel,
# then train.py's cached --sft_only eval (n=N_EVAL, MAX_PROBS held-out + RL specs) of every save.
#   env: STEPS (64000) SAVE (8000,16000,24000,32000,48000) N_EVAL (512) MAX_PROBS (400) DIR (checkpoints/progsyn/distill)
#        TAG (log prefix, default distill)
set -uo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-$HOME/envs/pytorch/bin/python}
export STEPS=${STEPS:-64000} SAVE=${SAVE:-8000,16000,24000,32000,48000} N_EVAL=${N_EVAL:-512} MAX_PROBS=${MAX_PROBS:-400}
DIR=${DIR:-checkpoints/progsyn/distill}; TAG=${TAG:-distill}
mkdir -p $DIR logs
EVAL="--env progsyn --sft_pool all --device cuda --n_eval $N_EVAL --max_eval_problems $MAX_PROBS --sft_only --out /dev/null"

run_kd() {   # name mode pool
  local name=$1 mode=$2 pool=$3 log=logs/${TAG}_$1.log
  $PY scripts/progsyn_distill.py --mode $mode --pool $pool --stem $DIR/$name --steps $STEPS --save_at $SAVE > $log 2>&1 || return 1
  for n in ${SAVE//,/ } $STEPS; do
    $PY train.py $EVAL --base_ckpt $DIR/${name}_s${n}.pt 2>&1 | { grep '^\[base\]' || echo "(cached)"; } | sed "s/^/s$n /" >> $log
    [ ${PIPESTATUS[0]} -eq 0 ] || return 1
  done
  echo "$name DONE" >> $log
}

rc=0
# A: ground-truth SFT through train.py itself (same seed as probe_pool, so its first 24k steps replay it)
bash scripts/progsyn_ladder.sh $DIR/${TAG}_gt --sft_pool all > logs/${TAG}_gt.log 2>&1 &
run_kd seqkd    seqkd    all    &
run_kd tokkd    tokkd    all    &
run_kd tokkdgt  tokkd_gt all    &
run_kd seqkd_rl seqkd    all+rl &
run_kd tokkd_rl tokkd    all+rl &
for j in $(jobs -p); do wait $j || rc=1; done
grep -H -E "heldout|DONE" logs/${TAG}_*.log | cut -c1-110
echo "DISTILL ALL DONE rc=$rc"; exit $rc
