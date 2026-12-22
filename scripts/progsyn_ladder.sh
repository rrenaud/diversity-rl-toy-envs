#!/usr/bin/env bash
# Program-synthesis SFT base ladder (constant LR; the original 8k base used cosine): one SFT run saving checkpoints along the way,
# then a cached --sft_only eval (n=512, 400 held-out + 400 RL specs) of each. Run inside a gpuq reservation.
#   scripts/progsyn_ladder.sh [ckpt_stem] [extra train.py flags, e.g. --d 256 --layers 4]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
STEM=${1:-checkpoints/progsyn/ladder}; shift || true
DEV=${DEV:-cuda}
STEPS=${STEPS:-64000}
SAVE=${SAVE:-2000,4000,8000,12000,16000,24000,32000,48000}
COMMON="--env progsyn --device $DEV --n_eval ${N_EVAL:-512} --max_eval_problems ${MAX_PROBS:-400}"
mkdir -p "$(dirname $STEM)" logs
$PY train.py $COMMON --base_ckpt ${STEM}_s${STEPS}.pt --sft_steps $STEPS --sft_save_at $SAVE --sft_only "$@" \
    --out /dev/null 2>&1 | tee logs/$(basename $STEM)_sft.log
# the final checkpoint is saved as <stem>_s<STEPS>.pt and intermediate ones as <stem>_s<STEPS>_s<N>.pt: rename
for n in ${SAVE//,/ }; do
  if [ -f ${STEM}_s${STEPS}_s${n}.pt ]; then mv ${STEM}_s${STEPS}_s${n}.pt ${STEM}_s${n}.pt; fi
done
for n in ${SAVE//,/ } $STEPS; do
  $PY train.py $COMMON --base_ckpt ${STEM}_s${n}.pt --sft_only "$@" --out /dev/null 2>&1 | { grep '^\[base\]' || echo "(cached: ${STEM}_s${n}.pt.eval*)"; } | sed "s/^/s$n /"
done
echo LADDER DONE
