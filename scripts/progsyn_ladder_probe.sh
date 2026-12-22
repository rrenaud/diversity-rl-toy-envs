#!/usr/bin/env bash
# gpuq payload: which knob lifts the progsyn base past the ~12% held-out pass@1 plateau of the d128/L3 ladder?
# Three short ladders (24k SFT steps, saves at 8k/16k) in parallel: wider SFT pool, bigger model, both.
set -uo pipefail
cd "$(dirname "$0")/.."
export STEPS=${STEPS:-24000} SAVE=${SAVE:-8000,16000}
rc=0
bash scripts/progsyn_ladder.sh checkpoints/progsyn/probe_pool --sft_pool all > logs/probe_pool.log 2>&1 &
bash scripts/progsyn_ladder.sh checkpoints/progsyn/probe_big --d 256 --layers 6 > logs/probe_big.log 2>&1 &
bash scripts/progsyn_ladder.sh checkpoints/progsyn/probe_poolbig --sft_pool all --d 256 --layers 6 > logs/probe_poolbig.log 2>&1 &
for j in $(jobs -p); do wait $j || rc=1; done
grep -H -E "^s[0-9]+ \[base\] heldout|DONE" logs/probe_*.log | cut -c1-90
echo "PROBE DONE rc=$rc"; exit $rc
