#!/usr/bin/env bash
# gpuq payload: take the StS sweeps over from the CPU jobs and finish everything on the GPU.
#   CPU_JOBS="<cw-job id> ..." scripts/sts_gpu.sh
# 1) stop the CPU cw-jobs (their whole process groups), 2) GPU smoke run, 3) remaining runs of
# sts_sweeps.sh (plain-GRPO comparisons) and sts_kl_stage.sh (tuned-KL baseline). Finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/envs/pytorch/bin/python}
for j in ${CPU_JOBS:-}; do
  f=$HOME/.local/state/claude-jobs/$j.json
  pg=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['wrapper_pid'] if d.get('ended_at') is None else '')" "$f")
  if [ -n "$pg" ]; then echo "stopping CPU job $j (pgid $pg)"; kill -TERM -- -$pg 2>/dev/null || true; fi
done
sleep 15
for j in ${CPU_JOBS:-}; do
  pg=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['wrapper_pid'])" "$HOME/.local/state/claude-jobs/$j.json")
  kill -KILL -- -$pg 2>/dev/null || true
done
rm -f results/sts/*/*.json.tmp
nvidia-smi --query-gpu=name,memory.used --format=csv
OUT=${GPUQ_RUN_DIR:-/tmp}/smoke
mkdir -p "$OUT"
$PY train.py --env sts_puzzles --device cuda --base_ckpt checkpoints/sts/lethal_s2000.pt --rl_steps 10 --kl_base 0.05 \
    --novelty 0.5 --n_eval 16 --max_eval_problems 20 --out $OUT/smoke.json > $OUT/smoke.log 2>&1 \
  || { echo "GPU smoke failed"; tail -20 $OUT/smoke.log; exit 1; }
echo "GPU smoke ok: $(grep timing $OUT/smoke.log)"
export DEV=cuda PAR=${PAR:-4} TH=${TH:-2}   # 8 OOMed a 24 GB card (eval peaks ~3.8 GB per run)
rc=0
scripts/sts_sweeps.sh || rc=1
scripts/sts_kl_stage.sh || rc=1
echo "STS GPU DONE rc=$rc"
exit $rc
