#!/bin/bash
# The CPU pilots behind NEXT_STEPS.md: SFT bases, then 300-step RL runs. JOBS=2 single-threaded processes, about 50 minutes.
#   scripts/proto_pilots.sh            -> checkpoints/proto/ (not in git) and results/proto_pilots/
#   python3 scripts/proto_summary.py   -> the tables
cd "$(dirname "$0")/.." || exit 1
export CK=${CK:-checkpoints/proto} OUT=${OUT:-results/proto_pilots} DEV=${DEV:-cpu} OMP_NUM_THREADS=1
JOBS=${JOBS:-2}; mkdir -p "$CK" "$OUT"
sft() { python3 train.py --env "$1" --device "$DEV" --threads 1 --sft_steps "$2" --sft_log_every 1000 --base_ckpt "$CK/$1.pt" \
  --sft_only --sft_bs 64 --sft_save_at 2000,4000 --n_eval 128 --max_eval_problems 150 --eval_splits heldout > "$OUT/sft_$1.log" 2>&1; }
rl() { local tag=$1 env=$2 ck=$3 seed=$4; shift 4
  python3 train.py --env "$env" --device "$DEV" --threads 1 --base_ckpt "$CK/$ck.pt" --rl_lr 3e-4 --rl_steps 300 --rl_seed "$seed" \
  --n_eval 128 --max_eval_problems 150 --eval_splits heldout --out "$OUT/$tag.json" "$@" > "$OUT/rl_$tag.log" 2>&1; }
export -f sft rl
xargs -P "$JOBS" -L1 bash -c 'sft "$@"' _ <<'JOBS_SFT' || exit 1
mastermind 6000
traces 4000
homotopy 4000
intervals 5000
ctxdag 6000
JOBS_SFT
xargs -P "$JOBS" -L1 bash -c 'rl "$@"' _ <<'JOBS_RL'
mm_cons_0 mastermind mastermind 0
mm_cons_1 mastermind mastermind 1
mm_hid_0 mastermind mastermind 0 --reward hidden
mm_hid_1 mastermind mastermind 1 --reward hidden
mm_kl_0 mastermind mastermind 0 --kl_base 0.1
iv_grpo_0 intervals intervals 0
tr_grpo_0 traces traces_s2000 0
tr_nov_0 traces traces_s2000 0 --novelty 0.5
trs_grpo_0 traces traces 0
trs_nov_0 traces traces 0 --novelty 0.5
ho_grpo_0 homotopy homotopy_s2000 0
ho_class_0 homotopy homotopy_s2000 0 --novelty 0.5 --distance class
dag_grpo_0 ctxdag ctxdag 0
JOBS_RL
