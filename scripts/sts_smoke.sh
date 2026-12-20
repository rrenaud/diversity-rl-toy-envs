#!/usr/bin/env bash
# End-to-end CPU smoke test of the StS pipeline at tiny scale (envs/sts_puzzles/PLAN.md step 4):
# pool build -> SFT 200 steps -> --sft_only eval -> 10 RL steps per method -> summary. Fails on any non-zero exit.
#   scripts/sts_smoke.sh [workdir]     (default: a fresh temp dir)
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:-$(mktemp -d)}
PY=${PY:-python}
DATA=$W/data
mkdir -p "$W/out/logs"
if [ ! -f "$DATA/meta.json" ]; then
  $PY -m envs.sts_puzzles.build_dataset --sft 2000 --rl 200 --heldout 40 --workers 16 --out "$DATA" > "$W/build.log"
fi
COMMON="--env sts_puzzles --data $DATA --device cpu --threads 4 --n_eval 16 --max_eval_problems 20 --rl_lr 3e-4"
CK=$W/ck/lethal.pt
$PY train.py $COMMON --base_ckpt $CK --sft_steps 200 --sft_save_at 100 --sft_log_every 50 --sft_only --out $W/sft.json > $W/sft.log
test -f $W/ck/lethal_s100.pt && test -f $CK
$PY train.py $COMMON --base_ckpt $W/ck/lethal_s100.pt --sft_only --out $W/sft100.json > $W/sft100.log
declare -A M=(
  [grpo]="" [novelty]="--novelty 0.5" [novelty_core]="--novelty 0.5 --distance core"
  [eiggrad]="--eigen 0.5 --eigen_src grad" [eigbase]="--eigen 0.5" [unlikely]="--unlikely 0.25"
  [fake]="--fake 1.0" [softq]="--algo q --soft_q --q_reward 12.0" [kl0.05]="--kl_base 0.05"
)
for m in "${!M[@]}"; do
  $PY train.py $COMMON --base_ckpt $CK --rl_steps 10 --rl_prompts 8 ${M[$m]} --rl_seed 0 \
      --out $W/out/${m}_s0.json > $W/out/logs/${m}_s0.log 2>&1 || { echo "FAIL $m"; tail -20 $W/out/logs/${m}_s0.log; exit 1; }
  echo "ok $m"
done
$PY - "$W/out" <<'EOF'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    s = d["rl"]["heldout"]["summary"]
    need = ["coverage", "cov_seq", "cov_multiset", "pad_rate", "distinct1", "distinct2", "pair_edit"]
    missing = [k for k in need if k not in s]
    assert not missing, (f, missing)
    print(f.split("/")[-1], " ".join(f"{k}={s[k]:.3f}" for k in need), f"p@1={s['passk']['1']:.3f}")
EOF
$PY scripts/summarize_sweep.py $W/out > $W/summary.log
echo "SMOKE OK: $W"
