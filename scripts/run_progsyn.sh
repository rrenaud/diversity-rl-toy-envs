#!/bin/sh
# Program-synthesis env: base model + one RL seed per method. Run from the repo root.
set -e
B=checkpoints/progsyn_base_s8k.pt
[ -f $B ] || python3 run_progsyn.py --sft_steps 8000 --no_rl --base_ckpt $B --out results/progsyn_base_s8k.json
python3 run_progsyn.py --base_ckpt $B --out results/progsyn_grpo.json                                > logs/log_progsyn_grpo.txt 2>&1
python3 run_progsyn.py --base_ckpt $B --novelty 0.5 --nov_level syn --out results/progsyn_nov_syn.json > logs/log_progsyn_nov_syn.txt 2>&1
python3 run_progsyn.py --base_ckpt $B --novelty 0.5 --nov_level sem --out results/progsyn_nov_sem.json > logs/log_progsyn_nov_sem.txt 2>&1
python3 run_progsyn.py --base_ckpt $B --kl 0.05 --out results/progsyn_kl05.json                      > logs/log_progsyn_kl05.txt 2>&1
