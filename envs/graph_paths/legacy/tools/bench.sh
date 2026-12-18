C="--n_nodes 200 --edge_p 0.03 --min_dist 3 --sft_frac 0.25 --rl_steps 40 --rl_lr 3e-4 --base_ckpt checkpoints/base1.pt --max_eval_problems 1 --n_eval 1"
for cfg in "grpo|" "novelty|--novelty 0.5" "eigen_base|--eigen 0.5" "eigen_policy|--eigen 0.5 --eigen_src policy" "fake|--fake 1.0" "graddiv|--grad_div 0.5 --grad_div_add" "qlearn|--algo q --q_reward 12"; do
  name=${cfg%%|*}; flags=${cfg#*|}
  s=$(date +%s.%N); python3 envs/graph_paths/legacy/passk_graph.py $C $flags --out /tmp/bench.json >/dev/null 2>&1; e=$(date +%s.%N)
  echo "$name $(echo "$e - $s" | bc)"
done
