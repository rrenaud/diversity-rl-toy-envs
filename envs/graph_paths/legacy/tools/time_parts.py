import sys, time, torch, random
sys.argv = ["x","--n_nodes","200","--edge_p","0.03","--min_dist","3","--sft_frac","0.25","--sft_steps","0","--rl_steps","0","--max_eval_problems","1","--n_eval","1"]
exec(open("envs/graph_paths/legacy/passk_graph.py").read().split("# ---------------- stage 1: SFT")[0])
model = GPT(); model.load_state_dict(torch.load("checkpoints/base1.pt", weights_only=False)["model"])
base = GPT(); base.load_state_dict(model.state_dict()); base.eval()
prompts = [pq for pq in random.Random(0).sample(B, 32) for _ in range(8)]
def tm(f, reps=10):
    f(); t = time.perf_counter()
    for _ in range(reps): out = f()
    return (time.perf_counter() - t) / reps * 1000, out
t_samp, gens = tm(lambda: sample(model, prompts))
x = pad([[s, t, s] + g for (s, t), g in zip(prompts, gens)])
def train_fb():
    model.train(); lg = model(x[:, :-1]); lg.logsumexp(-1).sum().backward(); model.zero_grad()
t_train, _ = tm(train_fb)
def prefill():
    with torch.no_grad(): return base(x, return_hidden=True)
t_pre, _ = tm(prefill)
print(f"batch 256 rollouts, seq len {x.shape[1]}, mean gen len {sum(map(len,gens))/len(gens):.1f}")
print(f"sampling (no KV cache): {t_samp:6.1f} ms")
print(f"train fwd+bwd:          {t_train:6.1f} ms")
print(f"base-model prefill:     {t_pre:6.1f} ms  -> {100*t_pre/(t_samp+t_train):.0f}% of sample+train")
