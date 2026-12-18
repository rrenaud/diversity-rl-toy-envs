import sys, torch, numpy as np, random, copy
sys.argv = ["x","--n_nodes","200","--edge_p","0.03","--min_dist","3","--sft_frac","0.25","--sft_steps","0","--rl_steps","0","--max_eval_problems","1","--n_eval","1"]
src = open("envs/graph_paths/legacy/passk_graph.py").read()
exec(src.split("# ---------------- stage 1: SFT")[0])
model = GPT(); model.load_state_dict(torch.load("checkpoints/base1.pt", weights_only=False)["model"]); model.eval()
base_model = model
exec("EMB_MU = None\n" + src.split("EMB_MU = None\n")[1].split("def novelty_bonus")[0])
exec("def novelty_bonus" + src.split("def novelty_bonus")[1].split("# ---------------- stage 2")[0].split("\n\nif cached")[0])
G = 8; eb, nb, uniq = [], [], []
for (s, t) in random.Random(1).sample(B, 96):
    prompts = [(s, t)] * G
    gens = sample(model, prompts)
    r = torch.tensor([[verify(s, t, g) for g in gens]])
    e = loo_eigen_bonus(prompts, gens, r)[0]; n = novelty_bonus(prompts, gens, r)[0]
    ok = (r[0] > 0).nonzero().flatten().tolist()
    if len(ok) < 2: continue
    paths = [tuple(gens[i]) for i in ok]
    for jj, i in enumerate(ok):
        eb.append(e[i].item()); nb.append(n[i].item()); uniq.append(paths.count(paths[jj]) == 1)
eb, nb, uniq = map(np.array, (eb, nb, uniq))
print(f"eigen bonus: unique-path {eb[uniq].mean():.3f} (n={uniq.sum()})  duplicated {eb[~uniq].mean():.3f} (n={(~uniq).sum()})")
print(f"novelty bonus: unique-path {nb[uniq].mean():.3f}  duplicated {nb[~uniq].mean():.3f}")
print(f"corr(eigen, novelty) = {np.corrcoef(eb, nb)[0,1]:.3f}")
