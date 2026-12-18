import sys, torch, numpy as np, random
sys.argv = ["x","--n_nodes","200","--edge_p","0.03","--min_dist","3","--sft_frac","0.25","--sft_steps","0","--rl_steps","0","--max_eval_problems","1","--n_eval","1"]
exec(open("envs/graph_paths/legacy/passk_graph.py").read().split("# ---------------- stage 1: SFT")[0])
model = GPT(); model.load_state_dict(torch.load("checkpoints/base1.pt", weights_only=False)["model"])
G = 8; rows = []
for (s, t) in random.Random(1).sample(B, 64):
    prompts = [(s, t)] * G
    gens = sample(model, prompts)
    r = torch.tensor([verify(s, t, g) for g in gens])
    x = pad([[s, t, s] + g for g in gens])
    with torch.no_grad():
        logits, hid = model(x[:, :-1], return_hidden=True)
        m = torch.zeros(x.shape[0], x.shape[1] - 1)
        for i, g in enumerate(gens): m[i, 2:2 + len(g)] = 1
        resid = F.one_hot(x[:, 1:].clamp(max=V - 1), V).float() - logits.softmax(-1)
        gv = torch.einsum("btv,btd->bvd", resid * m[..., None], hid).reshape(G, -1)
    ok = (r > 0).nonzero().flatten().tolist()
    if len(ok) < 3: continue
    gs = gv[ok]; loo = (gs.sum(0, keepdim=True) - gs) / (len(ok) - 1)
    d = (1 - F.cosine_similarity(gs, loo, dim=-1)).numpy()
    paths = [tuple(gens[i]) for i in ok]
    for j, pth in enumerate(paths):
        rows.append((d[j], paths.count(pth) == 1))
d = np.array([a for a, _ in rows]); uniq = np.array([b for _, b in rows])
print(f"cos-distance to LOO mean: unique-path rollouts {d[uniq].mean():.4f} (n={uniq.sum()}), duplicated-path rollouts {d[~uniq].mean():.4f} (n={(~uniq).sum()})")
print(f"overall d: median {np.median(d):.4f}, p90 {np.percentile(d,90):.4f}")
