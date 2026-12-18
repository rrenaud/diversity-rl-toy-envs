import sys, torch, numpy as np
sys.argv = ["x","--n_nodes","200","--edge_p","0.03","--min_dist","3","--sft_frac","0.25","--sft_steps","0","--rl_steps","0","--base_ckpt","checkpoints/base1.pt","--max_eval_problems","1","--n_eval","1"]
src = open("envs/graph_paths/legacy/passk_graph.py").read().split("# ---------------- stage 1: SFT")[0]
exec(src)
model = GPT()
ck = torch.load("checkpoints/base1.pt", weights_only=False); model.load_state_dict(ck["model"]); model.eval()
feas, edge_dead, nonedge = [], [], []
with torch.no_grad():
    for s,t in C[:200]:
        lg = model(torch.tensor([[s,t,s]]))[0,-1].numpy()
        for v in range(V):
            if v < N and adj[s,v] and (v==t or reach[v,t]): feas.append(lg[v])
            elif v < N and adj[s,v]: edge_dead.append(lg[v])
            else: nonedge.append(lg[v])
for n,a in [("feasible",feas),("edge->deadend",edge_dead),("non-edge/EOS",nonedge)]:
    a=np.array(a); print(f"{n:15s} mean {a.mean():6.2f} p5 {np.percentile(a,5):6.2f} p95 {np.percentile(a,95):6.2f}")
