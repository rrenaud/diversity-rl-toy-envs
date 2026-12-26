"""Tables from scripts/proto_pilots.sh (held-out). The +- in the last block is SE over problems, not over seeds."""
import json,glob,numpy as np
for f in sorted(glob.glob("results/proto_pilots/*.json")):
    d=json.load(open(f)); print("\n"+f)
    for t in ("base","rl"):
        s=d[t]["heldout"]["summary"]; p=s["passk"]
        g=lambda k:p.get(str(k),p.get(k))
        print(" ",t.ljust(4),*[f"p@{k}={g(k):.3f}" for k in (1,8,32,128)],*[f"{k}={v:.3f}" for k,v in s.items() if not isinstance(v,dict)])
d=json.load(open("results/proto_pilots/iv_grpo_0.json")); n=np.array(d["base"]["heldout"]["n_solutions"])
print("\nintervals by |S|")
for a,b in [(1,1),(2,5),(6,15),(16,50),(51,150),(151,2000)]:
    i=(n>=a)&(n<=b); r=[f"{a}-{b} n={i.sum()}"]
    for t in ("base","rl"):
        h=d[t]["heldout"]; m=lambda k:np.array(h[k])[i]
        r.append(f"{t}: p1={m('correct').mean()/128:.2f} cov={m('coverage').mean():.2f} eff/|S|={np.mean(m('eff_solutions')/n[i]):.3f} eff={m('eff_solutions').mean():.1f} KL={m('kl_uniform').mean():.2f}")
    print("  ".join(r))
# paired SE over problems for mastermind & traces
def pr(f,k):
    d=json.load(open(f)); a,b=[np.array(d[t]["heldout"][k],float) for t in("base","rl")]; x=b-a; x=x[np.isfinite(x)]; return f"{x.mean():+.3f}±{x.std()/len(x)**.5:.3f}"
for f in("results/proto_pilots/mm_cons_0.json","results/proto_pilots/mm_cons_1.json","results/proto_pilots/mm_hid_0.json","results/proto_pilots/mm_hid_1.json","results/proto_pilots/mm_kl_0.json"): print(f,[k+pr(f,k) for k in("hid_p@1","hid_p@8","hid_p@32","cons_cov")])
for f in("results/proto_pilots/tr_grpo_0.json","results/proto_pilots/tr_nov_0.json","results/proto_pilots/trs_grpo_0.json","results/proto_pilots/trs_nov_0.json"): print(f,[k+pr(f,k) for k in("bad_trace","valid_p@1","coverage","distinct")])
