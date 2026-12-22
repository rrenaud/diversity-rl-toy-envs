"""Markdown table of the cached held-out evals (n=512, 400 specs) for the distillation experiment + references.
  python scripts/progsyn_distill_table.py > results/progsyn/distill/table.md   (also writes summary.json)"""
import glob, json, os, re

D = "checkpoints/progsyn"
SUF = ".eval_n512_m400_heldout+rl.json"
ROWS = [  # (label, glob of checkpoints)
    ("teacher big d256/L6 (pool all)", f"{D}/big_s96000.pt"),
    ("ref: d128/L3 GT SFT, pool split (ladder)", f"{D}/ladder_s*.pt"),
    ("ref: d128/L3 GT SFT, pool all (probe_pool)", f"{D}/probe_pool_s*.pt"),
    ("A: GT SFT, pool all", f"{D}/distill/distill_gt_s*.pt"),
    ("tokKD on GT seqs, pool all", f"{D}/distill/tokkdgt_s*.pt"),
    ("seqKD (teacher samples), pool all", f"{D}/distill/seqkd_s*.pt"),
    ("tokKD (teacher samples), pool all", f"{D}/distill/tokkd_s*.pt"),
    ("seqKD, pool all+RL specs (unlabeled)", f"{D}/distill/seqkd_rl_s*.pt"),
    ("tokKD, pool all+RL specs (unlabeled)", f"{D}/distill/tokkd_rl_s*.pt"),
]
COLS = [("p@1", lambda s: s["passk"]["1"]), ("p@64", lambda s: s["passk"]["64"]), ("p@512", lambda s: s["passk"]["512"]),
        ("exact p@1", lambda s: s["exact_pass1"]), ("sem cov", lambda s: s["coverage"]),
        ("KL(U||P)", lambda s: s["kl_uniform"]), ("eff sols", lambda s: s["eff_solutions"]),
        ("gen_p@512", lambda s: s["gen_p@512"]), ("syn_cov", lambda s: s["syn_cov"]),
        ("spell/func", lambda s: s["spell_per_func"]), ("syn_kl", lambda s: s["syn_kl"])]

out = {}
print("| condition | step | " + " | ".join(c for c, _ in COLS) + " |")
print("|---|---:|" + "---:|" * len(COLS))
for label, pat in ROWS:
    cks = [p[:-len(SUF)] for p in glob.glob(pat + SUF)]   # from the cached evals: most weights are not in git
    cks.sort(key=lambda p: int(re.search(r"_s(\d+)\.pt$", p).group(1)))
    for ck in cks:
        s = json.load(open(ck + SUF))["heldout"]["summary"]
        step = int(re.search(r"_s(\d+)\.pt$", ck).group(1))
        vals = [f(s) for _, f in COLS]
        out.setdefault(label, {})[step] = dict(zip([c for c, _ in COLS], vals))
        print(f"| {label} | {step // 1000}k | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
os.makedirs("results/progsyn/distill", exist_ok=True)
json.dump(out, open("results/progsyn/distill/summary.json", "w"), indent=1)
