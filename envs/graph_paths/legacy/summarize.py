"""Legacy (single-seed strong-base results). Builds results/summary.md, figures/summary_vs_grpo.png and envs/graph_paths/legacy/run_all.sh from results/*.json.

Every comparison is paired against plain GRPO on the same problems (same base model, same seed).
'distinct|acc' = mean number of distinct correct paths among 128 samples, restricted to problems where
the base model, GRPO and the method each get >= 32/128 samples correct (so accuracy differences don't
mechanically drive the diversity number). +- is the standard error over problems: eval noise only.
"""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # repo root
RES = os.path.join(ROOT, "results")

# (label, file, one-line description)
METHODS = [
    ("GRPO", "run1.json", "group-normalized REINFORCE, no KL (reference)"),
    ("Hard Q-learning (Wang)", "run1_q12.json", "logits as Q, TD target r + max next logit, reward +-12"),
    ("Soft Q-learning", "run1_softq.json", "as above with logsumexp instead of max"),
    ("Novelty (edge Jaccard)", "run1_nov05.json", "+0.5 x (1 - mean edge-Jaccard vs other correct rollouts)"),
    ("Grad-distance weight", "run1_gd1.json", "scale positive advantages by cosine distance of head gradient to LOO mean"),
    ("Grad-distance bonus", "run1_gdadd.json", "same distance added to reward (x0.5)"),
    ("Fake reward", "run1_fake1.json", "all-correct groups: advantage = min-max scaled ||g_i - gbar||"),
    ("LOO-Eigen, base states", "run1_eig05.json", "LOO log-det bonus on frozen base-model mean-pooled states (x0.5)"),
    ("LOO-Eigen, policy states", "run1_eigpol.json", "same on the current policy's states, re-centered per batch"),
    ("LOO-Eigen, gradients", "run1_eiggrad.json", "same on unit-normalized per-rollout head gradients"),
    ("LOO-Eigen grads + fake", "run1_eiggrad_fake.json", "both of the above"),
    ("PKPO (k 4->1)", "run1_pkpo.json", "unbiased pass@k reward transform, k annealed 4 -> 1"),
    ("Unlikeliness", "run1_unlikely.json", "most-likely correct rollout's reward x (1 - 0.25)"),
    ("UCB counts", "run1_ucb.json", "+0.5 / sqrt(1 + times this path was seen for this problem)"),
]

def pk(c, n, k):
    c = np.asarray(c); o = np.ones(len(c))
    for i in np.flatnonzero(n - c >= k):
        o[i] = 1 - np.prod(1 - k / np.arange(n - c[i] + 1, n + 1))
    return o

def se(x): return x.std(ddof=1) / np.sqrt(len(x))

def load(f): return json.load(open(os.path.join(RES, f)))

ref = load("run1.json"); n = ref["args"]["n_eval"]
rows = {}
for split in ["C_heldout", "B_rltrain"]:
    cb = np.array(ref["base"][split]["correct"]); db = np.array(ref["base"][split]["distinct"])
    cg = np.array(ref["rl"][split]["correct"]); dg = np.array(ref["rl"][split]["distinct"])
    out = [("Base (SFT)", pk(cb, n, 1).mean(), pk(cb, n, 128).mean(), db.mean(), None, None, None)]
    for label, f, _ in METHODS:
        d = load(f)["rl"][split]
        c = np.array(d["correct"]); dd = np.array(d["distinct"])
        mask = (cb >= 32) & (cg >= 32) & (c >= 32)
        d1 = pk(c, n, 1) - pk(cg, n, 1); d128 = pk(c, n, 128) - pk(cg, n, 128); ddist = (dd - dg)[mask]
        out.append((label, pk(c, n, 1).mean(), pk(c, n, 128).mean(), dd.mean(),
                    None if label == "GRPO" else (d1.mean(), se(d1)),
                    None if label == "GRPO" else (d128.mean(), se(d128)),
                    None if label == "GRPO" else (ddist.mean(), se(ddist), int(mask.sum()))))
    rows[split] = out

# ---------- markdown table ----------
def fmt(x, digits=3): return "" if x is None else f"{x[0]:+.{digits}f} ± {x[1]:.{digits}f}"
md = []
for split, title in [("C_heldout", "Held-out node pairs (300)"), ("B_rltrain", "RL-training node pairs (300)")]:
    md += [f"### {title}", "",
           "| Method | pass@1 | pass@128 | distinct correct paths | Δ pass@1 vs GRPO | Δ pass@128 vs GRPO | Δ distinct, matched accuracy |",
           "|---|---|---|---|---|---|---|"]
    for label, p1, p128, dist, d1, d128, dd in rows[split]:
        md.append(f"| {label} | {p1:.3f} | {p128:.3f} | {dist:.2f} | {fmt(d1)} | {fmt(d128)} | "
                  + ("" if dd is None else f"{dd[0]:+.2f} ± {dd[1]:.2f} (N={dd[2]})") + " |")
    md.append("")
md.append("NSR / W-REINFORCE (λ=0.1) diverged to NaN around step 200–275 at lr 3e-4, with and without grad-norm clipping 1.0; "
          "see logs/log_nsr.txt. Hard Q-learning with reward ±1 collapsed to zero reward (logit-scale mismatch); not saved.")
open(os.path.join(RES, "summary.md"), "w").write("\n".join(md) + "\n")

# ---------- figure: held-out deltas vs GRPO, +-2 SE ----------
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
items = [r for r in rows["C_heldout"] if r[4] is not None]
items.sort(key=lambda r: r[6][0])
labels = [r[0] for r in items]; y = np.arange(len(items))
fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, idx, title in [(axes[0], 4, "Δ pass@1 vs GRPO"), (axes[1], 6, "Δ distinct correct paths vs GRPO (matched accuracy)")]:
    m = np.array([r[idx][0] for r in items]); s = np.array([r[idx][1] for r in items])
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.hlines(y, m - 2 * s, m + 2 * s, color=BLUE, lw=2, zorder=2)
    ax.scatter(m, y, s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.tick_params(colors=INK2, labelsize=9, length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels(labels, color=INK, fontsize=10)
fig.text(0.01, 0.01, "Held-out split, 300 problems, strong base, one RL seed. Bars: ±2 SE over problems (eval noise only; "
         "seed-to-seed variance not included).", fontsize=8.5, color=INK2)
fig.subplots_adjust(left=0.21, right=0.98, top=0.9, bottom=0.1)
fig.savefig(os.path.join(ROOT, "figures", "summary_vs_grpo.png"), dpi=150, facecolor="white")

# ---------- exact reproduce commands from saved args ----------
src = open(os.path.join(HERE, "passk_graph.py")).read()
parser_src = src.split("args = p.parse_args()")[0]
ns = {}; exec(parser_src, ns)
defaults = vars(ns["p"].parse_args([]))
lines = ["#!/usr/bin/env bash", "# Reproduce every saved run (2 CPU cores: ~10 min each; the strong-base checkpoint is",
         "# trained once by the first command and reused). Commands are generated from each result's saved args.",
         "set -e", "cd \"$(dirname \"$0\")/../../..\""]
def cmd(a, out):
    parts = []
    for k, v in a.items():
        if k in ("out", "base_ckpt") or k not in defaults or v == defaults[k]: continue
        flag = "--" + k
        parts.append(flag if v is True else f"{flag} {v}")
    return parts
for label, f, _ in METHODS:
    a = load(f)["args"]
    lines.append(f"# {label}")
    lines.append("python3 envs/graph_paths/legacy/passk_graph.py " + " ".join(cmd(a, f)) + f" --base_ckpt checkpoints/base1.pt --out results/{f}")
a = load("run2.json")["args"]
lines += ["# Weak base (fewer pretraining pairs, longer paths), plain GRPO",
          "python3 envs/graph_paths/legacy/passk_graph.py " + " ".join(cmd(a, "run2.json")) + " --out results/run2.json",
          "# NSR / W-REINFORCE (diverges to NaN; kept for the record)",
          "python3 envs/graph_paths/legacy/passk_graph.py " + " ".join(cmd(load("run1.json")["args"], "")) + " --nsr 0.1 --clip_grad 1.0 --base_ckpt checkpoints/base1.pt --out results/run1_nsr.json || true",
          "python3 envs/graph_paths/legacy/summarize.py"]
open(os.path.join(HERE, "run_all.sh"), "w").write("\n".join(lines) + "\n")
print("\n".join(md))
