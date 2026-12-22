"""Summarize a method x RL-seed sweep: mean over seeds, SE over seeds, wins at 3 SE vs GRPO.

    python3 scripts/summarize_sweep.py results/phase1_graph_weak [--ref grpo]

Per run, each metric is first averaged over problems; the method's delta vs the reference is taken per
RL seed (paired by seed index, same base and problems), and the SE is over those per-seed deltas.
'distinct|acc' = distinct correct solutions on problems where base, reference and method each have at
least n/4 correct samples (per seed), so accuracy differences don't mechanically drive diversity.
Writes <dir>/summary.md and <dir>/summary.png.
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pk(c, n, k):
    c = np.asarray(c); o = np.ones(len(c))
    for i in np.flatnonzero(n - c >= k):
        o[i] = 1 - np.prod(1 - k / np.arange(n - c[i] + 1, n + 1))
    return o


def gap(run, n):
    """Memorization gap: pass@1 on the RL (training) split minus pass@1 held-out, for one run's RL-trained model."""
    r = run["rl"]
    if "rl" not in r or "heldout" not in r:
        return np.nan
    return pk(r["rl"]["correct"], n, 1).mean() - pk(r["heldout"]["correct"], n, 1).mean()


def metrics(d, n, mask):
    c = np.array(d["correct"])
    out = {"pass@1": pk(c, n, 1).mean()}
    for k in (8, 64, n):
        out[f"pass@{k}"] = pk(c, n, k).mean()
    out["distinct"] = np.mean(d["distinct"])
    out["distinct|acc"] = np.array(d["distinct"])[mask].mean() if mask.any() else np.nan
    out["coverage"] = np.nanmean(d["coverage"])
    out["KL(U||P)"] = np.nanmean(d["kl_uniform"])
    out["eff. sols"] = np.mean(d["eff_solutions"])
    for k in d.get("extra_keys", []):   # env-specific (e.g. StS: cov_seq, cov_multiset, pad_rate, ...)
        out[k] = np.nanmean(d[k]) if np.isfinite(d[k]).any() else np.nan
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--ref", default="grpo")
    p.add_argument("--win_se", type=float, default=3.0)
    a = p.parse_args()
    runs = defaultdict(dict)   # method -> seed -> json
    for f in sorted(glob.glob(os.path.join(a.dir, "*_s*.json"))):
        m = re.match(r"(.+)_s(\d+)\.json$", os.path.basename(f))
        runs[m.group(1)][int(m.group(2))] = json.load(open(f))
    ref = runs[a.ref]
    any_run = next(iter(ref.values()))
    n = any_run["args"]["n_eval"]
    thr = n // 4
    names = [a.ref] + sorted(k for k in runs if k != a.ref)
    md = [f"# {os.path.basename(a.dir.rstrip('/'))}", "",
          f"n = {n} samples per problem. Seeds per method: " +
          ", ".join(f"{k} {len(runs[k])}" for k in names) + ".",
          f"Δ = method − {a.ref}, paired by RL seed; ± = SE over seeds. **Bold** = |Δ| ≥ {a.win_se:g} SE "
          "(with about 6 methods, 2 SE gives about 0.3 false wins by chance). With 3 seeds the SE itself is "
          "rough (2 degrees of freedom).", ""]
    fig_rows = {}
    for split in any_run["rl"].keys():
        base = any_run["base"][split]
        cb = np.array(base["correct"])
        table = {}
        for name in names:
            per_seed = {}
            for s, r in runs[name].items():
                if s not in ref:
                    continue
                mask = (cb >= thr) & (np.array(ref[s]["rl"][split]["correct"]) >= thr) & \
                       (np.array(r["rl"][split]["correct"]) >= thr)
                per_seed[s] = (metrics(r["rl"][split], n, mask), metrics(ref[s]["rl"][split], n, mask))
                per_seed[s][0]["gap"], per_seed[s][1]["gap"] = gap(r, n), gap(ref[s], n)
            table[name] = per_seed
        bmask = cb >= thr
        bm = metrics(base, n, bmask)
        bm["gap"] = (pk(any_run["base"]["rl"]["correct"], n, 1).mean() - pk(any_run["base"]["heldout"]["correct"], n, 1).mean()
                     if "rl" in any_run["base"] and "heldout" in any_run["base"] else np.nan)
        cols = list(bm.keys())
        md += [f"## {split} ({len(cb)} problems)", "",
               "| Method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|",
               "| base (SFT) | " + " | ".join(f"{bm[c]:.3f}" for c in cols) + " |"]
        fig_rows[split] = {}
        for name in names:
            ps = table[name]
            if not ps:
                continue
            cells = []
            for c in cols:
                v = np.array([ps[s][0][c] for s in ps])
                if name == a.ref:
                    cells.append(f"{v.mean():.3f}" + (f" ± {v.std(ddof=1) / np.sqrt(len(v)):.3f}" if len(v) > 1 else ""))
                    continue
                d = np.array([ps[s][0][c] - ps[s][1][c] for s in ps])
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                txt = f"{v.mean():.3f} (Δ {d.mean():+.3f} ± {se:.3f})"
                if len(d) > 1 and se > 0 and abs(d.mean()) >= a.win_se * se:
                    txt = f"**{txt}**"
                cells.append(txt)
                fig_rows[split].setdefault(c, []).append((name, d.mean(), se))
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["Columns: pass@k by the unbiased estimator; distinct = distinct correct solutions among n samples; "
           f"distinct|acc = same, on problems where base, {a.ref} and the method each have ≥ n/4 correct "
           "(base row: base ≥ n/4 only); coverage = fraction of the full solution set sampled; KL(U||P) = KL "
           "from uniform over valid solutions to the model renormalized on them (exact, lower = more "
           "uniform); eff. sols = exp(entropy) of that renormalized distribution; gap = pass@1 on the RL (training) "
           "split minus held-out pass@1 of the same model (memorization; same value in every split's table).", ""]
    open(os.path.join(a.dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # figure: held-out deltas vs reference, +-2 SE over seeds
    split = "heldout" if "heldout" in fig_rows else next(iter(fig_rows))
    panels = [c for c in ["pass@1", f"pass@{n}", "distinct|acc", "coverage", "KL(U||P)"] if c in fig_rows[split]]
    if not panels:   # only the reference so far: nothing to plot
        return
    INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 0.45 * len(names) + 1.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), panels):
        rows = fig_rows[split][c]
        y = np.arange(len(rows))
        mm = np.array([r[1] for r in rows]); ss = np.nan_to_num(np.array([r[2] for r in rows]))
        ax.axvline(0, color=AXIS, lw=1)
        ax.hlines(y, mm - 2 * ss, mm + 2 * ss, color=BLUE, lw=2)
        ax.scatter(mm, y, s=50, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(f"Δ {c}", fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=9)
    fig.suptitle(f"{os.path.basename(a.dir.rstrip('/'))}: {split}, vs {a.ref}, ±2 SE over RL seeds",
                 fontsize=10, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.dir, "summary.png"), dpi=140, facecolor="white")


if __name__ == "__main__":
    main()
