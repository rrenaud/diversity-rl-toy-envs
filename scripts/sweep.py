"""Run a method x RL-seed sweep as a pool of parallel train.py processes.

    python3 scripts/sweep.py phase1_graph_weak --device cuda --parallel 6
    python3 scripts/sweep.py phase1_graph_weak --dry_run

The models are tiny, so one GPU (or a few CPU cores each) serves several runs at once; inside a single
gpuq reservation use --device cuda --parallel N. Runs whose output JSON exists are skipped, so a sweep
can be resumed. Exits non-zero if any run failed.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

GRAPH_WEAK = ("--env graph_paths --n_nodes 200 --edge_p 0.03 --sft_frac 0.1 --min_dist 4 --sft_steps 1500 "
              "--rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt checkpoints/weak0.pt")

PHASE1_METHODS = {
    "grpo": "",
    "novelty": "--novelty 0.5",
    "eiggrad": "--eigen 0.5 --eigen_src grad",
    "eigbase": "--eigen 0.5",
    "unlikely": "--unlikely 0.25",
    "fake": "--fake 1.0",
}

GRAPH_STRONG = ("--env graph_paths --n_nodes 200 --edge_p 0.03 --sft_frac 0.25 --min_dist 3 --rl_lr 3e-4 "
                "--n_eval 128 --max_eval_problems 300 --base_ckpt checkpoints/base1.pt")

# Phase 3: the shipped weak bases (held-out pass@1 0.14-0.17, all checked against the package's numbers)
TINY_BASES = {"sat": "sat/pass15.pt", "subset": "subset/pass14.pt",
              "latin": "latin/pass17.pt", "queens": "queens/pass15.pt"}
TINY_COMMON = "--rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt checkpoints/tiny/{}"
PHASE3_METHODS = {**PHASE1_METHODS, "softq": "--algo q --soft_q --q_reward 12.0"}

PHASE5_METHODS = {
    "novelty_x2": "--novelty 1.0", "novelty_x4": "--novelty 2.0",
    "eigbase_x2": "--eigen 1.0", "eigbase_x4": "--eigen 2.0",
    "eiggrad_x2": "--eigen 1.0 --eigen_src grad", "eiggrad_x4": "--eigen 2.0 --eigen_src grad",
    "unlikely_x2": "--unlikely 0.5", "unlikely_x4": "--unlikely 1.0",
    "fake_x2": "--fake 2.0", "fake_x4": "--fake 4.0",
    "kl0.05": "--kl_base 0.05", "kl0.2": "--kl_base 0.2",
}

GRAPH_LADDER = [3000, 6000, 12000, 24000]   # SFT steps; weak0.pt is 1500

# StS2 lethal puzzles (envs/sts_puzzles/PLAN.md). Rungs = SFT steps of checkpoints/sts/lethal_s<N>.pt,
# picked from the ladder for held-out pass@1 near 0.15 / 0.30 / 0.50.
STS_DATA = "envs/sts_puzzles/data/lethal_v1"
STS_RUNGS = {"lo": 750, "mid": 2000, "hi": 8000}   # held-out pass@1 0.155 / 0.294 / 0.489
STS_COMMON = ("--env sts_puzzles --data " + STS_DATA +
              " --rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt checkpoints/sts/lethal_s{}.pt")

# Program synthesis (envs/progsyn). "progsyn_p08_0.6m" = the original script's 8k-step base (d128/L3, SFT split only,
# cosine LR), converted. Ladder p15/p32/p46 (checkpoints big_s<N>): d256/L6 trained with --sft_pool all (every valid spec outside
# the RL / held-out splits) for N steps (scripts/progsyn_ladder.sh); the old recipe plateaus at ~12% pass@1.
# "novelty" = syntactic distance (token edit, like the other envs' raw strings); "novelty_sem" = semantic
# (outputs off the spec). Canonical solution = function, so coverage / KL are semantic.
PROGSYN_COMMON = "--env progsyn --rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt {}"
PROGSYN_LADDER = [8000, 24000, 64000]   # held-out pass@1 0.146 / 0.320 / 0.457 (96k: 0.461, the plateau)
# Base name = progsyn_p<held-out pass@1 %>_<params>: (name, checkpoint, results dir).
PROGSYN_RUNGS = [("progsyn_p08_0.6m", "base_s8k"), ("progsyn_p15_4.8m", "big_s8000"),
                 ("progsyn_p32_4.8m", "big_s24000"), ("progsyn_p46_4.8m", "big_s64000")]
PROGSYN_BASES = [(n, PROGSYN_COMMON.format(f"checkpoints/progsyn/{ck}.pt"), f"results/progsyn/{n[len('progsyn_'):]}")
                 for n, ck in PROGSYN_RUNGS]
PROGSYN_METHODS = {**PHASE1_METHODS, "novelty_sem": "--novelty 0.5 --distance sem", "gdw": "--grad_div 1.0"}

# Baseline = GRPO + tuned KL-to-base (always). Grid per base; scripts/pick_kl.py picks one (on val: MEM_SWEEPS, MEM2_SWEEPS;
# the older kl_* sweeps below only evaluated the RL split) and
# writes <dir>/tuned_kl.json; the "*_onkl" sweeps then run each method with that KL on top.
KL_GRID = {f"kl{v:g}": f"--kl_base {v:g}" for v in [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0]}
ONKL_METHODS = {**{k: v for k, v in PHASE1_METHODS.items() if k != "grpo"}, "gdw": "--grad_div 1.0"}


def tuned_kl(out_dir):
    p = os.path.join(ROOT, out_dir, "tuned_kl.json")
    return json.load(open(p))["kl"] if os.path.exists(p) else None


def onkl(common, out_dir, methods=ONKL_METHODS):
    """Methods with the tuned KL of out_dir added; written to <out_dir>_kl (reference 'grpo' = the tuned KL runs)."""
    kl = tuned_kl(out_dir)
    flags = {k: (v + f" --kl_base {kl:g}" if kl is not None else v) for k, v in methods.items()}
    return dict(common=common, methods=flags, seeds=[0, 1, 2], out=out_dir + "_kl", needs_kl=out_dir)


# (name, common flags, out dir): every base the project has swept. The StS rungs use the sts_kl_/sts_onkl_ names too.
TUNEDKL_BASES = (
    [(t, f"--env {t} " + TINY_COMMON.format(b), f"results/phase3_{t}") for t, b in TINY_BASES.items()]
    + [("graph", GRAPH_WEAK, "results/phase1_graph_weak"),
       ("graph_strong", GRAPH_STRONG.replace("--n_eval 128 --max_eval_problems 300", "--n_eval 512 --max_eval_problems 400"),
        "results/phase4/graph_strong")]
    + [(f"{t}_{b}", f"--env {t} --rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt {path}", f"results/phase4/{t}_{b}")
       for t, b, path in [("latin", "p25", "checkpoints/tiny/latin/pass25.pt"), ("latin", "p40", "checkpoints/tiny/latin/pass40.pt"),
                          ("latin", "p50", "checkpoints/tiny/latin/pass50.pt"), ("latin", "p60", "checkpoints/tiny/latin/pass60.pt"),
                          ("subset", "p25", "checkpoints/tiny/subset/pass25.pt"), ("queens", "p23", "checkpoints/tiny/queens/pass23.pt"),
                          ("queens", "p41", "checkpoints/tiny/queens/pass41.pt")]]
    + [(f"graph_s{n}", GRAPH_WEAK.replace("--sft_steps 1500", f"--sft_steps {n}").replace("checkpoints/weak0.pt", f"checkpoints/graph/weak_s{n}.pt"),
        f"results/phase6/graph_s{n}") for n in GRAPH_LADDER]
    + [(f"sts_{r}", STS_COMMON.format(n), f"results/sts/lethal_{r}") for r, n in STS_RUNGS.items()]
    + PROGSYN_BASES
)

# Benchmark suites (Dec 20, scripts/env_value.py -> results/env_value.md). CORE: the bases that separate methods on
# held-out coverage within ~2-5 seeds at 7-30 GPU-min per 7-arm comparison, one per env family. graph_s24000 over
# graph_s6000 (equal on coverage): its pass@64 effects correlate less with the other core bases. Everything else
# in TUNEDKL_BASES is BACKUP: run it only to check a core result generalizes.
CORE_BASES = ("queens_p23", "graph_s24000", "sts_mid", "latin_p60")
BACKUP_BASES = tuple(n for n, _, _ in TUNEDKL_BASES if n not in CORE_BASES)
assert set(CORE_BASES) <= {n for n, _, _ in TUNEDKL_BASES}
# TUNEDKL_BASES reordered core first (in CORE_BASES order), then backup in their original order; for tables.
SUITE_ORDERED = tuple(sorted(TUNEDKL_BASES, key=lambda b: CORE_BASES.index(b[0]) if b[0] in CORE_BASES else len(CORE_BASES)))
def suite_label(name):
    """Markdown row label: core bases in bold."""
    return f"**{name}** (core)" if name in CORE_BASES else name

SWEEPS = {
    # Phase 0 check: new code vs the saved single-seed legacy results (results/run1*.json)
    "parity_graph_strong": dict(common=GRAPH_STRONG, methods={"grpo": "", "novelty": "--novelty 0.5"},
                                seeds=[0, 1, 2], out="results/parity_graph_strong"),
    "phase1_graph_weak": dict(common=GRAPH_WEAK, methods=PHASE1_METHODS, seeds=[0, 1, 2],
                              out="results/phase1_graph_weak"),
    **{f"phase3_{t}": dict(common=f"--env {t} " + TINY_COMMON.format(b), methods=PHASE3_METHODS,
                           seeds=[0, 1, 2], out=f"results/phase3_{t}") for t, b in TINY_BASES.items()},
    # Phase 4: same methods (+ gradient-distance weight) across base quality. Out dirs: results/phase4/<env>_<base>
    **{f"phase4_{t}_{b}": dict(common=f"--env {t} --rl_lr 3e-4 --n_eval 512 --max_eval_problems 400 --base_ckpt {path}",
                              methods={**PHASE1_METHODS, "gdw": "--grad_div 1.0"}, seeds=[0, 1, 2], out=f"results/phase4/{t}_{b}")
       for t, b, path in [("latin", "p25", "checkpoints/tiny/latin/pass25.pt"),
                          ("latin", "p40", "checkpoints/tiny/latin/pass40.pt"),
                          ("latin", "p50", "checkpoints/tiny/latin/pass50.pt"),
                          ("latin", "p60", "checkpoints/tiny/latin/pass60.pt"),
                          ("subset", "p25", "checkpoints/tiny/subset/pass25.pt"),
                          ("queens", "p23", "checkpoints/tiny/queens/pass23.pt"),
                          ("queens", "p41", "checkpoints/tiny/queens/pass41.pt")]},
    "phase4_graph_strong": dict(common=GRAPH_STRONG.replace("--n_eval 128 --max_eval_problems 300", "--n_eval 512 --max_eval_problems 400"),
                                methods={**PHASE1_METHODS, "gdw": "--grad_div 1.0"}, seeds=[0, 1, 2], out="results/phase4/graph_strong"),
    # gradient-distance weight at the weak bases, to complete Phase 3
    **{f"phase4_gdw_{t}": dict(common=f"--env {t} " + TINY_COMMON.format(b), methods={"gdw": "--grad_div 1.0"}, seeds=[0, 1, 2],
                               out=f"results/phase3_{t}") for t, b in TINY_BASES.items()},
    "phase4_gdw_graph": dict(common=GRAPH_WEAK, methods={"gdw": "--grad_div 1.0"}, seeds=[0, 1, 2], out="results/phase1_graph_weak"),
    # Phase 5: stronger bonuses (2x and 4x the graph-tuned weights) + GRPO with a KL-to-base penalty, weak bases.
    # Written next to the Phase 3 / Phase 1 runs so each summary compares against the same GRPO seeds.
    **{f"phase5_{t}": dict(common=c, methods=PHASE5_METHODS, seeds=[0, 1, 2], out=o)
       for t, c, o in [(t, f"--env {t} " + TINY_COMMON.format(b), f"results/phase3_{t}") for t, b in TINY_BASES.items()]
       + [("graph", GRAPH_WEAK, "results/phase1_graph_weak")]},
    # Phase 6: graph-paths base ladder on the weak-base task setup (min_dist 4, sft_frac 0.1): same env, longer SFT.
    **{f"phase6_graph_s{n}": dict(common=GRAPH_WEAK.replace("--sft_steps 1500", f"--sft_steps {n}").replace("checkpoints/weak0.pt", f"checkpoints/graph/weak_s{n}.pt"),
                                 methods={**PHASE1_METHODS, "gdw": "--grad_div 1.0"}, seeds=[0, 1, 2], out=f"results/phase6/graph_s{n}")
       for n in GRAPH_LADDER},
    # StS: Phase 3 methods on all rungs; Phase 5 weights + KL on the middle rung; novelty on minimal cores
    # (aliases of one solution score 0) vs on raw play strings (= "novelty" in sts_p3), middle rung.
    **{f"sts_p3_{r}": dict(common=STS_COMMON.format(n), methods=PHASE3_METHODS, seeds=[0, 1, 2], out=f"results/sts/lethal_{r}")
       for r, n in STS_RUNGS.items()},
    "sts_p5": dict(common=STS_COMMON.format(STS_RUNGS["mid"]), methods=PHASE5_METHODS, seeds=[0, 1, 2],
                   out="results/sts/lethal_mid"),
    "sts_alias": dict(common=STS_COMMON.format(STS_RUNGS["mid"]),
                      methods={"novelty_core": "--novelty 0.5 --distance core"}, seeds=[0, 1, 2], out="results/sts/lethal_mid"),
    **{f"sts_kl_{r}": dict(common=STS_COMMON.format(n), methods=KL_GRID, seeds=[0, 1, 2], out=f"results/sts/lethal_{r}")
       for r, n in STS_RUNGS.items()},
    **{f"sts_onkl_{r}": onkl(STS_COMMON.format(n), f"results/sts/lethal_{r}") for r, n in STS_RUNGS.items()},
    # bonus weights 2x / 4x on top of the tuned KL (KL already holds the policy near the base)
    "sts_onkl_x_mid": onkl(STS_COMMON.format(STS_RUNGS["mid"]), "results/sts/lethal_mid",
                           {k: v for k, v in PHASE5_METHODS.items() if not k.startswith("kl")}),
    # Tuned-KL baseline for every base in the project (TUNEDKL_BASES): kl_<name> grid, then onkl_<name>
    **{f"kl_{n}": dict(common=c, methods=KL_GRID, seeds=[0, 1, 2], out=o) for n, c, o in TUNEDKL_BASES},
    **{f"onkl_{n}": onkl(c, o) for n, c, o in TUNEDKL_BASES},
    # progsyn: parity with the original script's single-seed runs (results/progsyn_*.json on progsyn-env); then per
    # base: progsyn_p1_<name> = all methods on plain GRPO; kl_<name> / onkl_<name> from TUNEDKL_BASES, plus
    # onkl_sem_<name> (novelty_sem on the tuned KL). scripts/progsyn_gpu.sh runs the lot.
    "parity_progsyn": dict(common=PROGSYN_BASES[0][1], methods={"grpo": "", "novelty": "--novelty 0.5",
                                                               "novelty_sem": "--novelty 0.5 --distance sem",
                                                               "kl0.05": "--kl_base 0.05"},
                           seeds=[0, 1, 2], out="results/progsyn/p08_0.6m"),
    **{f"p1_{n}": dict(common=c, methods=PROGSYN_METHODS, seeds=[0, 1, 2], out=o) for n, c, o in PROGSYN_BASES},
    **{f"onkl_sem_{n}": onkl(c, o, {"novelty_sem": "--novelty 0.5 --distance sem"}) for n, c, o in PROGSYN_BASES},
    "sts_softq_scale": dict(common=STS_COMMON.format(STS_RUNGS["mid"]),
                            methods={f"softq_r{q}": f"--algo q --soft_q --q_reward {q}.0" for q in (1, 3, 6)},
                            seeds=[0], out="results/sts/lethal_mid"),
    "phase3_graph_softq": dict(common=GRAPH_WEAK, methods={"softq": PHASE3_METHODS["softq"]}, seeds=[0, 1, 2],
                               out="results/phase1_graph_weak"),
}


# Memorization due diligence, Phase 1 (PLAN_memorization.md), progsyn only. Every run also evals "val" (held-out[400:],
# 674 specs), and the tuned KL is picked on val (pick_kl.py --split val), never on the RL (training) split. Cells:
#   results/progsyn_mem/<base>/p1074        RL pool = the 1,074-spec RL split (today's setting), all four bases
#   results/progsyn_mem/<base>/p4000, p8000 larger RL pools (progsyn_p08_0.6m, progsyn_p32_4.8m)
#   results/progsyn_mem/<base>/p1074_s100   pool 1,074 but 100 RL steps (~3 draws per prompt, matched exposure)
# In each cell: mem_kl_<cell> (plain GRPO + KL grid) -> pick on val -> mem_onkl_<cell> (methods on that KL, <dir>_kl).
MEM_EVAL = " --eval_splits heldout,rl,val"
MEM_METHODS = {"unlikely": "--unlikely 0.25", "novelty": "--novelty 0.5", "novelty_sem": "--novelty 0.5 --distance sem",
               "eigbase": "--eigen 0.5"}
MEM_METHODS_FULL = {**ONKL_METHODS, "novelty_sem": "--novelty 0.5 --distance sem"}
MEM_BASES = {n: c for n, c, _ in PROGSYN_BASES}
MEM_CELLS = ([(n, 1074) for n in MEM_BASES] + [(n, p) for n in ("progsyn_p08_0.6m", "progsyn_p32_4.8m") for p in (4000, 8000)])


def _mem_dir(base, pool, suffix=""):
    return f"results/progsyn_mem/{base}/p{pool}{suffix}"


MEM_SWEEPS = {}
for _b, _p in MEM_CELLS:
    _c = MEM_BASES[_b] + MEM_EVAL + (f" --rl_pool {_p}" if _p != 1074 else "")
    _d = _mem_dir(_b, _p)
    MEM_SWEEPS[f"mem_kl_{_b}_p{_p}"] = dict(common=_c, methods={"grpo": "", **KL_GRID}, seeds=[0, 1, 2], out=_d)
    MEM_SWEEPS[f"mem_onkl_{_b}_p{_p}"] = onkl(_c, _d, MEM_METHODS_FULL if _p == 1074 else MEM_METHODS)
for _b in ("progsyn_p08_0.6m", "progsyn_p32_4.8m"):   # matched exposure: the p1074 cell's val-tuned KL, 100 RL steps
    _c = MEM_BASES[_b] + MEM_EVAL + " --rl_steps 100"
    _kl = tuned_kl(_mem_dir(_b, 1074))
    _k = f" --kl_base {_kl:g}" if _kl is not None else ""
    MEM_SWEEPS[f"mem_s100_{_b}"] = dict(common=_c, methods={"grpo": ""}, seeds=[0, 1, 2], out=_mem_dir(_b, 1074, "_s100"))
    MEM_SWEEPS[f"mem_s100kl_{_b}"] = dict(common=_c, methods={"grpo": _k.strip(), **{m: f + _k for m, f in MEM_METHODS.items()}},
                                         seeds=[0, 1, 2], out=_mem_dir(_b, 1074, "_s100_kl"), needs_kl=_mem_dir(_b, 1074))
SWEEPS.update(MEM_SWEEPS)


# Distillation experiment G (PLAN_distillation.md): does a distilled 0.6M base behave differently under RL?
#   G1: ground-truth SFT vs token-KD student (teacher big_s96000), matched held-out pass@1 (0.232 / 0.237).
#   G2: token-KD and seq-KD students of progsyn_p32_4.8m's plain-GRPO model (RL-trained teacher) vs of its SFT
#       parent; checkpoints from scripts/progsyn_g.sh. Per base: g_kl_<b> (GRPO + KL grid) -> pick_kl.py --split val
#       -> g_onkl_<b> (MEM_METHODS on that KL). PROGSYN_G_SMOKE=1 makes every run tiny and writes to *_smoke dirs.
G_SMOKE = os.environ.get("PROGSYN_G_SMOKE") == "1"
G_ROOT = "results/progsyn_g" + ("_smoke" if G_SMOKE else "")
G_CK = "checkpoints/progsyn/g2" + ("_smoke" if G_SMOKE else "")
G_BASES = {"g1_gt": "checkpoints/progsyn/distill/distill_gt_s64000.pt",
           "g1_tokkd": "checkpoints/progsyn/distill/tokkd_s64000.pt",
           **{f"g2_{m}_{t}": f"{G_CK}/{m}_{t}_final.pt" for m in ("tokkd", "seqkd") for t in ("sft", "rlt")}}
_G_EXTRA = " --rl_steps 3 --n_eval 16 --max_eval_problems 20" if G_SMOKE else ""
G_SWEEPS = {}
for _b, _ck in G_BASES.items():
    _c = PROGSYN_COMMON.format(_ck) + MEM_EVAL + _G_EXTRA
    _d = f"{G_ROOT}/{_b}"
    G_SWEEPS[f"g_kl_{_b}"] = dict(common=_c, methods={"grpo": "", **KL_GRID}, seeds=[0, 1, 2], out=_d)
    G_SWEEPS[f"g_onkl_{_b}"] = onkl(_c, _d, MEM_METHODS)
SWEEPS.update(G_SWEEPS)


# Memorization due diligence, Phase 2 (PLAN_memorization.md): every non-progsyn base, KL picked on val. Cells:
#   results/mem/<base>/full        today's RL pool: mem2_kl_<base> (GRPO + KL grid) -> pick on val -> mem2_onkl_<base>
#   results/mem/latin_p60/p1000    same task and eval problems, RL pool 20,000 -> 1,000 (~13 draws per prompt, not ~0.6)
#   results/mem/<base>/s<N>        small-pool core bases with N RL steps (~3 draws per prompt), on the full cell's KL
# scripts/mem2.sh runs them. MEM2_SMOKE=1 makes every run tiny and writes to results/mem_smoke.
MEM2_SMOKE = os.environ.get("MEM2_SMOKE") == "1"
MEM2_ROOT = "results/mem" + ("_smoke" if MEM2_SMOKE else "")
_M2_EXTRA = " --n_eval 16 --max_eval_problems 20" if MEM2_SMOKE else ""
MEM2_BASES = {n: (c + MEM_EVAL + (" --n_val 624" if n.startswith("sts_") else "") + _M2_EXTRA, o)
              for n, c, o in SUITE_ORDERED if not n.startswith("progsyn_")}   # name -> (flags, the older RL-split-KL dir)
MEM2_POOLS = {"latin_p60": 1000}
MEM2_STEPS = {"queens_p23": 134, "graph_s24000": 54}   # 3 draws x pool / 32 prompts per step
MEM2_CELLS = {**{f"{n}/full": n for n in MEM2_BASES}, **{f"{n}/p{p}": n for n, p in MEM2_POOLS.items()}}


def mem2_name(cell):
    return cell.replace("/full", "").replace("/", "_")


MEM2_SWEEPS = {}
for _cell, _b in MEM2_CELLS.items():
    _c = MEM2_BASES[_b][0] + (" --rl_steps 3" if MEM2_SMOKE else "")
    if not _cell.endswith("/full"):
        _c += f" --n_rl {MEM2_POOLS[_b]}"
    _d = f"{MEM2_ROOT}/{_cell}"
    MEM2_SWEEPS[f"mem2_kl_{mem2_name(_cell)}"] = dict(common=_c, methods={"grpo": "", **KL_GRID}, seeds=[0, 1, 2], out=_d)
    MEM2_SWEEPS[f"mem2_onkl_{mem2_name(_cell)}"] = onkl(_c, _d)
for _b, _n in MEM2_STEPS.items():
    _c, _full, _d = MEM2_BASES[_b][0] + f" --rl_steps {3 if MEM2_SMOKE else _n}", f"{MEM2_ROOT}/{_b}/full", f"{MEM2_ROOT}/{_b}/s{_n}"
    MEM2_SWEEPS[f"mem2_s_{_b}"] = dict(common=_c, methods={"grpo": ""}, seeds=[0, 1, 2], out=_d)
    MEM2_SWEEPS[f"mem2_skl_{_b}"] = {**onkl(_c, _full, {"grpo": "", **ONKL_METHODS}), "out": _d + "_kl"}
SWEEPS.update(MEM2_SWEEPS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep", choices=list(SWEEPS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only", default="", help="comma-separated method names")
    p.add_argument("--seeds", default="", help="comma-separated rl seeds (default: the sweep's)")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    sw = SWEEPS[a.sweep]
    if sw.get("needs_kl") and tuned_kl(sw["needs_kl"]) is None:
        sys.exit(f"{a.sweep}: no tuned KL yet; run scripts/pick_kl.py {sw['needs_kl']} first")
    out_dir = os.path.join(ROOT, sw["out"]); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else sw["seeds"]
    methods = {k: v for k, v in sw["methods"].items() if not a.only or k in a.only.split(",")}
    jobs = []
    for seed in seeds:                       # seed-major order: a partial sweep covers every method
        for name, flags in methods.items():
            out = os.path.join(out_dir, f"{name}_s{seed}.json")
            if os.path.exists(out):
                continue
            cmd = (f"{PY} train.py {sw['common']} {flags} --rl_seed {seed} --device {a.device} "
                   f"--threads {a.threads} --out {os.path.relpath(out, ROOT)}").split()
            jobs.append((f"{name}_s{seed}", cmd, os.path.join(out_dir, "logs", f"{name}_s{seed}.log")))
    print(f"{len(jobs)} runs to do, {a.parallel} at a time", flush=True)
    if a.dry_run:
        for n, c, _ in jobs: print(n, " ".join(c))
        return
    progress = os.environ.get("CW_JOB_PROGRESS")
    running, failed, done = {}, [], 0
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < a.parallel:
            n, c, log = jobs.pop(0)
            pr = subprocess.Popen(c, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
            running[pr.pid] = (n, pr)
        pid, status = os.wait()              # block until any child exits
        if pid not in running:
            continue
        n, pr = running.pop(pid)
        rc = os.waitstatus_to_exitcode(status); pr.returncode = rc
        done += 1
        if rc != 0: failed.append(n)
        print(f"[{time.time() - t0:6.0f}s] {n} exit {rc} ({done} done, {len(running)} running, "
              f"{len(jobs)} queued)", flush=True)
        if progress:
            with open(progress, "a") as f:
                f.write(json.dumps({"t": time.time(), "step": done, "total": done + len(running) + len(jobs),
                                    "msg": f"{n} exit {rc}"}) + "\n")
    if failed:
        print("FAILED:", failed, flush=True); sys.exit(1)


if __name__ == "__main__":
    main()
