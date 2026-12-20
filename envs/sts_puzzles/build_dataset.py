"""Build the StS puzzle pools: SFT (any solvable puzzle), RL and held-out (filtered), written to one dir.

  python -m envs.sts_puzzles.build_dataset --sft 200000 --rl 20000 --heldout 400 --workers 30 \
      --out envs/sts_puzzles/data/lethal_v1

Every sampled puzzle is solved exhaustively (max_nodes) and lands in at most one pool:
  - filtered (RL / held-out candidate): min_sol <= #wins <= max_sol, win fraction <= max_frac,
    >= min_minimal distinct minimal-win multisets, and identical results with the combat RNG reseeded.
  - otherwise SFT, if it has any win. Surplus filtered puzzles also go to SFT.
Held-out puzzles are drawn at random from the filtered ones; every other puzzle with the same hand
composition (sorted card list) is then dropped from RL and SFT, so held-out means new card combinations.

Each record stores its full win set (strings like "Strike>e0 Bash>e0 END"), the indices of the minimal
wins (no single play can be dropped) and, per win, the index of the minimal win it reduces to ("core").
Writes sft.jsonl, rl.jsonl, heldout.jsonl, vocab.json, meta.json (prompt_len, max_new) and stats.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import statistics
import time

from envs.sts_puzzles import env as E, generator as G, sim, solver as S


def core_index(wins):
    """Per win, the index of the minimal win reached by repeatedly dropping the first droppable play."""
    W = {w: i for i, w in enumerate(wins)}
    out = []
    for w in wins:
        while True:
            nxt = next((w[:i] + w[i + 1:] for i in range(len(w)) if w[:i] + w[i + 1:] in W), None)
            if nxt is None:
                break
            w = nxt
        out.append(W[w])
    return out


def work(args):
    seed, a = args
    rng = random.Random(seed)
    spec = G.sample_spec(rng, char=a["char"], goal=a["goal"], hand_range=tuple(a["hand"]))
    t0 = time.perf_counter()
    try:
        r = S.solve(spec, max_nodes=a["max_nodes"])
    except S.TooBig:
        return dict(stat=dict(too_big=True, secs=time.perf_counter() - t0))
    except Exception as ex:   # sim edge cases (should be rare); count and skip
        return dict(stat=dict(error=repr(ex)[:200], secs=time.perf_counter() - t0))
    wins = r["wins"]
    stat = dict(n_legal=r["n_legal"], n_wins=len(wins), frac=len(wins) / r["n_legal"], secs=r["secs"])
    if not wins:
        return dict(stat=stat)
    mins = S.minimal(wins)
    mset = set(mins)
    n_min_ms = len({S.multiset(w) for w in mins})
    filt = (a["min_sol"] <= len(wins) <= a["max_sol"] and stat["frac"] <= a["max_frac"]
            and n_min_ms >= a["min_minimal"])
    if filt:
        r2 = S.solve(spec, max_nodes=a["max_nodes"], reseed=seed + 99991)
        if r2["n_legal"] != r["n_legal"] or set(r2["wins"]) != set(wins):
            stat["rng_dependent"] = True
            filt = False
    rec = dict(spec=spec, prompt=E.prompt_tokens(spec), n_legal=r["n_legal"],
               wins=[S.fmt(w) for w in wins], minimal=[i for i, w in enumerate(wins) if w in mset],
               core=core_index(wins), n_wins=len(wins), n_multisets=len({S.multiset(w) for w in wins}),
               n_minimal_ms=n_min_ms, frac=stat["frac"], max_depth=r["max_depth"])
    if filt:
        rec["text"] = G.render(spec)
    return dict(stat=stat, rec=rec, filt=filt)


def q(xs, ps=(0.1, 0.5, 0.9)):
    xs = sorted(xs)
    return {f"p{int(p*100)}": xs[min(len(xs) - 1, int(p * len(xs)))] for p in ps} | {"mean": statistics.fmean(xs)} if xs else {}


def hand_key(rec):
    return tuple(map(tuple, rec["spec"]["hand"]))


def pool_stats(recs):
    return dict(n=len(recs), n_wins=q([r["n_wins"] for r in recs]), n_multisets=q([r["n_multisets"] for r in recs]),
                n_minimal_ms=q([r["n_minimal_ms"] for r in recs]), frac=q([r["frac"] for r in recs]),
                n_legal=q([r["n_legal"] for r in recs]), max_depth=q([r["max_depth"] for r in recs]),
                hand=q([len(r["spec"]["hand"]) for r in recs]), enemies=q([len(r["spec"]["enemies"]) for r in recs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="Ironclad")
    ap.add_argument("--goal", default="lethal", choices=["lethal", "survive"])
    ap.add_argument("--hand", type=int, nargs=2, default=[4, 7])
    ap.add_argument("--sft", type=int, default=200_000)
    ap.add_argument("--rl", type=int, default=20_000)
    ap.add_argument("--heldout", type=int, default=400)
    ap.add_argument("--max_tries", type=int, default=3_000_000)
    ap.add_argument("--min_sol", type=int, default=3)
    ap.add_argument("--max_sol", type=int, default=30)
    ap.add_argument("--max_frac", type=float, default=0.2)
    ap.add_argument("--min_minimal", type=int, default=2, help="distinct minimal-win multisets")
    ap.add_argument("--max_nodes", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="envs/sts_puzzles/data/lethal_v1")
    a = vars(ap.parse_args())
    os.makedirs(a["out"], exist_ok=True)
    prog = os.environ.get("CW_JOB_PROGRESS")
    # 10% spare filtered puzzles: dropping held-out hand collisions eats a few RL candidates
    need_f = int((a["rl"] + a["heldout"]) * 1.1)
    t0 = time.time()
    stats, filt, other, seen = [], [], [], set()
    last = 0
    with mp.Pool(a["workers"]) as pool:
        it = pool.imap_unordered(work, ((a["seed"] * 100_000_000 + i, a) for i in range(a["max_tries"])),
                                 chunksize=64)
        for res in it:
            stats.append(res["stat"])
            rec = res.get("rec")
            if rec and tuple(rec["prompt"]) not in seen:
                seen.add(tuple(rec["prompt"]))
                (filt if res["filt"] else other).append(rec)
            n_sft = len(other) + max(0, len(filt) - need_f)
            if prog and time.time() - last > 30:
                last = time.time()
                done = min(1.0, n_sft / a["sft"]) * 0.5 + min(1.0, len(filt) / need_f) * 0.5
                with open(prog, "a") as f:
                    f.write(json.dumps({"t": time.time(), "frac": done,
                                        "msg": f"{len(stats)} sampled, {len(filt)} filtered, {n_sft} sft"}) + "\n")
            if len(filt) >= need_f and n_sft >= a["sft"]:
                pool.terminate()
                break
    wall = time.time() - t0

    rng = random.Random(a["seed"])
    rng.shuffle(filt)
    held = filt[: a["heldout"]]
    held_hands = {hand_key(r) for r in held}
    rest_f = [r for r in filt[a["heldout"]:] if hand_key(r) not in held_hands]
    rl = rest_f[: a["rl"]]
    sft = [r for r in other + rest_f[a["rl"]:] if hand_key(r) not in held_hands]
    rng.shuffle(sft)
    sft = sft[: a["sft"]]
    dropped = len(filt) + len(other) - len(held) - len(rl) - len(sft)

    pools = {"sft": sft, "rl": rl, "heldout": held}
    for name, recs in pools.items():
        with open(os.path.join(a["out"], f"{name}.jsonl"), "w") as f:
            for i, r in enumerate(recs):
                f.write(json.dumps({"id": i, **r}) + "\n")
    toks = set()
    for recs in pools.values():
        for r in recs:
            toks.update(r["prompt"])
            for w in r["wins"]:
                toks.update(E.completion_tokens(E.parse_text(w)))
    vocab = E.SPECIALS + sorted(toks - set(E.SPECIALS))
    json.dump(vocab, open(os.path.join(a["out"], "vocab.json"), "w"))
    all_recs = sft + rl + held
    meta = dict(prompt_len=max(len(r["prompt"]) for r in all_recs),
                max_new=2 * max(r["max_depth"] for r in all_recs) + 1,
                counts={k: len(v) for k, v in pools.items()}, vocab=len(vocab), goal=a["goal"], char=a["char"])
    json.dump(meta, open(os.path.join(a["out"], "meta.json"), "w"), indent=1)
    ok = [s for s in stats if "n_legal" in s]
    summary = dict(
        args=a, wall_secs=wall, sampled=len(stats), meta=meta, dropped_for_heldout_hands_or_surplus=dropped,
        too_big=sum("too_big" in s for s in stats), errors=sum("error" in s for s in stats),
        rng_dependent=sum("rng_dependent" in s for s in stats),
        solvable_frac=sum(s["n_wins"] > 0 for s in ok) / max(1, len(ok)),
        filtered_frac=len(filt) / max(1, len(stats)),
        all_sampled=dict(n_legal=q([s["n_legal"] for s in ok]), n_wins=q([s["n_wins"] for s in ok]),
                         solve_secs=q([s["secs"] for s in stats])),
        pools={k: pool_stats(v) for k, v in pools.items()},
        error_examples=list({s["error"] for s in stats if "error" in s})[:5],
    )
    json.dump(summary, open(os.path.join(a["out"], "stats.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    if len(rl) < a["rl"] or len(sft) < a["sft"] or len(held) < a["heldout"]:
        print(f"WARNING: short pools {meta['counts']} (max_tries reached?)")


if __name__ == "__main__":
    main()
