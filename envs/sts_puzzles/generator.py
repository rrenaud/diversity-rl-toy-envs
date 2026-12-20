"""Random single-turn puzzle specs built from real sim cards and monsters.

Cards are restricted to a "puzzle-safe" pool, found empirically (safe_cards): the card must be playable
in a probe state, must not open a choice prompt, and playing it must give the same state signature
under several different combat RNG seeds with a shuffled non-empty draw pile. That drops card draw,
random targets/generation and choose-a-card effects, so the prompt fully determines every outcome.
"""
import functools
import random

from envs.sts_puzzles import sim
from sts2_env.characters.all import get_character

# Weak act-1 monsters plus a few normal ones; hp is overridden per puzzle, so only intents/powers matter.
MONSTERS = [("act1_weak", f) for f in ["create_leaf_slime_s", "create_twig_slime_s", "create_leaf_slime_m",
                                       "create_twig_slime_m", "create_shrinker_beetle", "create_nibbit",
                                       "create_fuzzy_wurm_crawler"]] + \
           [("act1", f) for f in ["create_cubex_construct", "create_flyconid", "create_fogmog",
                                  "create_mawler", "create_vine_shambler", "create_snapping_jaxfruit"]]

# probe state: the card + 2 hand fillers, and 6 distinct cards in a seed-shuffled draw pile
HAND_FILL = {"Ironclad": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"], "Silent": ["STRIKE_SILENT", "DEFEND_SILENT"]}
DRAW_FILL = {"Ironclad": ["BASH", "INFLAME", "IRON_WAVE", "TWIN_STRIKE", "HEADBUTT", "THUNDERCLAP"],
             "Silent": ["NEUTRALIZE", "SLICE", "BACKSTAB", "DEFLECT", "DAGGER_SPRAY", "POISONED_STAB"]}


def _probe_sig(char, cid, up, seed, with_fillers):
    fill = HAND_FILL[char] + DRAW_FILL[char] if with_fillers else []
    spec = dict(char=char, seed=seed, hp=60, energy=3, goal={"type": "lethal"},
                hand=[[cid, up]] + [[f, False] for f in fill],
                enemies=[dict(mod="act1_weak", fn="create_leaf_slime_m", hp=40),
                         dict(mod="act1_weak", fn="create_twig_slime_m", hp=41)])
    c = sim.build(spec)
    # move fillers into a seed-shuffled draw pile so draw effects show up as seed-dependent hands
    lab = sim.card_label(sim.make_card(cid, up))
    keep = [next(k for k in c.hand if sim.card_label(k) == lab)]
    hf = {sim.card_label(sim.make_card(f)) for f in HAND_FILL[char]} if with_fillers else set()
    for k in c.hand:
        if k is not keep[0] and sim.card_label(k) in hf:
            keep.append(k); hf.discard(sim.card_label(k))
    rest = [k for k in c.hand if all(k is not x for x in keep)]
    random.Random(seed).shuffle(rest)
    c.hand[:] = keep
    c.draw_pile[:] = rest
    acts = [a for a in sim.legal_actions(c) if a[0] == lab]
    if not acts:
        return None
    out = []
    for a in acts:
        d = sim.clone(c)
        if not sim.apply(d, a):
            return "bad"
        out.append(sim.signature(d))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def safe_cards(char, seeds=(1, 2, 3, 4, 5)):
    """Sorted list of (CardId name, upgraded) whose single play is deterministic and choice-free."""
    cfg = get_character(char)
    ids = [c.name for c in cfg.card_pool]
    for cid, _ in cfg.starting_deck:
        if cid.name not in ids:
            ids.append(cid.name)
    ok = []
    for cid in ids:
        for up in (False, True):
            try:
                good = False
                for fillers in (True, False):
                    sigs = [_probe_sig(char, cid, up, s, fillers) for s in seeds]
                    if any(s is None for s in sigs):
                        continue
                    good = all(s != "bad" for s in sigs) and len(set(sigs)) == 1
                    break
                if good:
                    ok.append((cid, up))
            except Exception:
                pass
    return ok


def sample_spec(rng: random.Random, char="Ironclad", hand_range=(4, 7), goal="lethal",
                up_prob=0.2, basic_frac=0.4):
    pool = safe_cards(char)
    base = [p for p in pool if not p[1]]
    upg = {p[0] for p in pool if p[1]}
    basics = [cid for cid, _ in get_character(char).starting_deck]
    basics = [c.name for c in basics]
    n = rng.randint(*hand_range)
    hand = []
    for _ in range(n):
        cid = rng.choice(basics) if rng.random() < basic_frac else rng.choice(base)[0]
        hand.append([cid, cid in upg and rng.random() < up_prob])
    n_en = rng.choice([1, 1, 2, 2, 3])
    mons = rng.sample(MONSTERS, n_en)
    energy = rng.choice([2, 3, 3, 3, 4])
    lo, hi = (4, 31) if goal == "lethal" else (15, 46)   # survive: enemies too tough to just kill
    hps = rng.sample(range(lo, hi), n_en)   # distinct hp -> no symmetric enemies
    enemies = []
    for (mod, fn), hp in zip(mons, hps):
        e = dict(mod=mod, fn=fn, hp=hp, block=rng.choice([0, 0, 0, 3, 5, 8]))
        if rng.random() < 0.15:
            e["powers"] = [["VULNERABLE", rng.randint(1, 2)]]
        enemies.append(e)
    ppow = [["STRENGTH", rng.randint(1, 3)]] if rng.random() < 0.15 else []
    spec = dict(char=char, seed=rng.randrange(1, 2**30), hp=rng.randint(20, 60), energy=energy,
                hand=sorted(hand), enemies=enemies, player_powers=ppow, goal={"type": "lethal"})
    if goal == "survive":
        spec["goal"] = {"type": "survive", "max_loss": 0}
    return spec


def render(spec):
    """Human-readable state for a spec (also checks it builds)."""
    c = sim.build(spec)
    hand = " ".join(f"{sim.card_label(k)}({c.modified_card_cost(c.player, k)})" for k in c.hand)
    ens = []
    for j, e in enumerate(c.enemies):
        it = ",".join(f"{t}" + (f" {d}x{h}" if d else "") for t, d, h in sim.intents_of(c, e))
        pw = "".join(f" {p}{a}" for p, a in sim.powers_of(e))
        ens.append(f"e{j}:{sim.camel(e.monster_id or 'm')} hp{e.current_hp} blk{e.block} [{it}]{pw}")
    pp = "".join(f" {p}{a}" for p, a in sim.powers_of(c.player))
    return (f"{spec['goal']['type'].upper()} | {spec['char']} hp{c.player.current_hp} energy{c.energy}{pp} | "
            f"hand: {hand} | " + " ; ".join(ens))
