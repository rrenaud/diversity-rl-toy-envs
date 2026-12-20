"""Thin wrapper around zhiyue/sts2-rl-agent's headless combat sim (package sts2_env).

A puzzle is a JSON-able spec dict. build(spec) turns it into a live CombatState at the start of the
player's first turn, with the whole deck in hand, empty draw/discard piles and the sim RNG seeded from
spec["seed"], so replaying the same actions from build(spec) is deterministic.

Actions are (label, target) pairs: label = card name ("Strike", "Bash+"), target = enemy index or None.
The sequence always ends with END, which checks the goal:
  lethal:  every enemy is dead (the enemy turn is not run)
  survive: run the enemy turn; the player must lose <= max_loss HP
"""
import copy
import os
import sys
import types

STS2_REPO = os.environ.get("STS2_REPO", os.path.expanduser("~/projects/sts2-rl-agent"))
if STS2_REPO not in sys.path:
    sys.path.insert(0, STS2_REPO)

# Import order matters (sts2_env.core.combat <-> sts2_env.cards is circular unless cards goes first).
import sts2_env.cards.factory as _factory  # noqa: E402
from sts2_env.cards.base import reset_instance_counter  # noqa: E402
from sts2_env.core.combat import CombatState  # noqa: E402
from sts2_env.core.enums import CardId, PowerId, TargetType  # noqa: E402
from sts2_env.core.rng import Rng  # noqa: E402
import sts2_env.monsters.act1 as _act1  # noqa: E402
import sts2_env.monsters.act1_weak as _act1_weak  # noqa: E402


def _warm():
    """The sim reads docs/CARDS_REFERENCE.md relative to the cwd; load its caches from the repo root once."""
    cwd = os.getcwd()
    try:
        os.chdir(STS2_REPO)
        _factory._reference_cards()
        _factory._factory_registry()
    finally:
        os.chdir(cwd)


_warm()

MONSTER_MODULES = {"act1": _act1, "act1_weak": _act1_weak}
END = "END"
TARGETED = (TargetType.ANY_ENEMY,)


def camel(name):
    return "".join(w.capitalize() for w in name.split("_"))


def card_label(card):
    name = card.card_id.name
    for suf in ("_IRONCLAD", "_SILENT", "_DEFECT", "_NECROBINDER", "_REGENT", "_CARD"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    return camel(name) + ("+" if card.upgraded else "")


def make_card(card_id_name, upgraded=False):
    return _factory.create_card(CardId[card_id_name], upgraded=upgraded)


def build(spec, reseed=None):
    """reseed: replace the combat RNG after setup (used to check that a puzzle's outcome ignores the RNG)."""
    reset_instance_counter()
    deck = [make_card(cid, up) for cid, up in spec["hand"]]
    c = CombatState(player_hp=spec["hp"], player_max_hp=spec.get("max_hp", 80), deck=deck,
                    rng_seed=spec["seed"], character_id=spec["char"], relics=[])
    for i, e in enumerate(spec["enemies"]):
        creature, ai = getattr(MONSTER_MODULES[e["mod"]], e["fn"])(Rng(spec["seed"] * 7 + i))
        c.add_enemy(creature, ai)
    c.start_combat()
    # whole deck in hand, nothing left to draw
    while c.draw_pile:
        c.hand.append(c.draw_pile.pop())
    c.hand.sort(key=lambda k: (card_label(k), k.instance_id))
    c.energy = spec["energy"]
    for e, es in zip(c.enemies, spec["enemies"]):
        e.max_hp = max(e.max_hp, es["hp"])
        e.current_hp = es["hp"]
        e.block = es.get("block", 0)
        for pname, amt in es.get("powers", []):
            c.apply_power_to(e, PowerId[pname], amt)
    for pname, amt in spec.get("player_powers", []):
        c.apply_power_to(c.player, PowerId[pname], amt)
    if reseed is not None:
        c.rng = Rng(reseed)   # with no run_state, every combat RNG stream is c.rng
    c._puzzle_hp0 = c.player.current_hp
    return c


def needs_target(card, c):
    return card.target_type_for(c.player) in TARGETED


def legal_actions(c):
    """Distinct (label, target) plays available now. A label resolves to its first playable copy in hand."""
    if c.is_over or c.pending_choice is not None:
        return []
    out, seen = [], set()
    for card in c.hand:
        if not c.can_play_card(card):
            continue
        lab = card_label(card)
        if lab in seen:
            continue
        seen.add(lab)
        if needs_target(card, c):
            out += [(lab, j) for j, e in enumerate(c.enemies) if e.is_alive]
        else:
            out.append((lab, None))
    return out


def apply(c, action):
    """Play one (label, target). Returns False if illegal (state may be partially unchanged)."""
    lab, tgt = action
    if c.is_over or c.pending_choice is not None:
        return False
    for i, card in enumerate(c.hand):
        if card_label(card) == lab and c.can_play_card(card):
            if needs_target(card, c) != (tgt is not None):
                return False
            if tgt is not None and not (0 <= tgt < len(c.enemies) and c.enemies[tgt].is_alive):
                return False
            ok = c.play_card(i, tgt)
            return bool(ok) and c.pending_choice is None
    return False


def goal_met(c, goal):
    """Call at END. May run the enemy turn (mutates c)."""
    if goal["type"] == "lethal":
        return all(not e.is_alive for e in c.enemies)
    if goal["type"] == "survive":
        if all(not e.is_alive for e in c.enemies):
            return True
        hp0 = c._puzzle_hp0
        c.end_player_turn()
        return c.player.is_alive and hp0 - c.player.current_hp <= goal["max_loss"]
    raise ValueError(goal)


def replay(spec, actions, reseed=None):
    """actions: list of (label, target) without END. Returns (legal, won)."""
    c = build(spec, reseed)
    for a in actions:
        if not apply(c, a):
            return False, False
    return True, goal_met(c, spec["goal"])


def powers_of(cr):
    return sorted((p.name, int(getattr(v, "amount", 0))) for p, v in cr.powers.items())


def intents_of(c, e):
    ai = c.enemy_ais.get(e.combat_id)
    if ai is None:
        return []
    return [(it.intent_type.name, it.damage, it.hits) for it in ai.current_move.intents]


def signature(c):
    """Hashable summary of everything puzzle-relevant (used for determinism checks)."""
    p = c.player
    return (p.current_hp, p.block, c.energy, tuple(powers_of(p)),
            tuple(sorted((card_label(k), c.modified_card_cost(p, k)) for k in c.hand)),
            tuple(sorted(card_label(k) for k in c.discard_pile)),
            tuple(sorted(card_label(k) for k in c.exhaust_pile)),
            tuple((e.current_hp, e.block, e.is_alive, tuple(powers_of(e))) for e in c.enemies),
            c.is_over, c.pending_choice is not None)


def _deepcopy_function(f, memo):
    """deepcopy treats functions as atomic, but the sim's monster moves are closures over their
    `creature` (and rng). Copy closure cells through the memo so a cloned combat's closures point
    at the cloned creatures. Globals and code stay shared."""
    if not f.__closure__:
        return f
    cells = tuple(types.CellType() for _ in f.__closure__)
    g = types.FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, cells)
    g.__kwdefaults__ = f.__kwdefaults__
    g.__qualname__ = f.__qualname__
    memo[id(f)] = g
    for src, dst in zip(f.__closure__, cells):
        try:
            v = src.cell_contents
        except ValueError:   # empty cell
            continue
        dst.cell_contents = copy.deepcopy(v, memo)
    if f.__dict__:
        g.__dict__.update(copy.deepcopy(f.__dict__, memo))
    return g


def clone(c):
    """Deep copy of a CombatState, including monster-move closures. Scoped patch of the copy module:
    functions are atomic in deepcopy (_atomic_types on 3.14+, _deepcopy_dispatch before that)."""
    d = copy._deepcopy_dispatch
    atomic = getattr(copy, "_atomic_types", None)
    old = d.get(types.FunctionType)
    in_atomic = atomic is not None and types.FunctionType in atomic
    d[types.FunctionType] = _deepcopy_function
    if in_atomic:
        atomic.discard(types.FunctionType)
    try:
        return copy.deepcopy(c)
    finally:
        if in_atomic:
            atomic.add(types.FunctionType)
        if old is None:
            del d[types.FunctionType]
        else:
            d[types.FunctionType] = old
