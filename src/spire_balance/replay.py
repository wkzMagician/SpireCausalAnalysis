"""Forward-only replay. Choice effects are applied AFTER the snapshot is emitted."""

import math
from collections import Counter
from copy import deepcopy

from .schema import SCHEMA, entity_id, history_record


class ReplayError(ValueError):
    pass


def phase_for(act, local_floor, is_boss_reward, config):
    if act == 1:
        return (
            "S2"
            if is_boss_reward or local_floor > config.act1_early_last_floor
            else "S1"
        )
    if act in (2, 3):
        return f"S{act + 1}"
    raise ReplayError(f"act outside study: {act}")


def card_instance(card, catalog):
    card = {"id": card} if isinstance(card, str) else dict(card)
    card["id"] = entity_id(card)
    if card["id"] not in catalog:
        raise ReplayError(f"card absent from catalog: {card['id']}")
    card["upgraded"] = bool(card.get("upgraded", False))
    return card


def validate_state(state, catalog):
    if not isinstance(state, dict):
        raise ReplayError("pre-decision state must be an object")
    required = {"deck", "hp", "max_hp", "gold", "relics", "boss_id", "elites_defeated"}
    if required - state.keys():
        raise ReplayError(
            f"missing pre-decision state: {sorted(required - state.keys())}"
        )
    state = deepcopy(state)
    if not isinstance(state["deck"], list) or not isinstance(state["relics"], list):
        raise ReplayError("pre-decision deck and relics must be arrays")
    state["deck"] = [card_instance(c, catalog) for c in state["deck"]]
    state["relics"] = [entity_id(r) for r in state["relics"]]
    for key in ("hp", "max_hp", "gold", "elites_defeated"):
        if not isinstance(state[key], (float, int)) or not math.isfinite(state[key]):
            raise ReplayError(f"non-finite state value: {key}")
    if (
        not 0 <= state["hp"] <= state["max_hp"]
        or state["max_hp"] <= 0
        or state["gold"] < 0
    ):
        raise ReplayError("invalid resource state")
    if not state["boss_id"] or state["elites_defeated"] < 0:
        raise ReplayError(
            "the predetermined current-act boss and elite count are required"
        )
    damage = state.get("previous_combat_damage")
    if damage is not None and (
        not isinstance(damage, (int, float)) or not math.isfinite(damage) or damage < 0
    ):
        raise ReplayError("invalid previous-combat damage")
    return state


def replay_run(run, catalog, config):
    if run.get("schema") != SCHEMA or "initial_state" not in run or "events" not in run:
        raise ReplayError(
            "native .run lacks certified initial_state and ordered decision events; enrichment required"
        )
    if run.get("state_provenance") not in {
        "instrumented_pre_decision",
        "verified_forward_replay",
        "exact_native_forward",
        "synthetic",
    }:
        raise ReplayError(
            "state_provenance must certify how pre-decision snapshots were obtained"
        )
    meta = history_record(run)
    state = validate_state(run["initial_state"], catalog)
    rows = []
    last_floor = 0
    last_act = 1
    seen_choices = set()
    for event in run["events"]:
        floor = event["floor"]
        act = event["act"]
        if not isinstance(floor, int) or floor < last_floor or act < last_act:
            raise ReplayError("events must be in chronological floor/act order")
        kind = event["type"]
        if act != last_act and kind != "state":
            raise ReplayError(
                "act transitions require a state update with boss_id and reset elite count"
            )
        if kind == "state":
            patch = event["values"]
            allowed = {
                "hp",
                "max_hp",
                "gold",
                "relics",
                "boss_id",
                "elites_defeated",
                "previous_combat_damage",
                "deck",
            }
            if set(patch) - allowed:
                raise ReplayError(f"unsupported state fields: {set(patch) - allowed}")
            if act != last_act and not {"boss_id", "elites_defeated"} <= patch.keys():
                raise ReplayError("act transition lacks boss_id or elites_defeated")
            state.update(deepcopy(patch))
            state = validate_state(state, catalog)
        elif kind == "gain_card":
            state["deck"].append(card_instance(event["card"], catalog))
        elif kind in {"remove_card", "upgrade_card"}:
            card = card_instance(event["card"], catalog)
            index = next(
                (
                    i
                    for i, old in enumerate(state["deck"])
                    if old["id"] == card["id"] and old["upgraded"] == card["upgraded"]
                ),
                None,
            )
            if index is None:
                raise ReplayError(f"cannot {kind} absent card: {card}")
            if kind == "remove_card":
                state["deck"].pop(index)
            else:
                state["deck"][index]["upgraded"] = True
        elif kind == "choice":
            choice_id = str(event["choice_id"])
            if choice_id in seen_choices:
                raise ReplayError(f"duplicate choice_id: {choice_id}")
            seen_choices.add(choice_id)
            options = [card_instance(c, catalog) for c in event["options"]]
            ids = [c["id"] for c in options]
            if len(ids) != 3 or len(set(ids)) != 3:
                raise ReplayError("only three distinct offered cards are supported")
            chosen = (
                entity_id(event["chosen"]) if event.get("chosen") is not None else None
            )
            if chosen is not None and chosen not in ids:
                raise ReplayError("chosen card was not offered")
            boss_reward = bool(event["is_boss_reward"])
            local_floor = event["act_floor"]
            if (
                not isinstance(local_floor, int)
                or local_floor < 1
                or floor < local_floor
            ):
                raise ReplayError("invalid floor/act_floor")
            phase = phase_for(act, local_floor, boss_reward, config)
            counts = Counter(c["id"] for c in state["deck"])
            n = len(state["deck"])
            types = Counter(catalog[c["id"]]["type"] for c in state["deck"])
            base = dict(
                run_id=meta["run_id"],
                choice_id=choice_id,
                player_token=meta["player_token"],
                started_at=meta["started_at"],
                ended_at=meta["ended_at"],
                version=meta["version"],
                won=meta["won"],
                floor=floor,
                act=act,
                phase=phase,
                is_boss_reward=int(boss_reward),
                deck_size=n,
                attack_fraction=types["ATTACK"] / max(n, 1),
                skill_fraction=types["SKILL"] / max(n, 1),
                power_fraction=types["POWER"] / max(n, 1),
                upgraded_fraction=sum(c["upgraded"] for c in state["deck"]) / max(n, 1),
                hp=state["hp"],
                hp_fraction=state["hp"] / state["max_hp"],
                max_hp=state["max_hp"],
                gold=state["gold"],
                relic_count=len(state["relics"]),
                relics=list(state["relics"]),
                boss_id=state["boss_id"],
                elites_defeated=state["elites_defeated"],
                deck_counts=dict(counts),
                placebo=(
                    int(state["previous_combat_damage"] > 0)
                    if state.get("previous_combat_damage") is not None
                    else None
                ),
            )
            for target in ids:
                if catalog[target]["character"] != config.character or catalog[
                    target
                ].get("multiplayer_only"):
                    continue
                competitors = sorted(c for c in ids if c != target)
                rarity_counts = Counter(catalog[c]["rarity"] for c in competitors)
                offered_upgrades = {
                    card["id"]: int(card["upgraded"]) for card in options
                }
                rows.append(
                    dict(
                        base,
                        card_id=target,
                        rarity=catalog[target]["rarity"],
                        treatment=int(chosen == target),
                        k_x=counts[target],
                        copies="0" if counts[target] == 0 else "1+",
                        competitor_ids=competitors,
                        target_offered_upgraded=offered_upgrades[target],
                        competitor_1_upgraded=offered_upgrades[competitors[0]],
                        competitor_2_upgraded=offered_upgrades[competitors[1]],
                        competitor_common=rarity_counts["COMMON"],
                        competitor_uncommon=rarity_counts["UNCOMMON"],
                        competitor_rare=rarity_counts["RARE"],
                        competitor_in_deck=sum(counts[c] > 0 for c in competitors),
                    )
                )
            # All targets at the same screen share one PRE-choice snapshot.
            if chosen:
                state["deck"].append(deepcopy(options[ids.index(chosen)]))
        else:
            raise ReplayError(f"unknown event type: {kind}")
        last_floor, last_act = floor, act
    return rows
