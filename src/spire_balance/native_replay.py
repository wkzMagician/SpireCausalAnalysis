"""Exact forward state reconstruction from native Spire Codex .run trajectories.

Floors with a single unambiguous three-card reward and no same-floor concurrent
deck mutation emit certified pre-choice snapshots (`exact_native_forward`).
Paired journal replays (`verified_forward_replay`) always take precedence when
available, and serve as an empirical cross-check for native reconstruction.
"""

import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .io import read_records, write_json, write_jsonl
from .schema import SCHEMA, catalog_from, entity_id, history_record


def _def_id(raw):
    text = str(raw).split(".")[-1]
    if "_" not in text:
        text = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", text)
    return text.upper()


def _card_obj(raw):
    if isinstance(raw, str):
        return dict(id=entity_id(raw), upgraded=False)
    up = raw.get("current_upgrade_level", raw.get("upgraded", 0))
    return dict(id=entity_id(raw["id"]), upgraded=bool(up))


def _remove_one(deck, card_id, upgraded=None):
    for idx, item in enumerate(deck):
        if item["id"] == card_id and (upgraded is None or item["upgraded"] == upgraded):
            deck.pop(idx)
            return True
    for idx, item in enumerate(deck):
        if item["id"] == card_id:
            deck.pop(idx)
            return True
    return False


def _upgrade_one(deck, card_id):
    for item in deck:
        if item["id"] == card_id and not item["upgraded"]:
            item["upgraded"] = True
            return True
    return False


def _downgrade_one(deck, card_id):
    for item in deck:
        if item["id"] == card_id and item["upgraded"]:
            item["upgraded"] = False
            return True
    return False


def convert_native_run(native, config, character_definition, catalog):
    """Forward-replay a native .run object into canonical spire-balance/v1 events."""
    meta = history_record(native)
    if (
        meta["version"] not in config.versions
        or meta["character"] != config.character
        or meta["ascension"] != config.ascension
        or meta["mode"] != "standard"
        or meta["player_count"] != 1
        or meta["is_custom_game"]
        or meta["modifiers"]
    ):
        raise ValueError("native run outside configured target scope")

    deck = [
        dict(id=_def_id(cid), upgraded=False)
        for cid in character_definition.get("starting_deck", [])
    ]
    if meta["ascension"] >= 10 and "ASCENDERS_BANE" in catalog:
        deck.append(dict(id="ASCENDERS_BANE", upgraded=False))
    deck = [c for c in deck if c["id"] in catalog]
    if not deck:
        raise ValueError("empty starting deck after catalog filtering")

    relics = [_def_id(r) for r in character_definition.get("starting_relics", [])]
    acts_list = [entity_id(a) for a in native.get("acts", [])]

    hp = int(character_definition.get("starting_hp", 75))
    max_hp = int(character_definition.get("starting_hp", 75))
    gold = int(character_definition.get("starting_gold", 99))

    choices = []
    excluded = []
    abs_floor = 0
    prev_combat_damage = None
    deck_uncertain = False

    for act_idx, act_nodes in enumerate(native.get("map_point_history", []), 1):
        if act_idx > 3:
            break
        # Predetermined act identifier (recorded in run["acts"] regardless of survival)
        act_boss_proxy = (
            acts_list[act_idx - 1] if act_idx - 1 < len(acts_list) else f"ACT_{act_idx}"
        )
        elites_defeated = 0

        for local_floor, node in enumerate(act_nodes, 1):
            abs_floor += 1
            stats_list = node.get("player_stats", [])
            if len(stats_list) != 1:
                deck_uncertain = True
                continue
            ps = stats_list[0]
            map_type = str(node.get("map_point_type", "")).lower()
            rooms = node.get("rooms", [])
            room_types = {str(rm.get("room_type", "")).lower() for rm in rooms}
            is_boss = map_type == "boss" or "boss" in room_types
            is_elite = map_type == "elite" or "elite" in room_types

            # Update combat damage / healing / HP / max_hp to pre-choice state
            # On combat/boss floors, combat finishes before the card reward screen opens.
            cur_hp = ps.get("current_hp")
            cur_max_hp = ps.get("max_hp")
            cur_gold = ps.get("current_gold")
            dmg_taken = ps.get("damage_taken", 0) or 0

            if cur_max_hp is not None:
                max_hp = int(cur_max_hp)
            if cur_hp is not None:
                hp = max(0, min(int(cur_hp), max_hp))
            if cur_gold is not None:
                gold = max(0, int(cur_gold))

            raw_choices = ps.get("card_choices") or []
            has_same_floor_deck_ambiguity = bool(
                ps.get("cards_removed")
                or ps.get("cards_transformed")
                or ps.get("upgraded_cards")
                or ps.get("downgraded_cards")
                or ps.get("bought_colorless")
            )

            # Check if there is a clean, unambiguous 3-card reward
            if raw_choices:
                valid_options = [
                    _card_obj(c["card"])
                    for c in raw_choices
                    if isinstance(c, dict)
                    and isinstance(c.get("card"), dict)
                    and c["card"].get("id")
                    and entity_id(c["card"]["id"]) in catalog
                ]
                option_ids = [c["id"] for c in valid_options]
                picked = [
                    entity_id(c["card"]["id"])
                    for c in raw_choices
                    if c.get("was_picked") is True
                    and isinstance(c.get("card"), dict)
                    and c["card"].get("id")
                ]

                extra_gained = [
                    entity_id(g["id"])
                    for g in (ps.get("cards_gained") or [])
                    if isinstance(g, dict) and g.get("id")
                ]
                # Normal reward floor: cards_gained is either empty (skip) or exactly [picked[0]]
                gained_matches_pick = (
                    (not picked and not extra_gained)
                    or (len(picked) == 1 and extra_gained == picked)
                )

                reason = None
                if deck_uncertain:
                    reason = "prior_deck_uncertain"
                elif len(raw_choices) != 3 or len(option_ids) != 3 or len(set(option_ids)) != 3:
                    reason = "not_three_distinct_catalog_cards"
                elif len(picked) > 1 or (picked and picked[0] not in option_ids):
                    reason = "invalid_pick_selection"
                elif has_same_floor_deck_ambiguity or not gained_matches_pick:
                    reason = "same_floor_concurrent_deck_mutation"
                elif map_type in {"shop", "event", "ancient"}:
                    reason = "non_combat_reward_order_ambiguous"

                if reason is None:
                    elites_pre = elites_defeated + (1 if is_elite else 0)
                    before_state = dict(
                        deck=deepcopy(deck),
                        relics=list(relics),
                        hp=hp,
                        max_hp=max_hp,
                        gold=gold,
                        boss_id=act_boss_proxy,
                        elites_defeated=elites_pre,
                        previous_combat_damage=prev_combat_damage,
                    )
                    choices.append(
                        dict(
                            before=before_state,
                            floor=abs_floor,
                            act=act_idx,
                            act_floor=local_floor,
                            is_boss_reward=is_boss,
                            choice_id=f"native-f{abs_floor}",
                            options=valid_options,
                            chosen=picked[0] if picked else None,
                        )
                    )
                else:
                    excluded.append(dict(floor=abs_floor, reason=reason))

            # Advance deck & relic state with ALL mutations from this floor
            # 1. Cards gained (includes picked card from card_choices)
            gained_list = ps.get("cards_gained") or []
            if gained_list:
                for g in gained_list:
                    if isinstance(g, dict) and g.get("id"):
                        cobj = _card_obj(g)
                        if cobj["id"] in catalog:
                            deck.append(cobj)
            elif raw_choices:
                # Fallback if cards_gained omitted the picked card
                for c in raw_choices:
                    if c.get("was_picked") is True and isinstance(c.get("card"), dict):
                        cobj = _card_obj(c["card"])
                        if cobj["id"] in catalog:
                            deck.append(cobj)

            # 2. Cards transformed
            for tr in ps.get("cards_transformed") or []:
                if isinstance(tr, dict):
                    orig = tr.get("original_card")
                    fin = tr.get("final_card")
                    if isinstance(orig, dict) and orig.get("id"):
                        _remove_one(deck, entity_id(orig["id"]), bool(orig.get("current_upgrade_level", 0)))
                    if isinstance(fin, dict) and fin.get("id"):
                        cobj = _card_obj(fin)
                        if cobj["id"] in catalog:
                            deck.append(cobj)

            # 3. Cards removed
            for rem in ps.get("cards_removed") or []:
                if isinstance(rem, dict) and rem.get("id"):
                    _remove_one(deck, entity_id(rem["id"]), bool(rem.get("current_upgrade_level", 0)))
                elif isinstance(rem, str):
                    _remove_one(deck, entity_id(rem))

            # 4. Cards upgraded / downgraded
            for up_id in ps.get("upgraded_cards") or []:
                if isinstance(up_id, str):
                    _upgrade_one(deck, entity_id(up_id))
                elif isinstance(up_id, dict) and up_id.get("id"):
                    _upgrade_one(deck, entity_id(up_id["id"]))
            for dn_id in ps.get("downgraded_cards") or []:
                if isinstance(dn_id, str):
                    _downgrade_one(deck, entity_id(dn_id))
                elif isinstance(dn_id, dict) and dn_id.get("id"):
                    _downgrade_one(deck, entity_id(dn_id["id"]))

            # 5. Relics acquired / bought / removed
            for rc in ps.get("relic_choices") or []:
                if isinstance(rc, dict) and rc.get("was_picked") and rc.get("choice"):
                    rid = entity_id(rc["choice"])
                    if rid not in relics:
                        relics.append(rid)
            for br in ps.get("bought_relics") or []:
                rid = entity_id(br)
                if rid not in relics:
                    relics.append(rid)
            for rr in ps.get("relics_removed") or []:
                rid = entity_id(rr)
                if rid in relics:
                    relics.remove(rid)

            # 6. Combat counters
            if is_elite:
                elites_defeated += 1
            if map_type in {"monster", "elite", "boss"} or room_types & {"monster", "elite", "boss"}:
                prev_combat_damage = int(dmg_taken)

    if not choices:
        raise ValueError("no unambiguous three-card decisions in native run")

    # End-of-run deck consistency audit against final players[0].deck
    final_native_deck = Counter(
        entity_id(c["id"])
        for c in native["players"][0].get("deck", [])
        if isinstance(c, dict) and c.get("id") and entity_id(c["id"]) in catalog
    )
    reconstructed_final_deck = Counter(c["id"] for c in deck)
    final_deck_exact_match = reconstructed_final_deck == final_native_deck

    canonical = dict(
        schema=SCHEMA,
        state_provenance="exact_native_forward",
        run_id=meta["run_id"],
        player_token=meta["player_token"],
        version=meta["version"],
        character=meta["character"],
        ascension=meta["ascension"],
        mode=meta["mode"],
        player_count=1,
        won=meta["won"],
        started_at=meta["started_at"],
        ended_at=meta["ended_at"],
        outcome_available_at=meta.get("outcome_available_at"),
        completed_floors=meta["completed_floors"],
        was_abandoned=meta["was_abandoned"],
        initial_state=choices[0]["before"],
        events=[],
    )
    for ch in choices:
        before = ch.pop("before")
        canonical["events"].append(
            dict(type="state", floor=ch["floor"], act=ch["act"], values=before)
        )
        canonical["events"].append(dict(type="choice", **ch))

    audit = dict(
        run_id=meta["run_id"],
        resolved_choices=len(choices),
        excluded_choices=len(excluded),
        final_deck_exact_match=final_deck_exact_match,
    )
    return canonical, audit


def build_combined_runs(
    native_runs_path,
    verified_replay_runs_path,
    definitions_dir,
    cards_path,
    output_path,
    config,
):
    """Combine verified journal replays (preferred) with exact native .run reconstructions."""
    definitions_dir = Path(definitions_dir)
    catalog = catalog_from(cards_path)
    char_defs = {}
    for ver in config.versions:
        chars = json.loads((definitions_dir / ver / "characters.json").read_text(encoding="utf-8"))
        char_defs[ver] = next(c for c in chars if c["id"] == config.character)

    verified_by_id = {}
    if verified_replay_runs_path and Path(verified_replay_runs_path).exists():
        for r in read_records(verified_replay_runs_path):
            verified_by_id[r["run_id"]] = r

    combined = []
    stats = Counter()
    deck_matches = 0
    native_converted = 0
    seen = set()

    for native in read_records(native_runs_path):
        rid = native.get("run_hash")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        if rid in verified_by_id:
            combined.append(verified_by_id[rid])
            stats["from_verified_replay"] += 1
            continue
        try:
            ver = native.get("build_id")
            if ver not in char_defs:
                stats["skipped_version"] += 1
                continue
            canon, aud = convert_native_run(native, config, char_defs[ver], catalog)
            combined.append(canon)
            stats["from_exact_native"] += 1
            native_converted += 1
            deck_matches += int(aud["final_deck_exact_match"])
        except (ValueError, KeyError, TypeError):
            stats["native_rejected"] += 1

    # Also keep any verified replay runs not in native_runs_path
    for rid, r in verified_by_id.items():
        if rid not in seen:
            combined.append(r)
            stats["from_verified_replay_extra"] += 1

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, combined)
    summary = dict(
        total_runs=len(combined),
        counts=dict(stats),
        native_final_deck_match_rate=(
            deck_matches / native_converted if native_converted else None
        ),
    )
    write_json(output_path.with_suffix(".audit.json"), summary)
    return summary
