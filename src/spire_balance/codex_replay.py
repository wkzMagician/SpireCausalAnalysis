"""Convert Codex v8/v9 journals to certified pre-choice snapshots.

Deck, HP, gold and relics advance only with earlier journal events. Native floor
resources are checksums, never values used to repair or fill a snapshot.
"""

import csv
import io
import json
import re
from copy import deepcopy
from pathlib import Path

from .collection import header_rejection
from .io import read_records, sha256, write_json, write_jsonl
from .schema import SCHEMA, catalog_from, entity_id, history_record


def table(value):
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if not isinstance(value, str):
        raise ValueError("journal table must be a list or packed CSV table")
    header, _, body = value.partition("\n")
    match = re.fullmatch(r"\[(\d+)\]\{(.+)\}", header)
    if not match:
        raise ValueError("unsupported packed journal table")
    columns = [field.split(":", 1) for field in match[2].split(",")]
    result = []
    for cells in csv.reader(io.StringIO(body)):
        if len(cells) != len(columns):
            raise ValueError("packed table column count mismatch")
        row = {}
        for (name, kind), value in zip(columns, cells, strict=True):
            if not value:
                row[name] = None
            elif kind.rstrip("?") == "int":
                row[name] = int(value)
            elif kind.rstrip("?") == "bool":
                if value.lower() not in {"true", "false", "1", "0"}:
                    raise ValueError("invalid packed boolean")
                row[name] = value.lower() in {"true", "1"}
            else:
                row[name] = value
        result.append(row)
    if len(result) != int(match[1]):
        raise ValueError("packed table row count mismatch")
    return result


def card_row(row):
    return dict(id=entity_id(row), upgraded=bool(row.get("up", 0)))


def convert_replay(events, native, config, character_definition):
    if not events or events[0].get("t") != "header":
        raise ValueError("journal must start with a header")
    header = events[0]
    reason = header_rejection(header, config)
    if reason:
        raise ValueError(reason)
    meta = history_record(native)
    for key, expected in [
        ("character", meta["character"]),
        ("build_id", meta["version"]),
        ("ascension", meta["ascension"]),
        ("seed", native["seed"]),
        ("start_time", native["start_time"]),
    ]:
        if header.get(key) != expected:
            raise ValueError(f"journal/native mismatch: {key}")
    floor_stats = {}
    act_offsets = {1: 0}
    floor = 0
    for _act_number, nodes in enumerate(native["map_point_history"], 1):
        for node in nodes:
            floor += 1
            if len(node.get("player_stats", [])) == 1:
                floor_stats[floor] = (node, node["player_stats"][0])
    deck = {int(c["c"]): card_row(c) for c in table(header.get("starting_deck"))}
    if not deck:
        raise ValueError("journal omits initial permanent deck")
    relics = [entity_id(r) for r in header.get("starting_relics", [])]
    state = dict(
        deck=list(deck.values()),
        relics=relics,
        hp=None,
        max_hp=header.get("starting_max_hp"),
        gold=character_definition["starting_gold"],
        boss_id=None,
        elites_defeated=0,
        previous_combat_damage=None,
    )
    pending, choices, rejected = {}, [], []
    current_act, current_room, combat_victories = 1, {}, set()
    checksum_count = 0
    checkpoints_checked = 0
    deck_uncertain = False
    deferred_damage = 0
    hp_certified = False
    in_combat = False
    observer_from_unknown = False
    prefix_fault = False
    last_floor = 0
    checksum_failures = []
    observed_upgrades = set()

    def snapshot(event, offer, chosen):
        nonlocal choices
        why = None
        options = offer.get("options")
        if not isinstance(options, list):
            options = table(options)
        ids = [
            entity_id(o["option_id"])
            for o in options
            if o.get("presented", True) and o.get("selectable", True)
        ]
        if len(ids) != 3 or len(set(ids)) != 3:
            why = "not_three_distinct_selectable_cards"
        if chosen is not None and chosen not in ids:
            why = "acquired_card_not_in_current_offer"
        # AfterCardObtained is emitted after pickup hooks. Exclude this pre-existing
        # resource-changing relic until its hook ordering is separately supported.
        if {"CERAMIC_FISH", "LUCKY_FYSH", "BING_BONG"}.intersection(state["relics"]):
            why = "pickup_resource_hook_before_acquire_requires_additional_timing_evidence"
        if state["hp"] is None or state["max_hp"] is None or state["boss_id"] is None:
            why = "missing_pre_choice_resource_or_predetermined_boss"
        if deck_uncertain:
            why = "ambiguous_card_remap_without_later_deck_snapshot"
        if not hp_certified or prefix_fault:
            why = "pre_decision_prefix_has_uncertain_hp_or_recording_gap"
        absolute_floor = int(event["floor"])
        act = int(event["act"])
        if act not in act_offsets:
            why = "journal_omits_pre_decision_act_boundary"
        if why:
            rejected.append(
                dict(
                    decision_id=offer.get("decision_id"),
                    floor=absolute_floor,
                    reason=why,
                )
            )
            return
        before = deepcopy(state)
        before["deck"] = deepcopy(list(deck.values()))
        choices.append(
            dict(
                before=before,
                floor=absolute_floor,
                act=act,
                act_floor=absolute_floor - act_offsets[act],
                is_boss_reward=current_room.get("point_type") == "boss"
                or current_room.get("room_type") == "boss"
                or current_room.get("kind") == "boss"
                or (
                    current_room.get("id") is not None
                    and entity_id(current_room["id"]) == entity_id(state["boss_id"])
                ),
                choice_id=f"{offer['decision_id']}:{offer.get('offer_generation', 0)}",
                options=[
                    dict(id=entity_id(o["option_id"]), upgraded=bool(o.get("up", 0)))
                    for o in options
                    if o.get("presented", True) and o.get("selectable", True)
                ],
                chosen=chosen,
            )
        )

    for sequence, event in enumerate(events[1:], 1):
        kind = event["t"]
        if (
            event.get("s") != sequence
            or int(event.get("floor", last_floor)) < last_floor
        ):
            prefix_fault = True
        last_floor = max(last_floor, int(event.get("floor", last_floor)))
        if kind in {"fault", "reload", "replay_fault"}:
            prefix_fault = True
            continue
        mine = event.get("mine") is not False
        if kind == "act":
            act = int(event["act"])
            if act != current_act:
                act_offsets[act] = int(event["floor"])
                state["boss_id"], state["elites_defeated"] = None, 0
                current_act = act
        elif kind == "map":
            if int(event["act"]) == current_act:
                state["boss_id"] = event.get("boss")
        elif kind == "room":
            current_room = event
        elif kind == "deck":
            cards = table(event.get("cards"))
            deck = {int(c["c"]): card_row(c) for c in cards}
            deck_uncertain = False
        elif kind == "remap":
            if event.get("in_process") is False:
                prefix_fault = True
            mapping = {int(c["from"]): int(c["to"]) for c in table(event.get("cards"))}
            if event.get("exact") is False:
                deck_uncertain = True
                continue
            updated = {mapping.get(c, c): value for c, value in deck.items()}
            if len(updated) != len(deck):
                raise ValueError("permanent-card remap collision")
            deck = updated
        elif kind == "hp" and mine and event.get("dst") == "player":
            # Heal hooks emit an absolute HP snapshot before the enclosing damage
            # hook emits its hit. hp-d is the actual pre-heal HP; account for that
            # already-observed damage once, rather than subtracting it twice.
            if hp_certified and state["hp"] is not None and event.get("d") is not None:
                observed_before_change = event["hp"] - event["d"]
                deferred_damage += max(0, state["hp"] - observed_before_change)
            elif not hp_certified:
                deferred_damage = 0
                observer_from_unknown = in_combat
            state["hp"] = event["hp"]
            hp_certified = True
        elif kind == "hit" and mine and event.get("dst") == "player":
            if state["hp"] is None:
                hp_certified = False
                continue
            damage = max(0, int(event["dmg"]) - int(event.get("overkill") or 0))
            if observer_from_unknown or (
                event.get("hp_mods") and deferred_damage < damage
            ):
                hp_certified = False
            accounted = min(deferred_damage, damage)
            deferred_damage -= accounted
            state["hp"] = max(0, state["hp"] - (damage - accounted))
        elif kind == "max_hp" and mine and event.get("dst") == "player":
            state["max_hp"] = event["max_hp"]
            if "hp" in event:
                state["hp"] = event["hp"]
            elif state["hp"] is not None:
                state["hp"] = min(state["hp"], state["max_hp"])
        elif kind == "gold" and mine:
            state["gold"] = event["gold"]
        elif kind == "buy_start" and event.get("gold_before") is not None:
            state["gold"] = event["gold_before"]
        elif kind == "buy" and event.get("gold_on_hand") is not None:
            state["gold"] = event["gold_on_hand"]
        elif kind == "relic" and mine:
            relic = entity_id(event)
            if relic not in state["relics"]:
                state["relics"].append(relic)
        elif kind == "relic_lost" and mine:
            relic = entity_id(event)
            if relic in state["relics"]:
                state["relics"].remove(relic)
        elif kind == "combat_end":
            in_combat = False
            observer_from_unknown = False
            deferred_damage = 0
            state["previous_combat_damage"] = event.get("hp_lost_total")
            combat_id = event.get("combat_id")
            if event.get("result") == "victory" and combat_id not in combat_victories:
                combat_victories.add(combat_id)
                if (
                    current_room.get("point_type") == "elite"
                    or current_room.get("kind") == "elite"
                ):
                    state["elites_defeated"] += 1
        elif kind == "combat_start":
            in_combat = True
            observer_from_unknown = False
        elif kind == "decision" and event.get("decision_type") == "card_reward":
            pending[event["decision_id"]] = event
        elif kind == "acquire" and mine:
            decision_id = event.get("decision_id")
            offer = (
                pending.pop(decision_id, None)
                if event.get("source") == "reward"
                else None
            )
            if offer:
                snapshot(event, offer, entity_id(event))
            c = int(event["c"])
            option_up = (
                next(
                    (
                        o.get("up", 0)
                        for o in table(offer.get("options"))
                        if entity_id(o["option_id"]) == entity_id(event)
                    ),
                    0,
                )
                if offer
                else event.get("up", 0)
            )
            deck[c] = dict(
                id=entity_id(event), upgraded=bool(option_up or c in observed_upgrades)
            )
        elif kind == "outcome" and event.get("decision_type") == "card_reward":
            offer = pending.pop(event.get("decision_id"), None)
            if offer and event.get("outcome") in {"skip", "decline", "reroll"}:
                snapshot(event, offer, None)
        elif kind == "remove" and mine:
            c = int(event["c"])
            if c in deck:
                del deck[c]
        elif kind == "upgrade" and mine:
            c = int(event["c"])
            observed_upgrades.add(c)
            if c in deck:
                deck[c]["upgraded"] = True
        elif kind == "room_exit" and int(event.get("depth", 1)) == 1:
            node_floor = int(event["floor"])
            if node_floor in floor_stats:
                _, observed = floor_stats[node_floor]
                checkpoints_checked += 1
                checkpoint_matches = True
                for name, native_name in [
                    ("hp", "current_hp"),
                    ("max_hp", "max_hp"),
                    ("gold", "current_gold"),
                ]:
                    if observed.get(native_name) != state[name]:
                        checkpoint_matches = False
                        checksum_failures.append(
                            dict(
                                floor=node_floor,
                                resource=name,
                                replay=state[name],
                                native=observed.get(native_name),
                            )
                        )
                checksum_count += int(checkpoint_matches)
    if not choices:
        raise ValueError("no certified resolved three-card decisions")
    canonical = dict(
        schema=SCHEMA,
        state_provenance="verified_forward_replay",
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
    for choice in choices:
        before = choice.pop("before")
        canonical["events"].append(
            dict(type="state", floor=choice["floor"], act=choice["act"], values=before)
        )
        canonical["events"].append(dict(type="choice", **choice))
    return canonical, dict(
        checkpoints_verified=checksum_count,
        checkpoints_checked=checkpoints_checked,
        resolved_choices=len(choices),
        excluded_choices=rejected,
        unresolved_decisions=len(pending),
        checksum_failures=checksum_failures,
        terminal_record_present=any(event["t"] == "end" for event in events),
        header_reload_count=header.get("reloads", 0),
    )


def convert_directory(pairs, definitions, output, config, metrics_directory=None):
    pairs, definitions, output = Path(pairs), Path(definitions), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runs, audit = [], []
    index_path = pairs.parent / "candidates.jsonl"
    indexed = (
        {r["run_hash"]: r for r in read_records(index_path)}
        if index_path.exists()
        else {}
    )
    for native_path in sorted(pairs.glob("*.run")):
        run_hash = native_path.stem
        try:
            native = json.loads(native_path.read_text(encoding="utf-8"))
            if not native.get("submitted_at") and run_hash in indexed:
                native["submitted_at"] = indexed[run_hash].get("submitted_at")
            archive = definitions / native["build_id"]
            characters = json.loads(
                (archive / "characters.json").read_text(encoding="utf-8")
            )
            character = next(c for c in characters if c["id"] == config.character)
            events = list(read_records(pairs / f"{run_hash}.jsonl.gz"))
            run, checks = convert_replay(events, native, config, character)
            runs.append(run)
            audit.append(
                dict(
                    run_id=run_hash,
                    accepted=True,
                    native_sha256=sha256(native_path),
                    replay_sha256=sha256(pairs / f"{run_hash}.jsonl.gz"),
                    **checks,
                )
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            audit.append(dict(run_id=run_hash, accepted=False, reason=str(exc)))
    write_jsonl(output / "runs.jsonl", runs)
    write_json(
        output / "conversion_audit.json",
        dict(
            total=len(audit),
            accepted=len(runs),
            records=audit,
            index_sha256=sha256(index_path) if index_path.exists() else None,
        ),
    )
    # A single feature catalog is valid only if type/rarity/pool membership agree across patches.
    catalogs = [
        catalog_from(definitions / version / "cards.json")
        for version in config.versions
    ]
    fields = ("type", "rarity", "character", "multiplayer_only")
    for card_id in set.union(*(set(c) for c in catalogs)):
        values = [
            tuple(c.get(card_id, {}).get(field) for field in fields) for c in catalogs
        ]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"patch-specific feature catalog needed for {card_id}")
    final_catalog = catalogs[-1]
    if metrics_directory:
        per_card = {}
        for version in config.versions:
            path = Path(metrics_directory) / f"{version}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            expected = f"solo:standard:a{config.ascension}:{version}"
            if (
                data.get("bracket") != expected
                or data.get("character") != config.character
            ):
                raise ValueError("native Lift metadata scope mismatch")
            for row in data["rows"]:
                if (
                    row.get("upgraded")
                    or row.get("lift") is None
                    or not row.get("lift_n")
                ):
                    continue
                per_card.setdefault(entity_id(row), []).append(
                    dict(
                        version=version,
                        lift=float(row["lift"]) / 100,
                        n=int(row["lift_n"]),
                    )
                )
        for card_id, rows in per_card.items():
            if card_id in final_catalog:
                final_catalog[card_id]["native_lift"] = sum(
                    r["lift"] * r["n"] for r in rows
                ) / sum(r["n"] for r in rows)
                final_catalog[card_id]["native_lift_by_patch"] = rows
                final_catalog[card_id]["native_lift_scope"] = (
                    "All A10 standard solo, base-card API rows; not the selected replay/skill cohort"
                )
    write_json(output / "cards.json", list(final_catalog.values()))
    return dict(runs=len(runs), attempted=len(audit), output=str(output))
