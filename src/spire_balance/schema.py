"""The strict boundary between native exports and decision-time evidence."""

import json
from datetime import UTC, datetime
from pathlib import Path

from .io import read_records

SCHEMA = "spire-balance/v1"
HISTORY_SUMMARY_SCHEMA = "spire-balance/history-summary/v1"


def entity_id(value):
    if isinstance(value, dict):
        value = value["id"]
    return str(value).split(".")[-1].upper()


def ensure_utc_iso(value: str) -> str:
    """Attach explicit UTC 'Z' suffix only when an ISO timestamp omits timezone info."""
    dt = datetime.fromisoformat(value)
    return value if dt.tzinfo is not None else f"{value}Z"


def timestamp(value):
    if isinstance(value, (int, float)):
        return float(value)
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        raise ValueError("timestamps require an explicit UTC offset")
    return dt.astimezone(UTC).timestamp()


def catalog_from(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cards = data if isinstance(data, list) else data["cards"]
    result = {}
    rarity_aliases = {"WHITE": "COMMON", "BLUE": "UNCOMMON", "GOLD": "RARE"}
    for card in cards:
        card = dict(card)
        key = entity_id(card)
        if key in result:
            raise ValueError(f"duplicate card ID: {key}")
        rarity = str(card.get("rarity_key", card.get("rarity", ""))).upper()
        card["rarity"] = rarity_aliases.get(rarity, rarity)
        card["type"] = str(card.get("type_key", card.get("type", ""))).upper()
        card["character"] = entity_id(card.get("character", card.get("color", "")))
        card["id"] = key
        if card["rarity"] not in {
            "COMMON",
            "UNCOMMON",
            "RARE",
            "BASIC",
            "SPECIAL",
            "CURSE",
            "STATUS",
            "ANCIENT",
            "EVENT",
            "TOKEN",
            "QUEST",
        }:
            raise ValueError(f"unknown rarity for {key}: {card['rarity']}")
        if card["type"] not in {"ATTACK", "SKILL", "POWER", "CURSE", "STATUS", "QUEST"}:
            raise ValueError(f"unknown card type for {key}: {card['type']}")
        result[key] = card
    return result


def history_record(run):
    """Native records support eligibility, but never supply a pre-choice deck."""
    if run.get("schema") == HISTORY_SUMMARY_SCHEMA:
        required = [
            "run_id",
            "player_token",
            "version",
            "character",
            "ascension",
            "mode",
            "player_count",
            "won",
            "completed_floors",
            "outcome_available_at",
        ]
        missing = [key for key in required if key not in run]
        if missing:
            raise ValueError(f"incomplete historical summary: {missing}")
        record = {key: run[key] for key in required}
        record.update(
            started_at=None,
            ended_at=None,
            was_abandoned=run.get("was_abandoned", False),
            is_custom_game=False,
            modifiers=[],
            historical_source="codex_filtered_run_list",
        )
        record["outcome_available_at"] = timestamp(record["outcome_available_at"])
        if (
            not record["run_id"]
            or record["won"] not in (0, 1, True, False)
            or not record["player_token"]
        ):
            raise ValueError("identified, binary historical result required")
        record["character"] = entity_id(record["character"])
        record["won"] = int(record["won"])
        return record
    if run.get("schema") == SCHEMA:
        required = [
            "run_id",
            "player_token",
            "version",
            "character",
            "ascension",
            "mode",
            "player_count",
            "won",
            "started_at",
            "ended_at",
            "completed_floors",
        ]
        missing = [k for k in required if k not in run]
        if missing:
            raise ValueError(f"missing run metadata: {missing}")
        record = {k: run[k] for k in required}
        record["was_abandoned"] = run.get("was_abandoned", False)
        record["is_custom_game"] = run.get("is_custom_game", False)
        record["modifiers"] = run.get("modifiers", [])
    else:
        players = run.get("players", [])
        floors = sum(len(act) for act in run.get("map_point_history", []))
        # An abandoned first node is excluded; a combat death is still a valid loss.
        completed = max(0, floors - int(bool(run.get("was_abandoned"))))
        record = dict(
            run_id=run.get("run_hash"),
            player_token=run.get("player_token"),
            version=run.get("build_id"),
            character=players[0].get("character") if players else None,
            ascension=run.get("ascension"),
            mode=run.get("game_mode"),
            player_count=len(players),
            won=run.get("win"),
            started_at=run.get("start_time"),
            ended_at=(run.get("start_time", 0) + run.get("run_time", 0)),
            completed_floors=completed,
            was_abandoned=run.get("was_abandoned", False),
            is_custom_game=run.get("is_custom_game", False),
            modifiers=run.get("modifiers", []),
        )
    if not record["run_id"] or record["won"] not in (True, False, 0, 1):
        raise ValueError("a run ID and binary final outcome are required")
    if not record["character"] or record["started_at"] is None:
        raise ValueError("character and start time are required")
    record["character"] = entity_id(record["character"])
    record["started_at"] = timestamp(record["started_at"])
    record["ended_at"] = timestamp(record["ended_at"])
    if run.get("schema") == SCHEMA:
        available = run.get("outcome_available_at", record["ended_at"])
    else:
        available = run.get("submitted_at")
        if isinstance(available, str):
            # Codex server serializes its UTC database timestamp without an offset.
            available = ensure_utc_iso(available)
    # Native run_time excludes some paused time; start_time+run_time is not a
    # certified wall-clock completion bound and cannot feed time-safe U.
    record["outcome_available_at"] = (
        timestamp(available) if available is not None else None
    )
    if record["ended_at"] < record["started_at"]:
        raise ValueError("run ends before it starts")
    record["won"] = int(record["won"])
    return record


def in_history_scope(record, config):
    return (
        record["ascension"] == config.ascension
        and record["mode"] == "standard"
        and record["player_count"] == 1
        and not record["is_custom_game"]
        and not record["modifiers"]
        and bool(record["player_token"])
        and not (record["was_abandoned"] and record["completed_floors"] < 1)
    )


def load_history(path, config):
    import pandas as pd

    records = {}
    for run in read_records(path):
        record = history_record(run)
        if not in_history_scope(record, config):
            continue
        key = record["run_id"]
        if key in records and records[key] != record:
            raise ValueError(f"conflicting historical duplicate run: {key}")
        records[key] = record
    if not records:
        raise ValueError(
            "no identified A10 standard solo history after scope filtering"
        )
    return pd.DataFrame(records.values())
