"""Public replay and candidate-player history collection, with persistent response caches."""

import json
import time
import zlib
from functools import lru_cache
from pathlib import Path

import httpx

from .download import BASE, request
from .io import read_records, sha256, write_json, write_jsonl
from .schema import HISTORY_SUMMARY_SCHEMA, ensure_utc_iso, load_history


@lru_cache(maxsize=1)
def _history_snapshot(path, config, mtime_ns):
    return load_history(path, config)


def collect_player_history(candidates_path, output, config, delay=4.1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    candidates = list(read_records(candidates_path))
    players = {}
    for row in candidates:
        if row.get("player_token") and row.get("username"):
            players.setdefault(row["player_token"], row["username"])
    all_records, audit = {}, []
    with httpx.Client(
        timeout=httpx.Timeout(90, connect=30), follow_redirects=True
    ) as client:
        for number, (token, username) in enumerate(sorted(players.items()), 1):
            directory = output / "responses" / token
            directory.mkdir(parents=True, exist_ok=True)
            records = {}
            try:
                for page in range(1, 1001):
                    destination = directory / f"page-{page:04}.json"
                    if destination.exists():
                        data = json.loads(destination.read_text(encoding="utf-8"))
                    else:
                        response = request(
                            client,
                            "GET",
                            BASE + "/api/runs/list",
                            params={
                                "username": username,
                                "ascension": config.ascension,
                                "players": 1,
                                "game_mode": "standard",
                                "limit": 100,
                                "page": page,
                            },
                        )
                        data = response.json()
                        write_json(destination, data)
                        time.sleep(delay)
                    rows = data.get("runs", [])
                    for row in rows:
                        if row.get("player_token") != token:
                            raise ValueError(
                                "historical account token mismatch; username is not sufficient evidence"
                            )
                        if (
                            row.get("ascension") != config.ascension
                            or row.get("game_mode") != "standard"
                        ):
                            raise ValueError("historical API scope mismatch")
                        available = ensure_utc_iso(row["submitted_at"])
                        record = dict(
                            schema=HISTORY_SUMMARY_SCHEMA,
                            run_id=row["run_hash"],
                            player_token=token,
                            version=row["build_id"],
                            character=row["character"],
                            ascension=row["ascension"],
                            mode=row["game_mode"],
                            player_count=1,
                            won=int(row["win"]),
                            was_abandoned=bool(row.get("was_abandoned")),
                            completed_floors=max(
                                0,
                                row["floors_reached"]
                                - int(bool(row.get("was_abandoned"))),
                            ),
                            outcome_available_at=available,
                            historical_query=dict(
                                username=username,
                                ascension=config.ascension,
                                players=1,
                                game_mode="standard",
                            ),
                        )
                        records[record["run_id"]] = record
                    if len(rows) < 100:
                        break
                else:
                    raise ValueError("historical pagination exceeded safety bound")
                all_records.update(records)
                audit.append(
                    dict(
                        player_token=token,
                        complete=True,
                        n=len(records),
                        wins=sum(r["won"] for r in records.values()),
                    )
                )
            except (RuntimeError, ValueError, httpx.HTTPError) as exc:
                audit.append(dict(player_token=token, complete=False, reason=str(exc)))
            write_jsonl(output / "history.jsonl", all_records.values())
            write_json(
                output / "history_audit.json",
                dict(
                    players=audit,
                    candidate_players=len(players),
                    complete=all(a["complete"] for a in audit)
                    and number == len(players),
                    timing="Server submission time is an upper bound on completion, used conservatively for pre-run U.",
                    scope="All versions, A10 standard solo, for candidate accounts; other players are irrelevant to their N/WR.",
                    modifiers="Historical list API exposes standard mode but not the full modifiers payload.",
                ),
            )
            print(
                json.dumps(
                    dict(
                        history_players=number,
                        total_players=len(players),
                        historical_runs=len(all_records),
                        player_complete=audit[-1]["complete"],
                    )
                ),
                flush=True,
            )
    return dict(
        players=len(players),
        historical_runs=len(all_records),
        complete=all(a["complete"] for a in audit),
    )


def header_rejection(header, config):
    if header.get("build_id") not in config.versions:
        return "outside_target_version"
    if (
        header.get("character") != config.character
        or header.get("ascension") != config.ascension
    ):
        return "outside_character_or_ascension"
    if (
        header.get("player_count") != 1
        or header.get("game_mode") != "standard"
        or header.get("modifiers")
    ):
        return "outside_standard_solo"
    if any(mod.get("affects_gameplay") for mod in header.get("mods", [])):
        return "gameplay_affecting_mod_enabled"
    if header.get("replay_version") not in {7, 8, 9}:
        return "unsupported_replay_schema"
    return None


def collect_replays(candidates_path, output, config, delay=0.6, history_directory=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = []
    rows = list(read_records(candidates_path))
    with httpx.Client(
        timeout=httpx.Timeout(120, connect=30), follow_redirects=True
    ) as client:
        for number, row in enumerate(rows, 1):
            run_hash = row["run_hash"]
            destination = output / f"{run_hash}.jsonl.gz"
            rejection_path = output / f"{run_hash}.rejected.json"
            native_path = output / f"{run_hash}.run"
            try:
                if history_directory:
                    history_directory = Path(history_directory)
                    try:
                        history_audit = json.loads(
                            (history_directory / "history_audit.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        player_audit = next(
                            (
                                p
                                for p in history_audit["players"]
                                if p["player_token"] == row["player_token"]
                            ),
                            None,
                        )
                        if player_audit and player_audit["complete"]:
                            history_path = history_directory / "history.jsonl"
                            history = _history_snapshot(
                                history_path, config, history_path.stat().st_mtime_ns
                            )
                            player = history.loc[
                                history.player_token == row["player_token"]
                            ]
                            n = len(player)
                            wr = float(player.won.mean()) if n else 0
                            eligible = config.player_eligible(n, wr)
                            if not eligible:
                                audit.append(
                                    dict(
                                        run_id=run_hash,
                                        accepted=False,
                                        reason="outside_configured_player_whitelist",
                                    )
                                )
                                continue
                    except (ValueError, OSError):
                        pass  # History collection is still committing its next response.
                if rejection_path.exists():
                    previous = json.loads(rejection_path.read_text(encoding="utf-8"))
                    if header_rejection(previous["header"], config):
                        audit.append(
                            {
                                key: value
                                for key, value in previous.items()
                                if key != "header"
                            }
                        )
                        continue
                    rejection_path.unlink()
                if not destination.exists():
                    # Failed lookups need the same pacing as successful downloads.
                    time.sleep(delay)
                    partial = destination.with_suffix(destination.suffix + ".part")
                    with client.stream(
                        "GET", BASE + f"/api/runs/{run_hash}/replay"
                    ) as response:
                        response.raise_for_status()
                        header_buffer = b""
                        decoder = None
                        header = None
                        with partial.open("wb") as stream:
                            for chunk in response.iter_raw():
                                stream.write(chunk)
                                if header is None:
                                    if decoder is None:
                                        decoder = (
                                            zlib.decompressobj(16 + zlib.MAX_WBITS)
                                            if chunk[:2] == b"\x1f\x8b"
                                            else False
                                        )
                                    header_buffer += (
                                        decoder.decompress(chunk) if decoder else chunk
                                    )
                                    if b"\n" in header_buffer:
                                        header = json.loads(
                                            header_buffer.split(b"\n", 1)[0]
                                        )
                                        reason = header_rejection(header, config)
                                        if reason:
                                            break
                        if header is None:
                            raise ValueError("replay has no complete header")
                        reason = header_rejection(header, config)
                        if reason:
                            record = dict(
                                run_id=run_hash,
                                accepted=False,
                                reason=reason,
                                header=header,
                            )
                            write_json(rejection_path, record)
                            partial.unlink(missing_ok=True)
                            audit.append(
                                {
                                    key: value
                                    for key, value in record.items()
                                    if key != "header"
                                }
                            )
                            time.sleep(delay)
                            continue
                    # Verify every JSON record and gzip trailer before committing.
                    sum(1 for _ in read_records(partial))
                    partial.replace(destination)
                    time.sleep(delay)
                if not native_path.exists():
                    native = request(
                        client, "GET", BASE + f"/api/runs/shared/{run_hash}"
                    ).json()
                    native["run_hash"], native["player_token"] = (
                        run_hash,
                        row["player_token"],
                    )
                    native["submitted_at"] = row.get("submitted_at")
                    write_json(native_path, native)
                    time.sleep(delay)
                audit.append(
                    dict(
                        run_id=run_hash,
                        accepted=True,
                        replay_sha256=sha256(destination),
                        native_sha256=sha256(native_path),
                    )
                )
            except (ValueError, RuntimeError, httpx.HTTPError, OSError) as exc:
                audit.append(
                    dict(
                        run_id=run_hash, accepted=False, retryable=True, reason=str(exc)
                    )
                )
            finally:
                write_json(
                    output / "collection_audit.json",
                    dict(
                        processed=number,
                        total=len(rows),
                        accepted=sum(r["accepted"] for r in audit),
                        records=audit,
                    ),
                )
                if number % 20 == 0:
                    print(
                        json.dumps(
                            dict(
                                replays_processed=number,
                                total=len(rows),
                                accepted=sum(r["accepted"] for r in audit),
                            )
                        ),
                        flush=True,
                    )
    return dict(processed=len(rows), accepted=sum(r["accepted"] for r in audit))
