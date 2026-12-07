"""Audit the full ordinary-run pool before choosing an expanded research cohort."""

import gzip
import json
import time
from collections import Counter
from pathlib import Path

import httpx

from .download import BASE, request
from .io import read_records, sha256, write_json, write_jsonl


def fetch_native_index(output, config, max_pages=250, delay=4.1):
    output = Path(output)
    pages = output / "index-pages"
    pages.mkdir(parents=True, exist_ok=True)
    rows = {}
    page = 0
    complete, failure = False, None
    with httpx.Client(
        timeout=httpx.Timeout(90, connect=30), follow_redirects=True
    ) as client:
        for page in range(1, max_pages + 1):
            path = pages / f"page-{page:04}.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
            else:
                try:
                    data = request(
                        client,
                        "GET",
                        BASE + "/api/runs/list",
                        params={
                            "character": config.character,
                            "ascension": config.ascension,
                            "players": 1,
                            "limit": 100,
                            "page": page,
                        },
                    ).json()
                except (RuntimeError, httpx.HTTPError) as exc:
                    failure = str(exc)
                    break
                write_json(path, data)
                time.sleep(delay)
            current = data.get("runs", [])
            for row in current:
                rows[row["run_hash"]] = row
            if len(current) < 100:
                complete = True
                break
            if page % 10 == 0:
                print(
                    json.dumps(dict(native_index_pages=page, indexed_runs=len(rows))),
                    flush=True,
                )
    target = [
        r
        for r in rows.values()
        if r.get("build_id") in config.versions and r.get("game_mode") == "standard"
    ]
    identified = [r for r in target if r.get("player_token")]
    write_jsonl(output / "index.jsonl", rows.values())
    write_jsonl(output / "target-index.jsonl", target)
    write_jsonl(output / "candidates.jsonl", identified)
    audit = dict(
        complete=complete,
        failure=failure,
        pages=page,
        indexed_runs=len(rows),
        target_runs=len(target),
        identified_target_runs=len(identified),
        identified_accounts=len({r["player_token"] for r in identified}),
        source="Ordinary runs list; not restricted to runs with replay journals",
    )
    write_json(output / "index_audit.json", audit)
    return audit


def filter_native_pool(raw, output, config):
    """One compressed target shard per committed source page; retain anonymous counts."""
    raw, output = Path(raw), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    users, counts, metadata = Counter(), Counter(), {}
    by_run = {}
    source_pages = []
    for version in config.versions:
        source_pages.extend(sorted((raw / f"runs-{version}").glob("page-*.jsonl.gz")))
        static = raw / f"runs-{version}.jsonl.gz"
        if static.exists():
            source_pages.append(static)
    for number, source in enumerate(source_pages, 1):
        target = output / "shards" / source.parent.name / source.name
        provenance = target.with_suffix(target.suffix + ".source.json")
        digest = sha256(source)
        if (
            not target.exists()
            or not provenance.exists()
            or json.loads(provenance.read_text(encoding="utf-8"))["sha256"] != digest
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".writing")
            page_counts = Counter()
            with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as stream:
                for run in read_records(source):
                    page_counts["raw_runs"] += 1
                    players = run.get("players", [])
                    if (
                        run.get("build_id") not in config.versions
                        or run.get("ascension") != config.ascension
                        or run.get("game_mode") != "standard"
                        or len(players) != 1
                        or str(players[0].get("character", "")).split(".")[-1]
                        != config.character
                    ):
                        continue
                    page_counts["target_solo_runs"] += 1
                    page_counts["target_with_player_token"] += bool(
                        run.get("player_token")
                    )
                    if run.get("is_custom_game") or run.get("modifiers"):
                        page_counts["custom_or_modified"] += 1
                        continue
                    if (
                        run.get("was_abandoned")
                        and sum(map(len, run.get("map_point_history", []))) <= 1
                    ):
                        page_counts["first_floor_abandon"] += 1
                        continue
                    stream.write(
                        json.dumps(run, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
            partial.replace(target)
            write_json(
                provenance,
                dict(
                    source=str(source.resolve()),
                    sha256=digest,
                    counts=dict(page_counts),
                ),
            )
        page_meta = json.loads(provenance.read_text(encoding="utf-8"))
        counts.update(page_meta["counts"])
        for run in read_records(target):
            run_hash = run["run_hash"]
            if run_hash in by_run:
                continue
            token = run.get("player_token")
            by_run[run_hash] = dict(
                run_hash=run_hash,
                player_token=token,
                build_id=run["build_id"],
                ascension=run["ascension"],
                character=config.character,
                game_mode="standard",
                source_shard=str(target.resolve()),
            )
            if token:
                users[token] += 1
        metadata[str(source.resolve())] = page_meta
        print(
            json.dumps(
                dict(
                    native_source_pages=number,
                    total_pages=len(source_pages),
                    target_runs=len(by_run),
                    identified_runs=sum(users.values()),
                    accounts=len(users),
                )
            ),
            flush=True,
        )
    write_jsonl(output / "target-records.jsonl", by_run.values())
    exports = {}
    for version in config.versions:
        checkpoint = raw / f"runs-{version}" / "checkpoint.json"
        if checkpoint.exists():
            exports[version] = dict(
                checkpoint=json.loads(checkpoint.read_text(encoding="utf-8")),
                sha256=sha256(checkpoint),
            )
    audit = dict(
        counts=dict(counts),
        unique_target_runs=len(by_run),
        identified_runs=sum(users.values()),
        identified_accounts=len(users),
        per_account=dict(users),
        source_pages=metadata,
        export_checkpoints=exports,
        source_complete=all(
            exports.get(version, {}).get("checkpoint", {}).get("complete", False)
            for version in config.versions
        ),
    )
    write_json(output / "pool_audit.json", audit)
    return {k: v for k, v in audit.items() if k not in ["per_account", "source_pages"]}
