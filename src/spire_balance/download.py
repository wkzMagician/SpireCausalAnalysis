"""Documented Codex endpoints; bounded paging, retries, and resumable static dumps."""

import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from .io import sha256, write_json

BASE = "https://spire-codex.com"


def fetch_archives(client, output, versions):
    """Pin beta card/character/relic definitions to the upstream commit and game patch."""
    output = Path(output)
    tree = request(
        client,
        "GET",
        "https://api.github.com/repos/ptrlrd/spire-codex/git/trees/main",
        params={"recursive": "1"},
    ).json()
    commit = tree["sha"]
    entries = {item["path"]: item for item in tree["tree"]}
    audit = {"commit": commit, "files": {}}
    for game_version in versions:
        for kind in ("cards", "characters", "relics", "encounters"):
            relative = f"data-beta/{game_version}/eng/{kind}.json"
            if relative not in entries:
                raise ValueError(f"missing archived beta definitions: {relative}")
            url = f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{commit}/{relative}"
            response = request(client, "GET", url)
            content = response.content
            blob_hash = hashlib.sha1(
                b"blob " + str(len(content)).encode() + b"\0" + content
            ).hexdigest()
            if blob_hash != entries[relative]["sha"]:
                raise ValueError(f"upstream archive hash mismatch: {relative}")
            destination = output / "definitions" / game_version / f"{kind}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            audit["files"][relative] = {
                "url": url,
                "git_blob_sha": blob_hash,
                "sha256": sha256(destination),
            }
    write_json(output / "definitions" / "provenance.json", audit)
    return audit


def fetch_replay_index(output, config, max_pages=200, delay=0.6):
    """Browse by character and filter locally; composite server filters can time out."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pages_dir = output / "index-pages"
    pages_dir.mkdir(exist_ok=True)
    rows = {}
    page = 1
    pages_fetched = 0
    complete = False
    failure = None
    with httpx.Client(
        timeout=httpx.Timeout(90, connect=30), follow_redirects=True
    ) as client:
        while page <= max_pages:
            destination = pages_dir / f"page-{page:04}.json"
            if destination.exists():
                data = json.loads(destination.read_text(encoding="utf-8"))
            else:
                try:
                    data = request(
                        client,
                        "GET",
                        BASE + "/api/replays",
                        params={
                            "character": config.character,
                            "limit": 100,
                            "page": page,
                        },
                    ).json()
                except (httpx.HTTPError, RuntimeError) as exc:
                    failure = str(exc)
                    break
                write_json(destination, data)
                time.sleep(delay)
            pages_fetched = page
            current = data.get("runs", [])
            for row in current:
                rows[row["run_hash"]] = row
            if len(current) < 100:
                complete = True
                break
            page += 1
        else:
            complete = False
    from .io import write_jsonl

    candidates = [
        row
        for row in rows.values()
        if row.get("build_id") in config.versions
        and row.get("ascension") == config.ascension
        and row.get("game_mode") == "standard"
        and row.get("player_token")
    ]
    write_jsonl(output / "index.jsonl", rows.values())
    write_jsonl(output / "candidates.jsonl", candidates)
    audit = {
        "complete_browse": complete,
        "pages": pages_fetched,
        "indexed_runs": len(rows),
        "candidate_runs": len(candidates),
        "candidate_players": len({r["player_token"] for r in candidates}),
        "versions": {
            v: sum(r.get("build_id") == v for r in rows.values())
            for v in config.versions
        },
        "scope": config.as_dict(),
        "pagination": "offset browse, cached pages, non-atomic live index",
        "incomplete_reason": failure,
    }
    write_json(output / "index_audit.json", audit)
    return audit


def request(client, method, url, **kwargs):
    for attempt in range(5):
        try:
            response = client.request(method, url, **kwargs)
        except httpx.TransportError:
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 30))
            continue
        if response.status_code not in {429, 500, 502, 503, 504}:
            response.raise_for_status()
            return response
        delay = response.headers.get("Retry-After", "")
        try:
            delay = float(delay)
        except ValueError:
            delay = min(2**attempt, 30)
        if delay > 60:
            raise RuntimeError(
                f"server requested {delay:g}s backoff; resume this command later"
            )
        time.sleep(max(0, delay))
    raise RuntimeError(f"request failed after retries: {url}")


def decode_export(content):
    return gzip.decompress(content) if content[:2] == b"\x1f\x8b" else content


def fetch_native_metrics(output, config):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = {}
    with httpx.Client(
        timeout=httpx.Timeout(120, connect=30), follow_redirects=True
    ) as client:
        for game_version in config.versions:
            bracket = f"solo:standard:a{config.ascension}:{game_version}"
            data = request(
                client,
                "GET",
                BASE + "/api/runs/metrics/cards",
                params={"bracket": bracket, "character": config.character},
            ).json()
            if (
                data.get("bracket") != bracket
                or data.get("character") != config.character
            ):
                raise ValueError("native metrics scope mismatch")
            destination = output / f"{game_version}.json"
            write_json(destination, data)
            audit[game_version] = dict(
                bracket=bracket,
                sha256=sha256(destination),
                data_through=data.get("data_through"),
                character_runs=data.get("character_runs"),
            )
    write_json(output / "provenance.json", audit)
    return audit


def stream_export(
    client, directory, version=None, limit=5000, delay=30, max_pages=None
):
    """Bounded-memory fallback when manifest static files are unavailable."""
    from .io import read_records

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "checkpoint.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {
            "version": version,
            "limit": limit,
            "pages": 0,
            "runs": 0,
            "cursor": None,
            "complete": False,
        }
    )
    if state["version"] != version or state["limit"] != limit:
        raise ValueError("stream export checkpoint/version/limit mismatch")
    if state["complete"]:
        return state
    fetched = 0
    while max_pages is None or fetched < max_pages:
        params = {"limit": limit}
        if version:
            params["version"] = version
        if state["cursor"]:
            params["cursor"] = state["cursor"]
        destination = directory / f"page-{state['pages']:05}.jsonl.gz"
        partial = destination.with_suffix(destination.suffix + ".part")
        for attempt in range(5):
            try:
                with client.stream(
                    "GET", BASE + "/api/exports/runs", params=params
                ) as response:
                    if response.status_code in {429, 500, 502, 503, 504}:
                        raw_retry = response.headers.get("Retry-After", "")
                        try:
                            retry = float(raw_retry)
                        except ValueError:
                            retry = min(2**attempt, 30)
                        if retry > 60:
                            raise RuntimeError(
                                f"server requested {retry:g}s backoff; resume the same command later"
                            )
                        time.sleep(max(0, retry))
                        continue
                    response.raise_for_status()
                    next_cursor = response.headers.get("X-Next-Cursor")
                    with partial.open("wb") as stream:
                        for chunk in response.iter_bytes():
                            stream.write(chunk)
                break
            except httpx.TransportError:
                if attempt == 4:
                    raise
                time.sleep(min(2**attempt, 30))
        else:
            raise RuntimeError(
                "streaming export retries exhausted; checkpoint preserved"
            )
        # .part suffix is intentionally JSONL; gzip magic still enables streaming decompression.
        n = sum(1 for _ in read_records(partial))
        if next_cursor and next_cursor == state["cursor"]:
            raise ValueError("server repeated its pagination cursor")
        partial.replace(destination)
        state.update(
            pages=state["pages"] + 1,
            runs=state["runs"] + n,
            cursor=next_cursor,
            complete=not bool(next_cursor),
        )
        temporary = state_path.with_suffix(".tmp")
        write_json(temporary, state)
        temporary.replace(state_path)
        print(
            json.dumps(
                {
                    "export": version or "all-history",
                    "pages": state["pages"],
                    "runs": state["runs"],
                    "complete": state["complete"],
                }
            ),
            flush=True,
        )
        fetched += 1
        if state["complete"]:
            break
        time.sleep(delay)
    return state


def paged_export(client, output, version, pages=1, limit=1000, delay=30):
    if not 1 <= limit <= 50000 or pages < 1 or not 0 <= delay <= 60:
        raise ValueError("invalid export page count, size, or delay")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output.with_suffix(output.suffix + ".cursor.json")
    checkpoint = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {}
    )
    if checkpoint and (
        checkpoint["version"] != version or checkpoint["limit"] != limit
    ):
        raise ValueError("checkpoint version/limit mismatch")
    if checkpoint:
        if not output.exists() or output.stat().st_size < checkpoint["bytes"]:
            raise ValueError(
                "export file is missing or shorter than its committed checkpoint"
            )
        # Recover an interrupted append that did not commit its cursor.
        with output.open("r+b") as stream:
            stream.truncate(checkpoint["bytes"])
        if checkpoint.get("complete"):
            return checkpoint
    elif output.exists() and output.stat().st_size:
        raise ValueError("output exists without a checkpoint; choose a new output path")
    cursor = checkpoint.get("cursor")
    total = checkpoint.get("runs", 0)
    for page in range(pages):
        params = dict(limit=limit)
        if version:
            params["version"] = version
        if cursor:
            params["cursor"] = cursor
        response = request(client, "GET", BASE + "/api/exports/runs", params=params)
        payload = decode_export(response.content)
        lines = [line for line in payload.splitlines() if line.strip()]
        for line in lines:
            json.loads(line)  # Validate before committing the entire page.
        with output.open("ab") as stream:
            for line in lines:
                stream.write(line + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        total += len(lines)
        cursor = response.headers.get("X-Next-Cursor")
        checkpoint = dict(
            version=version,
            limit=limit,
            cursor=cursor,
            runs=total,
            bytes=output.stat().st_size,
            complete=not bool(cursor),
        )
        temp_checkpoint = checkpoint_path.with_suffix(".tmp")
        write_json(temp_checkpoint, checkpoint)
        temp_checkpoint.replace(checkpoint_path)
        if not cursor:
            break
        if page < pages - 1:
            time.sleep(delay)
    return checkpoint


def static_download(client, url, destination, expected_sha=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = urljoin(BASE, url)
    if urlparse(url).scheme != "https" or urlparse(url).hostname != "spire-codex.com":
        raise ValueError("manifest static URLs must belong to https://spire-codex.com")
    if destination.exists():
        if expected_sha and sha256(destination) == expected_sha:
            return
        raise ValueError(
            f"destination exists without a matching manifest hash: {destination}"
        )
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with client.stream("GET", url, headers=headers) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError(
                    "invalid server range response; partial file preserved"
                )
        else:
            offset = 0
        with partial.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_raw():
                stream.write(chunk)
    if expected_sha and sha256(partial) != expected_sha:
        raise ValueError(
            f"manifest checksum mismatch; partial file retained: {partial}"
        )
    partial.replace(destination)


def fetch(output, versions, *, full_history=False, pages=None, limit=1000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("SPIRE_CODEX_API_KEY")
    headers = {"X-API-Key": key} if key else {}
    with httpx.Client(
        headers=headers, timeout=httpx.Timeout(120, connect=30), follow_redirects=True
    ) as client:
        manifest = request(client, "GET", BASE + "/api/exports/runs/manifest").json()
        write_json(output / "manifest.json", manifest)
        cards = request(
            client, "GET", BASE + "/api/cards", params={"channel": "beta"}
        ).json()
        write_json(output / "cards-beta-current.json", cards)
        fetch_archives(client, output, versions)
        results = {}
        for version in versions:
            if pages is not None:
                results[version] = paged_export(
                    client, output / f"runs-{version}.jsonl", version, pages, limit
                )
            else:
                item = manifest.get("versions", {}).get(version)
                if not item:
                    raise ValueError(f"version not in the static manifest: {version}")
                try:
                    static_download(
                        client,
                        item["url"],
                        output / f"runs-{version}.jsonl.gz",
                        item.get("sha256"),
                    )
                    results[version] = item
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 404:
                        raise
                    results[version] = stream_export(
                        client, output / f"runs-{version}", version, limit=limit
                    )
        if full_history:
            try:
                static_download(
                    client,
                    "/exports/runs-latest.jsonl.gz",
                    output / "history-all.jsonl.gz",
                    manifest.get("sha256"),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    raise
                stream_export(client, output / "history-all", limit=limit)
            results["history_complete"] = True
        else:
            results["history_complete"] = False
        write_json(output / "download_audit.json", results)
    return results
