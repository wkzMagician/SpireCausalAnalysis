import json

import httpx

from spire_balance.capacity import audit_capacity, recorded_three_card_nodes
from spire_balance.config import Config
from spire_balance.download import request
from spire_balance.io import write_json, write_jsonl
from spire_balance.native_pool import filter_native_pool
from spire_balance.schema import HISTORY_SUMMARY_SCHEMA


def test_recorded_menus_are_unambiguous_three_way_choices():
    menu = [dict(card=dict(id=f"CARD.{x}"), was_picked=x == "A") for x in "ABC"]
    run = dict(map_point_history=[[dict(player_stats=[dict(card_choices=menu)])]])
    assert recorded_three_card_nodes(run) == 1
    menu.append(dict(card=dict(id="CARD.D"), was_picked=False))
    assert recorded_three_card_nodes(run) == 0


def test_capacity_does_not_treat_missing_histories_as_zero_win_rate(tmp_path):
    pool, history, output = [tmp_path / x for x in ("pool", "history", "output")]
    shard = pool / "shard.jsonl"
    write_jsonl(shard, [dict(run_hash=x, map_point_history=[]) for x in ("a", "b")])
    write_jsonl(
        pool / "target-records.jsonl",
        [
            dict(run_hash=x, player_token=token, source_shard=str(shard))
            for x, token in (("a", "known"), ("b", "unknown"))
        ],
    )
    write_json(pool / "pool_audit.json", dict(source_complete=True))
    write_jsonl(
        history / "history.jsonl",
        [
            dict(
                schema=HISTORY_SUMMARY_SCHEMA,
                run_id=str(i),
                player_token="known",
                version="v0.113.1",
                character="FOOL",
                ascension=10,
                mode="standard",
                player_count=1,
                won=int(i < 4),
                completed_floors=10,
                outcome_available_at="2026-11-01T00:00:00Z",
            )
            for i in range(10)
        ],
    )
    write_json(
        history / "history_audit.json",
        dict(
            players=[
                dict(player_token="known", complete=True),
                dict(player_token="unknown", complete=False),
            ]
        ),
    )
    result = audit_capacity(pool, history, output, Config())
    assert result["unresolved_accounts"] == 1
    assert result["runs_from_unresolved_accounts"] == 1
    assert result["capacity"][1]["accounts"] == 1
    assert result["capacity"][-1]["target_runs"] == 1
    assert (
        json.loads((output / "cohort_capacity.json").read_text())["identified_runs"]
        == 2
    )


def test_request_retries_transient_transport_failure(monkeypatch):
    monkeypatch.setattr("spire_balance.download.time.sleep", lambda _: None)
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("disconnected", request=req)
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert request(client, "GET", "https://example.test").json() == {"ok": True}
    assert len(calls) == 2


def test_native_pool_filters_scope_and_counts_anonymous_separately(tmp_path):
    import gzip

    base = dict(
        build_id="v0.113.1",
        ascension=10,
        game_mode="standard",
        players=[dict(character="CHARACTER.FOOL")],
        player_token="p",
        map_point_history=[[{}, {}]],
        win=False,
    )
    records = [
        dict(base, run_hash="valid"),
        dict(base, run_hash="anonymous", player_token=None),
        dict(base, run_hash="custom", is_custom_game=True),
        dict(base, run_hash="modified", modifiers=["extra"]),
        dict(base, run_hash="abandoned", was_abandoned=True, map_point_history=[[{}]]),
        dict(base, run_hash="multiplayer", players=base["players"] * 2),
        dict(base, run_hash="other-version", build_id="v0.114.0"),
        dict(base, run_hash="valid"),
    ]
    raw = tmp_path / "中文数据" / "raw" / "runs-v0.113.1"
    raw.mkdir(parents=True)
    with gzip.open(raw / "page-0001.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
    result = filter_native_pool(raw.parent, tmp_path / "pool", Config())
    assert result["unique_target_runs"] == 2
    assert result["identified_runs"] == 1
    assert result["identified_accounts"] == 1
    assert filter_native_pool(raw.parent, tmp_path / "pool", Config()) == result
