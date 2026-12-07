from dataclasses import replace

from spire_balance.cohort import select_cohort
from spire_balance.config import Config
from spire_balance.demo import make_demo
from spire_balance.io import read_records, write_json, write_jsonl
from spire_balance.prepare import prepare
from spire_balance.schema import HISTORY_SUMMARY_SCHEMA, load_history


def test_fixed_cohort_survives_insufficient_gold_coverage(tmp_path):
    source = make_demo(tmp_path / "source", 100)
    config = replace(
        Config(),
        cohort_policy="fixed",
        fixed_min_runs=10,
        fixed_min_wr=0.2,
        min_cell_n=10000,
    )
    audit = prepare(
        source / "history.jsonl",
        source / "runs.jsonl",
        source / "cards.json",
        tmp_path / "prepared",
        config,
        history_complete=True,
    )
    assert audit["strict_gold_coverage"] < config.gold_coverage_target
    assert audit["selected_tier"] == "fixed"
    assert audit["target_runs"] > 0


def test_freeze_uses_complete_all_character_history_and_excludes_unknown(tmp_path):
    pool, history, output = [tmp_path / x for x in ("pool", "history", "output")]
    rows = []
    for token, n, wins in [
        ("good", 10, 2),
        ("low", 10, 1),
        ("short", 9, 8),
        ("unknown", 10, 9),
    ]:
        rows.extend(
            dict(
                schema=HISTORY_SUMMARY_SCHEMA,
                run_id=f"{token}-{i}",
                player_token=token,
                version="v0.110.0",
                character="IRONCLAD",
                ascension=10,
                mode="standard",
                player_count=1,
                won=int(i < wins),
                completed_floors=3,
                outcome_available_at="2026-11-01T00:00:00Z",
            )
            for i in range(n)
        )
    write_jsonl(history / "history.jsonl", rows)
    write_json(
        history / "history_audit.json",
        dict(
            players=[
                dict(player_token=t, complete=t != "unknown")
                for t in ("good", "low", "short", "unknown")
            ]
        ),
    )
    menu = [dict(card=dict(id=f"CARD.{c}"), was_picked=c == "A") for c in "ABC"]
    native = [
        dict(
            run_hash=str(i),
            player_token=t,
            win=False,
            map_point_history=[[dict(player_stats=[dict(card_choices=menu)])]]
            if i == 0
            else [],
        )
        for i, t in enumerate(("good", "good", "low", "short", "unknown", None))
    ]
    shard = pool / "shard.jsonl"
    write_jsonl(shard, native)
    write_jsonl(
        pool / "target-records.jsonl",
        [
            dict(
                run_hash=r["run_hash"],
                player_token=r["player_token"],
                source_shard=str(shard),
            )
            for r in native
        ],
    )
    config = replace(
        Config(), cohort_policy="fixed", fixed_min_runs=10, fixed_min_wr=0.2
    )
    audit = select_cohort(pool, history, output, config)
    assert audit["accounts"] == 1
    assert audit["target_runs"] == 2
    assert audit["runs_with_recorded_menus"] == 1
    assert audit["unresolved_accounts"] == 1
    assert audit["excluded_unresolved_runs"] == 1
    assert {r["run_hash"] for r in read_records(output / "native-runs.jsonl.gz")} == {
        "0",
        "1",
    }
    frozen_history = load_history(output / "history.jsonl", config)
    assert len(frozen_history) == 10
    assert set(frozen_history.player_token) == {"good"}
