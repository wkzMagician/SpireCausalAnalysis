from copy import deepcopy

import pandas as pd
import pytest

from spire_balance.config import Config
from spire_balance.demo import make_demo
from spire_balance.io import read_records
from spire_balance.prepare import gold_coverage, whitelist
from spire_balance.replay import ReplayError, phase_for, replay_run
from spire_balance.schema import catalog_from


def fixture(tmp_path):
    source = make_demo(tmp_path, 100)
    return next(read_records(source / "runs.jsonl")), catalog_from(
        source / "cards.json"
    )


def test_choice_snapshot_precedes_pick_and_repeated_copy_count(tmp_path):
    run, catalog = fixture(tmp_path)
    options = ["DEMO_0", "DEMO_1", "DEMO_2"]
    run["events"] = [
        dict(
            type="choice",
            choice_id=str(i),
            floor=i + 2,
            act=1,
            act_floor=i + 2,
            is_boss_reward=False,
            options=options,
            chosen="DEMO_0",
        )
        for i in range(2)
    ]
    rows = replay_run(run, catalog, Config())
    first = [r for r in rows if r["choice_id"] == "0"]
    second = [r for r in rows if r["choice_id"] == "1"]
    assert len({r["deck_size"] for r in first}) == 1
    assert next(r for r in first if r["card_id"] == "DEMO_0")["k_x"] == 0
    assert next(r for r in second if r["card_id"] == "DEMO_0")["k_x"] == 1
    assert second[0]["deck_size"] == first[0]["deck_size"] + 1
    altered = deepcopy(run)
    altered["final_deck"] = ["DEMO_7"] * 100
    altered["future_hp"] = 99999
    assert replay_run(altered, catalog, Config()) == rows


def test_replay_rejects_ambiguous_native_data_and_missing_boss(tmp_path):
    run, catalog = fixture(tmp_path)
    with pytest.raises(ReplayError, match="enrichment required"):
        replay_run({"players": [{"deck": []}]}, catalog, Config())
    del run["initial_state"]["boss_id"]
    with pytest.raises(ReplayError, match="missing pre-decision"):
        replay_run(run, catalog, Config())


def test_order_upgrade_remove_and_skip(tmp_path):
    run, catalog = fixture(tmp_path)
    run["events"] = [
        dict(type="upgrade_card", floor=2, act=1, card="STRIKE_FOOL"),
        dict(type="remove_card", floor=2, act=1, card="DEFEND_FOOL"),
        dict(
            type="choice",
            choice_id="x",
            floor=2,
            act=1,
            act_floor=2,
            is_boss_reward=False,
            options=["DEMO_0", "DEMO_1", "DEMO_2"],
            chosen=None,
        ),
    ]
    rows = replay_run(run, catalog, Config())
    assert all(r["treatment"] == 0 for r in rows)
    assert rows[0]["deck_size"] == 8
    assert rows[0]["upgraded_fraction"] == pytest.approx(1 / 8)
    run["events"].append(dict(type="state", floor=1, act=1, values={"hp": 10}))
    with pytest.raises(ReplayError, match="chronological"):
        replay_run(run, catalog, Config())


def test_phase_boundaries_are_explicit_and_boss_overrides_floor():
    config = Config()
    assert phase_for(1, 8, False, config) == "S1"
    assert phase_for(1, 9, False, config) == "S2"
    assert phase_for(1, 2, True, config) == "S2"
    assert phase_for(2, 1, False, config) == "S3"
    assert phase_for(3, 1, False, config) == "S4"


def test_null_or_nonarray_state_is_rejected_explicitly(tmp_path):
    run, catalog = fixture(tmp_path)
    run["initial_state"] = None
    with pytest.raises(ReplayError, match="must be an object"):
        replay_run(run, catalog, Config())
    run, catalog = fixture(tmp_path)
    run["initial_state"]["deck"] = None
    with pytest.raises(ReplayError, match="must be arrays"):
        replay_run(run, catalog, Config())


def test_whitelist_and_coverage_include_unobserved_gold_cards():
    history = pd.DataFrame(
        [dict(player_token="p", run_id=str(i), won=int(i < 10)) for i in range(20)]
    )
    assert whitelist(history, 20, 0.5) == {"p"}
    assert whitelist(history, 21, 0.5) == set()
    catalog = {k: dict(character="FOOL", rarity="RARE") for k in ["GOLD_A", "GOLD_B"]}
    rows = [
        dict(card_id="GOLD_A", phase=phase, copies="0", player_token="p")
        for phase in ["S2", "S3"]
        for _ in range(50)
    ]
    fraction, cells = gold_coverage(rows, {"p"}, catalog, Config())
    assert fraction == 0.5
    assert next(c for c in cells if c["card_id"] == "GOLD_B")["S2"] == 0
