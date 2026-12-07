from copy import deepcopy

import pandas as pd
import pytest

from spire_balance.codex_replay import convert_replay, table
from spire_balance.collection import header_rejection
from spire_balance.config import Config
from spire_balance.features import HistoryFeatures
from spire_balance.schema import HISTORY_SUMMARY_SCHEMA, history_record


def journal_fixture(deferred_heal=False):
    header = dict(
        t="header",
        replay_version=8,
        character="FOOL",
        ascension=10,
        build_id="v0.113.1",
        seed="SEED",
        start_time=1000,
        player_count=1,
        game_mode="standard",
        starting_max_hp=77,
        modifiers=[],
        mods=[],
        reloads=0,
        starting_deck=[dict(c=1, id="STRIKE_FOOL", up=0)],
        starting_relics=["SONG_BOW"],
    )
    events = [
        header,
        dict(t="map", boss="PREDETERMINED_BOSS"),
        dict(t="hp", dst="player", hp=61, d=61, src="heal"),
        dict(t="room", kind="event", point_type="ancient"),
        dict(t="room_exit", depth=1),
        dict(t="room", kind="monster", point_type="monster"),
    ]
    if deferred_heal:
        events += [
            dict(t="hp", dst="player", hp=56, d=5, src="heal"),
            dict(t="hit", dst="player", dmg=10),
        ]
    else:
        events += [dict(t="hit", dst="player", dmg=5)]
    events += [
        dict(t="combat_end", result="victory", combat_id="c1", hp_lost_total=5),
        dict(
            t="decision",
            decision_id=1,
            decision_type="card_reward",
            options=[
                dict(option_id=c, up=0, presented=True, selectable=True)
                for c in ["A", "B", "C"]
            ],
        ),
        dict(t="gold", gold=111),
        dict(t="acquire", decision_id=1, source="reward", id="A", c=2),
        dict(t="room_exit", depth=1),
        dict(t="end"),
    ]
    for index, event in enumerate(events):
        event.update(s=index, act=1, floor=0 if index < 3 else 1 if index < 5 else 2)
    native = dict(
        run_hash="r",
        player_token="p",
        build_id="v0.113.1",
        ascension=10,
        game_mode="standard",
        is_custom_game=False,
        modifiers=[],
        was_abandoned=False,
        win=True,
        start_time=1000,
        run_time=100,
        seed="SEED",
        players=[dict(character="CHARACTER.FOOL", deck=[dict(id="FUTURE_ONLY")])],
        map_point_history=[
            [
                dict(
                    map_point_type="ancient",
                    rooms=[],
                    player_stats=[dict(current_hp=61, max_hp=77, current_gold=99)],
                ),
                dict(
                    map_point_type="monster",
                    rooms=[],
                    player_stats=[dict(current_hp=56, max_hp=77, current_gold=111)],
                ),
            ]
        ],
    )
    return events, native


@pytest.mark.parametrize("deferred_heal", [False, True])
@pytest.mark.parametrize("replay_version", [7, 8, 9])
def test_snapshot_uses_action_time_gold_and_pre_pick_deck(deferred_heal, replay_version):
    events, native = journal_fixture(deferred_heal)
    events[0]["replay_version"] = replay_version
    run, audit = convert_replay(events, native, Config(), dict(starting_gold=99))
    state = run["initial_state"]
    assert state["gold"] == 111  # Auto-collected after the reward was generated.
    assert state["hp"] == 56
    assert state["deck"] == [dict(id="STRIKE_FOOL", upgraded=False)]
    assert state["boss_id"] == "PREDETERMINED_BOSS"
    assert audit["checkpoints_verified"] == 2
    assert audit["resolved_choices"] == 1


def test_schema7_still_requires_predetermined_boss_before_choice():
    events, native = journal_fixture()
    events[0]["replay_version"] = 7
    events = [event for event in events if event["t"] != "map"]
    with pytest.raises(ValueError):
        convert_replay(events, native, Config(), dict(starting_gold=99))


def test_future_native_deck_does_not_enter_reconstruction_and_mismatch_is_not_repaired():
    events, native = journal_fixture()
    first, _ = convert_replay(events, native, Config(), dict(starting_gold=99))
    altered = deepcopy(native)
    altered["players"][0]["deck"] = [dict(id="DIFFERENT_FUTURE_CARD")] * 100
    second, _ = convert_replay(events, altered, Config(), dict(starting_gold=99))
    assert first == second
    altered["map_point_history"][0][1]["player_stats"][0]["current_gold"] = 100
    unchanged, audit = convert_replay(events, altered, Config(), dict(starting_gold=99))
    assert unchanged == first
    assert audit["checksum_failures"] == [
        dict(floor=2, resource="gold", replay=111, native=100)
    ]


def test_packed_tables_and_gameplay_mod_filter():
    packed = "[2]{c:int,id:string,up:int,selectable:bool}\n1,A,0,true\n2,B,1,0\n"
    assert table(packed) == [
        dict(c=1, id="A", up=0, selectable=True),
        dict(c=2, id="B", up=1, selectable=False),
    ]
    events, _ = journal_fixture()
    assert header_rejection(events[0], Config()) is None
    events[0]["mods"] = [dict(id="GAMEPLAY_MOD", affects_gameplay=True)]
    assert header_rejection(events[0], Config()) == "gameplay_affecting_mod_enabled"


def test_submission_time_is_used_as_conservative_history_availability_bound():
    record = history_record(
        dict(
            schema=HISTORY_SUMMARY_SCHEMA,
            run_id="past",
            player_token="p",
            version="v0.111.1",
            character="FOOL",
            ascension=10,
            mode="standard",
            player_count=1,
            won=1,
            completed_floors=10,
            outcome_available_at="2026-11-01T12:00:00Z",
        )
    )
    assert record["started_at"] is None and record["ended_at"] is None
    history = pd.DataFrame([record])
    queries = pd.DataFrame(
        [
            dict(
                run_id="now",
                player_token="p",
                started_at=record["outcome_available_at"] - 1,
            ),
            dict(
                run_id="later",
                player_token="p",
                started_at=record["outcome_available_at"] + 1,
            ),
        ]
    )
    values = HistoryFeatures(history, Config(), set()).transform(queries)
    assert values[0, 0] == 0.5
    assert values[1, 0] == pytest.approx(3 / 5)


def test_active_game_time_is_not_treated_as_wall_clock_completion():
    _, native = journal_fixture()
    record = history_record(native)
    assert record["outcome_available_at"] is None
    query = pd.DataFrame([dict(run_id="other", player_token="p", started_at=100000)])
    values = HistoryFeatures(pd.DataFrame([record]), Config(), set()).transform(query)
    assert values[0, 0] == 0.5
    assert values[0, 1] == 0


def test_later_fault_or_reload_summary_cannot_retroactively_select_earlier_decisions():
    events, native = journal_fixture()
    first, _ = convert_replay(events, native, Config(), dict(starting_gold=99))
    changed = deepcopy(events)
    changed[0]["reloads"] = 1
    changed.insert(-1, dict(t="fault", floor=2, act=1))
    changed.insert(
        -1,
        dict(
            t="decision",
            floor=2,
            act=1,
            decision_id=2,
            decision_type="card_reward",
            options=[dict(option_id=x, up=0) for x in ["A", "B", "C"]],
        ),
    )
    changed.insert(
        -1,
        dict(t="acquire", floor=2, act=1, decision_id=2, source="reward", c=3, id="B"),
    )
    for index, event in enumerate(changed):
        event["s"] = index
    second, audit = convert_replay(changed, native, Config(), dict(starting_gold=99))
    assert second == first
    assert (
        audit["excluded_choices"][-1]["reason"]
        == "pre_decision_prefix_has_uncertain_hp_or_recording_gap"
    )


def test_pickup_gold_relic_is_excluded_before_treatment_not_used_as_old_gold():
    events, native = journal_fixture()
    events[0]["starting_relics"].append("LUCKY_FYSH")
    with pytest.raises(ValueError, match="no certified resolved"):
        convert_replay(events, native, Config(), dict(starting_gold=99))


def test_max_hp_before_initial_hp_does_not_crash():
    events, native = journal_fixture()
    # Insert a max_hp event before the first hp event (while state["hp"] is None).
    events.insert(2, dict(t="max_hp", dst="player", max_hp=80, hp=64, act=1, floor=0))
    for index, event in enumerate(events):
        event["s"] = index
    run, audit = convert_replay(events, native, Config(), dict(starting_gold=99))
    assert audit["resolved_choices"] == 1
    assert run["initial_state"]["max_hp"] == 80


def test_negative_utc_offset_submitted_at_is_preserved():
    _, native = journal_fixture()
    native["submitted_at"] = "2026-11-01T12:00:00-05:00"
    record = history_record(native)
    assert record["outcome_available_at"] == 1793552400.0
