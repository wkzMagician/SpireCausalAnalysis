import pytest

from spire_balance.config import Config
from spire_balance.native_replay import convert_native_run


def _catalog():
    return {
        "STRIKE_FOOL": dict(
            id="STRIKE_FOOL", character="FOOL", rarity="BASIC", type="ATTACK"
        ),
        "CARD_A": dict(id="CARD_A", character="FOOL", rarity="COMMON", type="ATTACK"),
        "CARD_B": dict(id="CARD_B", character="FOOL", rarity="COMMON", type="SKILL"),
        "CARD_C": dict(id="CARD_C", character="FOOL", rarity="UNCOMMON", type="POWER"),
    }


def _native_run(concurrent_upgrade=False):
    ps = dict(
        current_hp=65,
        max_hp=75,
        current_gold=120,
        damage_taken=5,
        card_choices=[
            dict(card=dict(id="CARD.CARD_A"), was_picked=True),
            dict(card=dict(id="CARD.CARD_B"), was_picked=False),
            dict(card=dict(id="CARD.CARD_C"), was_picked=False),
        ],
        cards_gained=[dict(id="CARD.CARD_A")],
    )
    if concurrent_upgrade:
        ps["upgraded_cards"] = ["CARD.STRIKE_FOOL"]
    return dict(
        run_hash="native-1",
        player_token="p1",
        build_id="v0.113.1",
        ascension=10,
        game_mode="standard",
        is_custom_game=False,
        modifiers=[],
        was_abandoned=False,
        win=True,
        start_time=1000,
        run_time=200,
        acts=["ACT.OVERGROWTH"],
        players=[
            dict(
                character="CHARACTER.FOOL",
                deck=[dict(id="CARD.STRIKE_FOOL"), dict(id="CARD.CARD_A")],
            )
        ],
        map_point_history=[
            [dict(map_point_type="monster", rooms=[], player_stats=[ps])]
        ],
    )


def test_convert_native_run_reconstructs_clean_combat_choice():
    char_def = dict(
        starting_deck=["StrikeFool"],
        starting_relics=["SongBow"],
        starting_hp=75,
        starting_gold=99,
    )
    canonical, audit = convert_native_run(
        _native_run(), Config(), char_def, _catalog()
    )
    assert canonical["state_provenance"] == "exact_native_forward"
    assert audit["resolved_choices"] == 1
    assert audit["final_deck_exact_match"] is True
    assert canonical["initial_state"]["deck"] == [
        dict(id="STRIKE_FOOL", upgraded=False)
    ]


def test_convert_native_run_excludes_same_floor_concurrent_mutation():
    char_def = dict(
        starting_deck=["StrikeFool"],
        starting_relics=["SongBow"],
        starting_hp=75,
        starting_gold=99,
    )
    with pytest.raises(ValueError, match="no unambiguous three-card decisions"):
        convert_native_run(
            _native_run(concurrent_upgrade=True), Config(), char_def, _catalog()
        )
