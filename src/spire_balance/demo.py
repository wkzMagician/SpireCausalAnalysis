"""Seeded synthetic fixture only. Never substitute this for a Codex export."""

from pathlib import Path

import numpy as np

from .io import write_json, write_jsonl
from .schema import SCHEMA


def make_demo(output, n_runs=960, seed=20261129):
    if n_runs < 100:
        raise ValueError("demo requires at least 100 runs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rarities = ["COMMON"] * 3 + ["UNCOMMON"] * 3 + ["RARE"] * 2
    types = ["ATTACK", "SKILL", "POWER", "ATTACK", "SKILL", "POWER", "ATTACK", "SKILL"]
    cards = [
        dict(
            id=f"DEMO_{i}",
            name=f"模拟牌 {i}",
            character="FOOL",
            rarity=rarity,
            type=kind,
            native_lift=float(0.03 - i * 0.01),
        )
        for i, (rarity, kind) in enumerate(zip(rarities, types, strict=True))
    ]
    cards += [
        dict(id="STRIKE_FOOL", character="FOOL", rarity="BASIC", type="ATTACK"),
        dict(id="DEFEND_FOOL", character="FOOL", rarity="BASIC", type="SKILL"),
    ]
    strengths = np.array([-0.5, -0.2, 0.0, 0.2, 0.35, 0.4, 0.6, 0.25])
    players = max(4, min(24, n_runs // 30))
    skill = rng.normal(0.5, 0.4, players)
    runs = []
    for i in range(n_runs):
        player = i % players
        started = 1700000000 + i * 3600
        initial_deck = [dict(id="STRIKE_FOOL")] * 5 + [dict(id="DEFEND_FOOL")] * 4
        if i % 2:
            initial_deck += [dict(id=f"DEMO_{int(rng.integers(0, 8))}")]
        initial = dict(
            deck=initial_deck,
            hp=65,
            max_hp=80,
            gold=100,
            relics=["DEMO_RELIC"] if i % 3 else [],
            boss_id="DEMO_BOSS_1",
            elites_defeated=0,
            previous_combat_damage=0,
        )
        events, selected = [], []
        for phase, (floor, act, local_floor) in enumerate(
            [(3, 1, 3), (12, 1, 12), (20, 2, 3), (35, 3, 3)]
        ):
            hp = int(rng.integers(25, 81))
            events.append(
                dict(
                    type="state",
                    floor=floor,
                    act=act,
                    values=dict(
                        hp=hp,
                        gold=int(rng.integers(20, 301)),
                        boss_id=f"DEMO_BOSS_{act}",
                        elites_defeated=1 if phase == 1 else 0,
                        previous_combat_damage=int(rng.integers(0, 2)) * 8,
                    ),
                )
            )
            options = rng.choice(8, 3, replace=False)
            logits = (
                strengths[options] * 0.5
                + (hp < 45) * np.array([j % 2 for j in options]) * 0.3
            )
            probabilities = np.exp(np.append(logits, -0.3))
            probabilities /= probabilities.sum()
            pick = int(rng.choice(4, p=probabilities))
            chosen = f"DEMO_{options[pick]}" if pick < 3 else None
            if pick < 3:
                selected.append(strengths[options[pick]])
            events.append(
                dict(
                    type="choice",
                    choice_id=f"{phase}",
                    floor=floor,
                    act=act,
                    act_floor=local_floor,
                    is_boss_reward=False,
                    options=[f"DEMO_{j}" for j in options],
                    chosen=chosen,
                )
            )
        logit = 0.3 + skill[player] + 0.3 * sum(selected)
        won = bool(rng.random() < 1 / (1 + np.exp(-logit)))
        runs.append(
            dict(
                schema=SCHEMA,
                state_provenance="synthetic",
                run_id=f"demo-{i:06}",
                player_token=f"demo-player-{player}",
                version="v0.113.0" if i % 2 else "v0.113.1",
                character="FOOL",
                ascension=10,
                mode="standard",
                player_count=1,
                won=won,
                started_at=started,
                ended_at=started + 3000,
                completed_floors=45,
                was_abandoned=False,
                initial_state=initial,
                events=events,
            )
        )
    write_json(output / "cards.json", cards)
    write_jsonl(output / "runs.jsonl", runs)
    write_jsonl(output / "history.jsonl", runs)
    write_json(
        output / "SYNTHETIC.json", dict(synthetic=True, seed=seed, n_runs=n_runs)
    )
    return output
