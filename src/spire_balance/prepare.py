"""Whitelist selection uses the complete gold catalog, including unobserved cards."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .io import read_records, sha256, write_json, write_jsonl
from .replay import ReplayError, replay_run
from .schema import catalog_from, history_record, in_history_scope, load_history


def _portable_path(path: str | Path) -> str:
    """Return a repo/cwd-relative POSIX path when possible to avoid leaking host paths."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def whitelist(history, min_runs, min_wr):
    stats = history.groupby("player_token").agg(
        n=("run_id", "size"), wins=("won", "sum")
    )
    stats["wr"] = stats.wins / stats.n
    return set(stats.index[(stats.n >= min_runs) & (stats.wr >= min_wr)])


def gold_coverage(rows, tokens, catalog, config):
    gold = sorted(
        k
        for k, v in catalog.items()
        if v["character"] == config.character
        and v["rarity"] == "RARE"
        and not v.get("multiplayer_only")
    )
    counts = Counter(
        (r["card_id"], r["phase"])
        for r in rows
        if r["player_token"] in tokens and r["copies"] == "0"
    )
    details = [
        {
            "card_id": card,
            "S2": counts[card, "S2"],
            "S3": counts[card, "S3"],
            "covered": all(
                counts[card, phase] >= config.min_cell_n for phase in ("S2", "S3")
            ),
        }
        for card in gold
    ]
    fraction = sum(d["covered"] for d in details) / len(gold) if gold else 0.0
    return fraction, details


def prepare(
    history_path, runs_path, cards_path, output, config, *, history_complete=False
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = catalog_from(cards_path)
    if not any(c["character"] == config.character for c in catalog.values()):
        raise ValueError(
            f"catalog contains no {config.character} cards; supply the matching mod/version catalog"
        )
    history = load_history(history_path, config)
    history_by_id = history.set_index("run_id").to_dict("index")
    is_target_hist = (history["character"] == config.character) & (
        history["version"].isin(config.versions)
    )
    exogenous_history = history.loc[~is_target_hist]
    use_exog = bool(config.exogenous_whitelist and len(exogenous_history) > 0)
    wl_history = exogenous_history if use_exog else history
    strict = whitelist(wl_history, config.strict_min_runs, config.strict_min_wr)
    fallback = whitelist(wl_history, config.fallback_min_runs, config.fallback_min_wr)
    fixed = whitelist(wl_history, config.fixed_min_runs, config.fixed_min_wr)
    potential_players = fixed if config.cohort_policy == "fixed" else strict | fallback
    candidates, rejected, seen = [], [], {}
    synthetic = False
    for run in read_records(runs_path):
        run_id = run.get("run_id", run.get("run_hash", "unknown"))
        signature = hashlib.sha256(
            json.dumps(run, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if run_id in seen:
            if seen[run_id] != signature:
                raise ValueError(f"conflicting trajectory duplicate: {run_id}")
            continue
        seen[run_id] = signature
        synthetic |= run.get("state_provenance") == "synthetic"
        try:
            meta = history_record(run)
            if not in_history_scope(meta, config):
                rejected.append(
                    dict(
                        run_id=run_id,
                        reason="outside_identified_standard_solo_A10_scope",
                    )
                )
                continue
            if (
                meta["version"] not in config.versions
                or meta["character"] != config.character
            ):
                rejected.append(
                    dict(run_id=run_id, reason="outside_target_version_or_character")
                )
                continue
            if meta["player_token"] not in potential_players:
                rejected.append(
                    dict(run_id=run_id, reason="outside_configured_player_whitelist")
                )
                continue
            historic = history_by_id.get(run_id)
            if historic is None:
                raise ReplayError("target run absent from all-version historical input")
            for key in (
                "won",
                "player_token",
                "character",
                "version",
                "started_at",
                "ended_at",
            ):
                value = historic[key]
                unknown = value is None or (
                    isinstance(value, float) and math.isnan(value)
                )
                if not unknown and value != meta[key]:
                    raise ReplayError(f"historical/trajectory metadata conflict: {key}")
            candidates.extend(replay_run(run, catalog, config))
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append(dict(run_id=run_id, reason=str(exc)))
    strict_fraction, strict_cells = gold_coverage(candidates, strict, catalog, config)
    if config.cohort_policy == "fixed":
        tier, selected = "fixed", fixed
    else:
        tier = (
            "strict" if strict_fraction >= config.gold_coverage_target else "fallback"
        )
        selected = strict if tier == "strict" else fallback
    rows = [r for r in candidates if r["player_token"] in selected]
    final_fraction, final_cells = gold_coverage(candidates, selected, catalog, config)
    write_jsonl(output / "decisions.jsonl", rows)
    import pandas as pd

    if rows:
        frame = pd.DataFrame(rows)
        counts = frame.groupby(["card_id", "phase", "copies"]).agg(
            n=("run_id", "size"),
            n_runs=("run_id", "nunique"),
            n_treated=("treatment", "sum"),
        )
        reward_ids = sorted(
            card_id
            for card_id, card in catalog.items()
            if card["character"] == config.character
            and card["rarity"] in {"COMMON", "UNCOMMON", "RARE"}
            and not card.get("multiplayer_only")
        )
        full = pd.MultiIndex.from_product(
            [reward_ids, ["S1", "S2", "S3", "S4"], ["0", "1+"]],
            names=["card_id", "phase", "copies"],
        )
        coverage = counts.reindex(full, fill_value=0).reset_index()
        coverage["n_control"] = coverage.n - coverage.n_treated
        coverage["effective_sample"] = coverage.n >= config.min_cell_n
        coverage.to_csv(
            output / "sample_coverage.csv", index=False, encoding="utf-8-sig"
        )
    players = history.groupby("player_token").agg(
        n=("run_id", "size"), wins=("won", "sum")
    )
    players["wr"] = players.wins / players.n
    if use_exog:
        exog_stats = exogenous_history.groupby("player_token").agg(
            exogenous_n=("run_id", "size"), exogenous_wins=("won", "sum")
        )
        exog_stats["exogenous_wr"] = exog_stats.exogenous_wins / exog_stats.exogenous_n
        players = players.join(exog_stats, how="left")
        players["exogenous_n"] = players["exogenous_n"].fillna(0).astype(int)
        players["exogenous_wins"] = players["exogenous_wins"].fillna(0).astype(int)
    players["strict"] = players.index.isin(strict)
    players["fallback"] = players.index.isin(fallback)
    players["fixed"] = players.index.isin(fixed)
    players["selected"] = players.index.isin(selected)
    players.to_csv(output / "player_whitelist.csv", encoding="utf-8-sig")
    write_jsonl(output / "history.jsonl", history.to_dict("records"))
    write_json(output / "cards.json", list(catalog.values()))
    write_jsonl(output / "rejections.jsonl", rejected)
    audit = dict(
        config=config.as_dict(),
        historical_runs=len(history),
        history_complete=bool(history_complete),
        exogenous_whitelist_used=use_exog,
        synthetic=synthetic,
        historical_players=int(history.player_token.nunique()),
        selected_tier=tier,
        whitelist_players=len(selected),
        strict_gold_coverage=strict_fraction,
        strict_gold_cells=strict_cells,
        selected_gold_coverage=final_fraction,
        selected_gold_cells=final_cells,
        coverage_target_met=final_fraction >= config.gold_coverage_target,
        decision_rows=len(rows),
        target_runs=len({r["run_id"] for r in rows}),
        rejected_runs=len(rejected),
        history_selection=(
            "Exogenous non-target A10 history used for whitelist selection."
            if use_exog
            else "All-version A10 whitelist uses outcomes per the prespecified protocol; selection bias is not removed by AIPW."
        ),
        files={
            "cards": {
                "path": _portable_path(cards_path),
                "sha256": sha256(cards_path),
            },
            "history": _portable_path(history_path),
            "runs": _portable_path(runs_path),
        },
    )
    source_audits = {}
    for key, source_path in [
        ("historical_collection", Path(history_path).parent / "history_audit.json"),
        ("replay_conversion", Path(runs_path).parent / "conversion_audit.json"),
    ]:
        if source_path.exists():
            source_audits[key] = json.loads(source_path.read_text(encoding="utf-8"))
    audit["source_audits"] = source_audits
    write_json(output / "prepare_audit.json", audit)
    if not rows:
        raise ValueError(
            f"no eligible decision snapshots; see {output / 'rejections.jsonl'} and prepare_audit.json"
        )
    return audit


def audit_native(path, output, config=None):
    from .config import Config

    config = config or Config()
    summary = Counter()
    characters = Counter()
    missing = Counter()
    for run in read_records(path):
        summary["runs"] += 1
        players = run.get("players", [])
        characters.update(entity.get("character", "unknown") for entity in players)
        if "character" in run:
            characters.update([run["character"]])
        summary[f"players_{run.get('player_count', len(players))}"] += 1
        summary["with_player_token"] += bool(run.get("player_token"))
        summary["with_initial_state"] += "initial_state" in run
        summary["with_ordered_events"] += "events" in run
        try:
            meta = history_record(run)
            if in_history_scope(meta, config):
                summary["identified_A10_standard_solo_unmodified"] += 1
                if (
                    meta["version"] in config.versions
                    and meta["character"] == config.character
                ):
                    summary["target_character_version_eligible_runs"] += 1
        except (KeyError, ValueError, TypeError):
            summary["invalid_history_metadata"] += 1
        for key in ("initial_state", "events", "state_provenance"):
            missing[key] += key not in run
    result = dict(
        counts=dict(summary),
        characters=dict(characters),
        missing=dict(missing),
        note="Native end-of-floor/final deck fields do not certify the pre-choice state or within-floor order.",
    )
    write_json(output, result)
    return result
