"""Run the causal probabilistic balance experiment on combined verified replays + exact native .run pool."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from spire_balance.config import load_config
from spire_balance.io import read_records, write_jsonl
from spire_balance.native_replay import build_combined_runs
from spire_balance.pipeline import estimate
from spire_balance.prepare import prepare


def collect_pool_native_runs(pool_dir: Path, out_jsonl: Path):
    """Deduplicate all identified target FOOL A10 runs across native pool shards."""
    seen = set()
    rows = []
    for shard in sorted((pool_dir / "shards").rglob("*.jsonl.gz")):
        for run in read_records(shard):
            rid = run.get("run_hash")
            if not rid or rid in seen or not run.get("player_token"):
                continue
            seen.add(rid)
            rows.append(run)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_jsonl, rows)
    return len(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    base_cfg = load_config(root / "config.toml")
    work_dir = root / "data/causal-v2"
    work_dir.mkdir(parents=True, exist_ok=True)

    pool_native = work_dir / "pool-identified-native.jsonl"
    n_pool = collect_pool_native_runs(root / "data/native-study/pool", pool_native)
    print(f"Collected {n_pool} identified native FOOL A10 runs from pool shards.", flush=True)

    combined_runs = work_dir / "combined-runs.jsonl"
    cards_path = root / "data/rerun-20261130-wr20/verified/cards.json"
    merge_summary = build_combined_runs(
        pool_native,
        root / "data/rerun-20261130-wr20/verified/runs.jsonl",
        root / "data/raw/definitions",
        cards_path,
        combined_runs,
        base_cfg,
    )
    print("Combined runs summary:", json.dumps(merge_summary, ensure_ascii=False), flush=True)

    history_path = root / "data/player-history/history.jsonl"

    for label, wr_cut in [("wr20", 0.20), ("wr25", 0.25)]:
        cfg = replace(
            base_cfg,
            cohort_policy="fixed",
            exogenous_whitelist=True,
            fixed_min_runs=10,
            fixed_min_wr=wr_cut,
            min_cell_n=50,
            min_arm_n=8,
            min_arm_ess=8.0,
            min_cluster_n=5,
            min_boundary_n=30,
            propensity_clip=0.03,
            propensity_l2=2.0,
            outcome_l2=2.0,
            svd_dimensions=10,
            relic_svd_dims=5,
            z=1.645,
            mcid=0.015,
        )
        prep_dir = work_dir / f"prepared-{label}"
        out_dir = root / f"outputs/causal-v2-{label}"
        prepare(
            history_path,
            combined_runs,
            cards_path,
            prep_dir,
            cfg,
            history_complete=True,
        )
        meta = estimate(prep_dir, out_dir, cfg)

        oof = pd.read_parquet(out_dir / "nuisance_oof.parquet")
        eff = pd.read_csv(out_dir / "effects.csv")
        rec = pd.read_csv(out_dir / "recommendations.csv")
        thr = json.loads((out_dir / "thresholds.json").read_text(encoding="utf-8"))

        screen_sums = oof.groupby(["run_id", "choice_id"])["e_raw"].sum()
        interior = eff.loc[eff["regime"] == "interior"]
        boundary = eff.loc[(eff["regime"] == "boundary_consensus") & eff["boundary_label"].notna() & (eff["boundary_label"] != "")]
        flagged = rec.loc[rec["recommendation"] != "insufficient_evidence"]

        print(f"\n================ RESULT: {label} (Exogenous WR >= {wr_cut:.0%}) ================", flush=True)
        print(
            f"Players={meta['n_players']}, Runs={meta['n_runs']}, Rows={meta['n_rows']}, Cards={meta['n_cards']}",
            flush=True,
        )
        print(
            f"Kolmogorov max sum(e_raw) per screen = {screen_sums.max():.6f} (violation frac={(screen_sums > 1.0 + 1e-9).mean():.4f})",
            flush=True,
        )
        print(
            f"Outcome non-degenerate |mu1-mu0|>1e-6 frac = {(np.abs(oof['mu1'] - oof['mu0']) > 1e-6).mean():.4f}",
            flush=True,
        )
        print(
            f"Interior cells (Regime I) = {len(interior)}, max |delta| = {interior['delta'].abs().max() if len(interior) else 0:.4f}, "
            f"Core balance pass = {int(interior['balance_pass'].sum())}/{len(interior)}",
            flush=True,
        )
        print(f"Boundary consensus cells (Regime II) = {len(boundary)}", flush=True)
        print("Thresholds:", json.dumps(thr, ensure_ascii=False, indent=2), flush=True)
        print(f"Flagged recommendations ({len(flagged)} cards):", flush=True)
        if len(flagged):
            print(
                flagged[["card_id", "rarity", "n_effective_cells", "n_boundary_cells", "recommendation"]].to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
