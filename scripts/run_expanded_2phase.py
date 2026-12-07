"""Run expanded full-pool two-phase causal balance experiment and export full 79-card tables."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from spire_balance.config import load_config
from spire_balance.pipeline import estimate
from spire_balance.prepare import prepare


def export_full_table(out_dir: Path, cards_meta_path: Path, zhs_path: Path, title_suffix: str):
    eff = pd.read_csv(out_dir / "effects.csv")
    rec = pd.read_csv(out_dir / "recommendations.csv")
    util = json.loads((out_dir / "card_utilities.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    thr = json.loads((out_dir / "thresholds.json").read_text(encoding="utf-8"))
    cards_meta = json.loads(cards_meta_path.read_text(encoding="utf-8"))
    meta_by_id = {c["id"]: c for c in cards_meta}

    zhs_names = {}
    if zhs_path.exists():
        zhs_data = json.loads(zhs_path.read_text(encoding="utf-8"))
        zhs_list = zhs_data if isinstance(zhs_data, list) else zhs_data.get("cards", [])
        for c in zhs_list:
            cid = str(c.get("id", "")).split(".")[-1].upper()
            if cid and c.get("name"):
                zhs_names[cid] = c["name"]

    rows = []
    for r in rec.itertuples():
        cid = r.card_id
        sub = eff.loc[eff["card_id"] == cid]
        n_tot = int(sub["n"].sum())
        n_tr = int(sub["n_treated"].sum())
        pr = n_tr / n_tot if n_tot else np.nan
        inter = sub.loc[sub["regime"] == "interior"]
        if len(inter):
            w_delta = float(np.average(inter["delta_eb"], weights=inter["n_overlap"]))
            w_raw = float(np.average(inter["delta"], weights=inter["n_overlap"]))
            best = inter.loc[inter["delta_eb"].idxmax()]
            worst = inter.loc[inter["delta_eb"].idxmin()]
            best_str = (
                f"{best['phase']}({best['copies']}): "
                f"{best['delta_eb']:+.3f} [{best['lower']:+.3f}, {best['upper']:+.3f}]"
            )
            worst_str = (
                f"{worst['phase']}({worst['copies']}): "
                f"{worst['delta_eb']:+.3f} [{worst['lower']:+.3f}, {worst['upper']:+.3f}]"
            )
            bal_str = f"{int(inter['balance_pass'].sum())}/{len(inter)}"
        else:
            w_delta = np.nan
            w_raw = np.nan
            best_str = "—"
            worst_str = "—"
            bal_str = "—"

        rows.append(
            dict(
                card_id=cid,
                name_zhs=zhs_names.get(cid, r.name),
                rarity=r.rarity,
                n_total=n_tot,
                n_picked=n_tr,
                pick_rate=pr,
                choice_utility=float(util.get(cid, np.nan)),
                n_interior_cells=int(r.n_effective_cells),
                n_boundary_cells=int(r.n_boundary_cells),
                balance_pass=bal_str,
                weighted_delta_raw=w_raw,
                weighted_delta_eb=w_delta,
                best_interior_cell=best_str,
                worst_interior_cell=worst_str,
                native_lift=meta_by_id.get(cid, {}).get("native_lift", np.nan),
                recommendation=r.recommendation,
            )
        )

    df = pd.DataFrame(rows)
    rarity_order = {"COMMON": 0, "UNCOMMON": 1, "RARE": 2}
    df["_ro"] = df["rarity"].map(rarity_order)
    df = (
        df.sort_values(
            ["_ro", "weighted_delta_eb", "choice_utility"],
            ascending=[True, False, False],
            na_position="last",
        )
        .drop(columns=["_ro"])
        .reset_index(drop=True)
    )
    df.to_csv(out_dir / "all_cards_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        f"# 愚者（FOOL）全部 79 张奖励卡因果统计全表（{title_suffix}）",
        "",
        f"样本规模：**{meta['n_players']} 名独立玩家、{meta['n_runs']} 局对局、{meta['n_rows']} 条三选一机会行**（放宽外生历史准入 + 合并为 `Early` 第一幕 / `Late` 二三幕两时期 + 取消 `N≥50` 硬截断，仅保留双臂 `≥5` / `ESS≥5` / 玩家簇 `≥4` 统计底线）。",
        "",
        "## 一、分稀有度 REML 经验贝叶斯去噪阈值",
        "",
        "| 稀有度 | 首张先验均值 $\\hat{\\mu}_{R,0}$ | 真实强度标准差 $\\hat{\\tau}_R$ | 增强线 $\\lambda_1$ | 首张削弱线 $\\lambda_2$ | 单时期破格线 $\\lambda_2^{\\text{stage}}$ | 有效格数 | 覆盖卡数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rar in ("COMMON", "UNCOMMON", "RARE"):
        if rar in thr:
            v = thr[rar]
            lines.append(
                f"| {rar} | {v['mu_first']:+.4f} | {v['tau']:.4f} | {v['lambda1']:+.4f} | {v['lambda2']:+.4f} | {v['lambda2_stage']:+.4f} | {v['n_cells']} | {v['n_cards']} |"
            )

    lines += ["", "## 二、全部 79 张卡牌汇总统计表（按稀有度分层）", ""]
    for rar, title in [
        ("COMMON", "普通卡（COMMON，20 张）"),
        ("UNCOMMON", "罕见卡（UNCOMMON，35 张）"),
        ("RARE", "稀有卡（RARE，24 张）"),
    ]:
        sub = df.loc[df["rarity"] == rar]
        lines += [
            f"### {title}",
            "",
            "| 卡牌 ID | 中文名 | 总出现 | 总抓取 | 抓取率 | 多项效用 | 有效/边界格 | 平衡通过 | 原始加权 $\\widehat{\\Delta p}$ | 去噪加权 $\\widetilde{\\Delta p}$ | 最优有效格 [95%单侧区间] | 最差有效格 [95%单侧区间] | 原生 Lift | 判定结果 |",
            "| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | --- | --- | ---: | --- |",
        ]
        for r in sub.itertuples():
            pr_s = f"{r.pick_rate:.1%}" if pd.notna(r.pick_rate) else "—"
            ut_s = f"{r.choice_utility:+.2f}" if pd.notna(r.choice_utility) else "—"
            raw_s = f"{r.weighted_delta_raw:+.3f}" if pd.notna(r.weighted_delta_raw) else "—"
            eb_s = f"{r.weighted_delta_eb:+.3f}" if pd.notna(r.weighted_delta_eb) else "—"
            lf_s = f"{r.native_lift:+.3f}" if pd.notna(r.native_lift) else "—"
            rec_s = r.recommendation if r.recommendation != "insufficient_evidence" else "—"
            lines.append(
                f"| `{r.card_id}` | {r.name_zhs} | {r.n_total} | {r.n_picked} | {pr_s} | {ut_s} | {r.n_interior_cells}/{r.n_boundary_cells} | {r.balance_pass} | {raw_s} | {eb_s} | {r.best_interior_cell} | {r.worst_interior_cell} | {lf_s} | {rec_s} |"
            )
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    (out_dir / "all_cards_stats_table.md").write_text(md_text, encoding="utf-8")
    return df, md_text


def main():
    root = Path(__file__).resolve().parents[1]
    base_cfg = load_config(root / "config.toml")
    work_dir = root / "data/causal-v2"
    combined_runs = work_dir / "combined-runs.jsonl"
    cards_path = root / "data/rerun-20261130-wr20/verified/cards.json"
    history_path = root / "data/player-history/history.jsonl"

    # Expanded cohort: all identified A10 players with >=1 exogenous run (WR >= 0%),
    # two merged phases (Early = Act 1, Late = Act 2-3), and no arbitrary N>=50 cutoff.
    cfg = replace(
        base_cfg,
        cohort_policy="fixed",
        exogenous_whitelist=True,
        fixed_min_runs=1,
        fixed_min_wr=0.0,
        merge_phases=True,
        min_cell_n=15,
        min_arm_n=5,
        min_arm_ess=5.0,
        min_cluster_n=4,
        min_boundary_n=25,
        propensity_clip=0.03,
        propensity_l2=2.0,
        outcome_l2=2.0,
        svd_dimensions=10,
        relic_svd_dims=5,
        z=1.645,
        mcid=0.015,
    )
    prep_dir = work_dir / "prepared-expanded-2phase"
    out_dir = root / "outputs/causal-v2-expanded-2phase"
    prepare(history_path, combined_runs, cards_path, prep_dir, cfg, history_complete=True)
    meta = estimate(prep_dir, out_dir, cfg)

    df, _ = export_full_table(
        out_dir,
        cards_path,
        root / "data/archived/v0.113.1/zhs/cards.json",
        "全池放宽 + 两时期合并",
    )

    eff = pd.read_csv(out_dir / "effects.csv")
    rec = pd.read_csv(out_dir / "recommendations.csv")
    thr = json.loads((out_dir / "thresholds.json").read_text(encoding="utf-8"))
    inter = eff.loc[eff["regime"] == "interior"]
    flagged = rec.loc[rec["recommendation"] != "insufficient_evidence"]

    print(
        f"Players={meta['n_players']}, Runs={meta['n_runs']}, Rows={meta['n_rows']}, Cards={meta['n_cards']}",
        flush=True,
    )
    print(
        f"Interior cells={len(inter)} (balance pass={int(inter['balance_pass'].sum())}/{len(inter)}), "
        f"Cards with >=1 interior cell={int((rec['n_effective_cells'] > 0).sum())}/79, "
        f"Median se_eb={inter['se_eb'].median():.4f}",
        flush=True,
    )
    for rar in ("COMMON", "UNCOMMON", "RARE"):
        sub = rec.loc[rec["rarity"] == rar]
        print(f"  {rar}: {int((sub['n_effective_cells'] > 0).sum())}/{len(sub)} cards with interior cells", flush=True)
    print("Thresholds:", json.dumps(thr, ensure_ascii=False, indent=2), flush=True)
    print(f"Flagged recommendations ({len(flagged)} cards):", flush=True)
    print(
        flagged[["card_id", "rarity", "n_effective_cells", "n_boundary_cells", "recommendation"]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
