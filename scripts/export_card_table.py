"""Export complete 79-card summary CSV and Markdown tables for causal-v2-wr20."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "outputs/causal-v2-wr20",
        help="Directory containing effects.csv, recommendations.csv, and card_utilities.json",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    eff = pd.read_csv(out_dir / "effects.csv")
    rec = pd.read_csv(out_dir / "recommendations.csv")
    util = json.loads((out_dir / "card_utilities.json").read_text(encoding="utf-8"))
    cards_meta = json.loads(
        (root / "data/rerun-20261130-wr20/verified/cards.json").read_text(encoding="utf-8")
    )
    meta_by_id = {c["id"]: c for c in cards_meta}

    zhs_names = {}
    zhs_path = root / "data/archived/v0.113.1/zhs/cards.json"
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
            min_se = float(inter["se"].min())
        else:
            w_delta = np.nan
            w_raw = np.nan
            best_str = "—"
            worst_str = "—"
            bal_str = "—"
            fin = sub.loc[sub["delta"].notna() & sub["se"].notna()].sort_values(
                "n_overlap", ascending=False
            )
            min_se = float(fin["se"].iloc[0]) if len(fin) else np.nan

        native_lift = meta_by_id.get(cid, {}).get("native_lift", np.nan)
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
                min_cell_se=min_se,
                best_interior_cell=best_str,
                worst_interior_cell=worst_str,
                native_lift=native_lift,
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
        "# 愚者（FOOL）全部 79 张奖励卡因果统计全表（`causal-v2-wr20`）",
        "",
        "样本范围：`v0.113.0` & `v0.113.1` / `FOOL` / `A10` / 标准单人；外生历史 `N≥10, WR≥20%`（47 名玩家、528 局、17,046 条三选一机会行）。",
        "所有效应值以概率单位表示（`+0.100` 即 `+10.0` 个百分点胜率差）；无内部重叠有效格（Regime I）的卡牌在因果效应列标为 `—`，其高玩选择偏好可参考「多项选择效用」与「判定结果」。",
        "",
        "## 一、全部 79 张卡牌汇总统计表（按稀有度分层）",
        "",
    ]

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

    inter_all = eff.loc[eff["regime"] == "interior"].copy()
    inter_all["name_zhs"] = inter_all["card_id"].map(lambda c: zhs_names.get(c, c))
    inter_all["_ro"] = inter_all["rarity"].map(rarity_order)
    inter_all = inter_all.sort_values(["_ro", "delta_eb"], ascending=[True, False])

    lines += [
        f"## 二、全部 {len(inter_all)} 个内部重叠有效格（Regime I）逐情景明细",
        "",
        "| 卡牌 ID | 中文名 | 稀有度 | 时期 | 张数 | N(重叠) | 抓/不抓 | 玩家簇(有效) | 原始 $\\widehat{\\Delta p}$ | 聚类 SE | 去噪 $\\widetilde{\\Delta p}$ | 后验 SE | 区间 [下界, 上界] | 核心平衡 |",
        "| --- | --- | --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |",
    ]
    for r in inter_all.itertuples():
        mark = "✓" if r.balance_pass else "✗"
        lines.append(
            f"| `{r.card_id}` | {r.name_zhs} | {r.rarity} | {r.phase} | {r.copies} | {int(r.n_overlap)} | {int(r.n_treated_ov)}/{int(r.n_control_ov)} | {int(r.n_players)} ({r.eff_players:.1f}) | {r.delta:+.4f} | {r.se:.4f} | {r.delta_eb:+.4f} | {r.se_eb:.4f} | [{r.lower:+.4f}, {r.upper:+.4f}] | {mark} |"
        )

    md_text = "\n".join(lines) + "\n"
    (out_dir / "all_cards_stats_table.md").write_text(md_text, encoding="utf-8")
    print(f"Exported {len(df)} cards to CSV and {len(lines)} lines to Markdown.")


if __name__ == "__main__":
    main()
