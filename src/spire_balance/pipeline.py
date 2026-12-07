"""End-to-end estimation pipeline: cross-fitting, subgroup DR calibration, REML EB, and reporting."""

import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from . import __version__
from .classification import (
    calibrate_and_shrink,
    rank_comparison,
    ranking_reversals,
    recommendations,
)
from .config import Config
from .diagnostics import summarize
from .estimation import cross_fit
from .io import read_records, sha256, write_json
from .schema import catalog_from


def validate_decisions(frame, config):
    required = {
        "run_id",
        "choice_id",
        "card_id",
        "player_token",
        "started_at",
        "ended_at",
        "won",
        "treatment",
        "phase",
        "copies",
        "k_x",
        "deck_counts",
        "relics",
        "competitor_ids",
    }
    if not len(frame) or required - set(frame):
        raise ValueError(
            f"empty or incomplete decision table: {sorted(required - set(frame))}"
        )
    if not frame.won.isin([0, 1]).all() or not frame.treatment.isin([0, 1]).all():
        raise ValueError("outcome/treatment must be binary")
    if frame.duplicated(["run_id", "choice_id", "card_id"]).any():
        raise ValueError("duplicate decision/card row")
    for key in ("won", "player_token", "started_at", "ended_at", "version"):
        if frame.groupby("run_id")[key].nunique().gt(1).any():
            raise ValueError(f"run-level inconsistency: {key}")
    if not frame.phase.isin(["S1", "S2", "S3", "S4"]).all():
        raise ValueError("invalid phases")
    if not frame.copies.isin(["0", "1+"]).all():
        raise ValueError("invalid copy strata")
    if not (frame.copies.eq("0") == frame.k_x.eq(0)).all():
        raise ValueError("k_x/copies mismatch")
    if not frame.version.isin(config.versions).all():
        raise ValueError("decision version outside configured scope")
    if frame.groupby(["run_id", "choice_id"]).treatment.sum().gt(1).any():
        raise ValueError("more than one card picked at a screen")


def estimate(prepared, output, config):
    prepared, output = Path(prepared), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((prepared / "prepare_audit.json").read_text(encoding="utf-8"))
    prepared_config = {**Config().as_dict(), **audit["config"]}
    for name in (
        "versions",
        "character",
        "ascension",
        "act1_early_last_floor",
        "min_cell_n",
        "strict_min_runs",
        "strict_min_wr",
        "fallback_min_runs",
        "fallback_min_wr",
        "cohort_policy",
        "exogenous_whitelist",
        "fixed_min_runs",
        "fixed_min_wr",
        "gold_coverage_target",
    ):
        before, after = prepared_config[name], config.as_dict()[name]
        if isinstance(after, tuple):
            after = list(after)
        if before != after:
            raise ValueError(f"prepared cohort/config mismatch: {name}; rerun prepare")

    frame = pd.DataFrame(read_records(prepared / "decisions.jsonl"))
    history = pd.DataFrame(read_records(prepared / "history.jsonl"))
    catalog = catalog_from(prepared / "cards.json")
    catalog = {
        k: v
        for k, v in catalog.items()
        if v["character"] == config.character and not v.get("multiplayer_only")
    }
    validate_decisions(frame, config)

    oof, fold_audit, card_utilities, (group_col, mapping) = cross_fit(
        frame, history, config
    )
    effects, balances, histograms = summarize(oof, config, card_utilities)
    effects, thresholds = calibrate_and_shrink(effects, config)
    population_ready = bool(audit.get("history_complete", False))
    decisions = recommendations(effects, thresholds, catalog, population_ready)
    ranking = rank_comparison(effects, catalog)

    effects.to_csv(output / "effects.csv", index=False, encoding="utf-8-sig")
    balances.to_csv(output / "balance_smd.csv", index=False, encoding="utf-8-sig")
    histograms.to_csv(
        output / "overlap_histogram.csv", index=False, encoding="utf-8-sig"
    )
    decisions.to_csv(output / "recommendations.csv", index=False, encoding="utf-8-sig")
    ranking.to_csv(
        output / "lift_rank_comparison.csv", index=False, encoding="utf-8-sig"
    )
    ranking_reversals(ranking).to_csv(
        output / "ranking_reversals.csv", index=False, encoding="utf-8-sig"
    )
    fold_audit.to_csv(output / "fold_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [dict(group=g, fold=fold) for g, fold in sorted(mapping.items())]
    ).to_csv(output / "group_folds.csv", index=False, encoding="utf-8-sig")

    keep = [
        "run_id",
        "choice_id",
        "player_token",
        "card_id",
        "phase",
        "copies",
        "fold",
        "treatment",
        "won",
        "e_raw",
        "e",
        "mu0",
        "mu1",
        "baseline_logit",
        "competitor_prob_max",
        "psi",
        "player_wr_loo",
        "log_player_runs",
    ]
    oof[keep].to_parquet(output / "nuisance_oof.parquet", index=False)
    write_json(output / "thresholds.json", thresholds)
    write_json(output / "card_utilities.json", card_utilities)

    metadata = dict(
        generated_at=datetime.now(UTC).isoformat(),
        config=config.as_dict(),
        implementation_version=__version__,
        implementation_sha256={
            p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        dependencies={
            p: version(p)
            for p in ["numpy", "pandas", "scipy", "scikit-learn"]
        },
        prepared_sha256={
            p: sha256(prepared / p)
            for p in [
                "decisions.jsonl",
                "history.jsonl",
                "cards.json",
                "prepare_audit.json",
            ]
        },
        population_ready=population_ready,
        prepare_audit=audit,
        fold_group_col=group_col,
        n_rows=int(len(oof)),
        n_input_rows=int(len(frame)),
        n_input_runs=int(frame["run_id"].nunique()),
        n_runs=int(oof["run_id"].nunique()),
        n_players=int(oof["player_token"].nunique()),
        n_cards=int(oof["card_id"].nunique()),
        n_interior_cells=int((effects["regime"] == "interior").sum()),
        n_boundary_cells=int((effects["regime"] == "boundary_consensus").sum()),
        analysis_status=(
            "estimated"
            if (effects["regime"] == "interior").any()
            else "insufficient_interior_cells"
        ),
    )
    write_json(output / "metadata.json", metadata)
    write_report(output / "report.md", effects, decisions, thresholds, metadata)
    return metadata


def write_report(path, effects, decisions, thresholds, metadata):
    audit = metadata["prepare_audit"]
    synthetic = bool(audit.get("synthetic", False))
    lines = [
        "# 愚者单卡因果平衡性评估报告",
        "",
        "**模拟数据演示，不代表真实卡牌平衡性结论。**"
        if synthetic
        else "基于因果概率图、条件多项选择倾向模型、有界双重稳健校准与层级经验贝叶斯去噪。",
        "",
        f"- **范围**：{', '.join(metadata['config']['versions'])} / {metadata['config']['character']} / A{metadata['config']['ascension']} / 标准单人",
        f"- **人群与样本**：白名单层级 `{audit['selected_tier']}`；独立玩家 {metadata['n_players']}；对局 {metadata['n_runs']}；机会行 {metadata['n_rows']}；覆盖卡牌 {metadata['n_cards']} 张",
        f"- **情景分流**：内部重叠可估格（Regime I）{metadata['n_interior_cells']} 个；高玩共识边界格（Regime II）{metadata['n_boundary_cells']} 个；核心预后平衡通过 {int(effects['diagnostics_pass'].sum())}/{metadata['n_interior_cells']} 个",
        "",
        "## 1. 分稀有度经验贝叶斯去噪阈值",
        "",
        "| 稀有度 | 首张先验均值 $\\hat{\\mu}_{R,0}$ | 真实强度标准差 $\\hat{\\tau}_R$ | 增强阈值 $\\lambda_1$ | 首张削弱阈值 $\\lambda_2$ | 单时期破格线 $\\lambda_2^{\\text{stage}}$ | 有效格数 | 有效卡数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rarity, v in sorted(thresholds.items()):
        lines.append(
            f"| {rarity} | {v['mu_first']:+.4f} | {v['tau']:.4f} | {v['lambda1']:+.4f} | {v['lambda2']:+.4f} | {v['lambda2_stage']:+.4f} | {v['n_cells']} | {v['n_cards']} |"
        )

    rec = decisions.loc[decisions["recommendation"] != "insufficient_evidence"]
    lines += ["", "## 2. 平衡性评估建议清单", ""]
    if len(rec):
        lines += [
            "| 卡牌 ID | 稀有度 | 有效格数 | 边界格数 | 判定结果 |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for r in rec.itertuples():
            lines.append(
                f"| `{r.card_id}` | {r.rarity} | {r.n_effective_cells} | {r.n_boundary_cells} | {r.recommendation} |"
            )
    else:
        lines.append("当前样本下暂无满足去噪极值与平衡条件的显著失衡卡牌。")

    interior = effects.loc[effects["regime"] == "interior"].sort_values(
        "delta_eb", ascending=False
    )
    if len(interior):
        lines += [
            "",
            "## 3. 内部重叠格 Top 10 正向 / 负向去噪效应一览",
            "",
            "| 卡牌 | 稀有度 | 时期 | 张数 | N(重叠) | 原始 $\\widehat{\\Delta p}$ | 聚类 SE | 去噪 $\\widetilde{\\Delta p}$ | 后验 SE | 区间 [下界, 上界] | 平衡 |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        top_bot = pd.concat([interior.head(10), interior.tail(10)]).drop_duplicates(
            ["card_id", "phase", "copies"]
        )
        for r in top_bot.itertuples():
            lines.append(
                f"| `{r.card_id}` | {r.rarity} | {r.phase} | {r.copies} | {r.n_overlap} | {r.delta:+.4f} | {r.se:.4f} | {r.delta_eb:+.4f} | {r.se_eb:.4f} | [{r.lower:+.4f}, {r.upper:+.4f}] | {'✓' if r.balance_pass else '✗'} |"
            )

    boundary = effects.loc[
        (effects["regime"] == "boundary_consensus") & (effects["boundary_label"] != "")
    ].sort_values("pick_rate", ascending=False)
    if len(boundary):
        lines += [
            "",
            "## 4. 高玩共识边界卡（正值性边界分流）",
            "",
            "| 卡牌 | 稀有度 | 时期 | 张数 | 出现次数 | 抓取次数 | 抓取率 | 多项选择效用 | 边界分类 |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in boundary.itertuples():
            lines.append(
                f"| `{r.card_id}` | {r.rarity} | {r.phase} | {r.copies} | {r.n} | {r.n_treated} | {r.pick_rate:.1%} | {r.card_utility:+.2f} | {r.boundary_label} |"
            )

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
