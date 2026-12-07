"""Measure cohort capacity without treating native runs as certified decisions."""

import csv
import json
from pathlib import Path

from .io import read_records, sha256, write_json, write_jsonl
from .schema import entity_id, load_history


def recorded_three_card_nodes(run):
    """Count unambiguous recorded three-card menus, before reconstruction checks."""
    count = 0
    for act in run.get("map_point_history", []):
        for node in act:
            stats = node.get("player_stats", [])
            if len(stats) != 1:
                continue
            choices = stats[0].get("card_choices", [])
            if (
                len(choices) == 3
                and all(c.get("card", {}).get("id") for c in choices)
                and len({entity_id(c["card"]) for c in choices}) == 3
                and all(isinstance(c.get("was_picked"), bool) for c in choices)
                and sum(c["was_picked"] for c in choices) <= 1
            ):
                count += 1
    return count


def audit_capacity(pool, history_directory, output, config):
    pool, history_directory, output = map(Path, (pool, history_directory, output))
    output.mkdir(parents=True, exist_ok=True)
    history_path = history_directory / "history.jsonl"
    history_digest = sha256(history_path)
    history = load_history(history_path, config)
    audit = json.loads(
        (history_directory / "history_audit.json").read_text(encoding="utf-8")
    )
    complete = {p["player_token"] for p in audit["players"] if p["complete"]}
    summary = history.groupby("player_token")["won"].agg(["count", "sum"])
    if sha256(history_path) != history_digest:
        raise RuntimeError("history changed while reading; retry capacity audit")
    accounts = {
        token: dict(n=int(row["count"]), wr=float(row["sum"] / row["count"]))
        for token, row in summary.iterrows()
        if token in complete
    }
    records = list(read_records(pool / "target-records.jsonl"))
    pool_audit = json.loads((pool / "pool_audit.json").read_text(encoding="utf-8"))
    by_hash = {r["run_hash"]: r for r in records}
    for source in sorted({r["source_shard"] for r in records}):
        for run in read_records(source):
            row = by_hash[run["run_hash"]]
            row["recorded_three_card_nodes"] = recorded_three_card_nodes(run)
    rows = list(by_hash.values())
    tokens = {r["player_token"] for r in rows if r["player_token"]}
    policies = [(20, 0.50)] + [
        (10, wr) for wr in (0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.0)
    ]
    policies += [(1, 0.0)]
    capacity = []
    for min_n, min_wr in policies:
        eligible = {
            token
            for token in tokens & accounts.keys()
            if accounts[token]["n"] >= min_n and accounts[token]["wr"] >= min_wr
        }
        selected = [r for r in rows if r["player_token"] in eligible]
        with_menu = [r for r in selected if r["recorded_three_card_nodes"] > 0]
        capacity.append(
            dict(
                min_history_runs=min_n,
                min_history_wr=min_wr,
                accounts=len(eligible),
                target_runs=len(selected),
                accounts_with_recorded_three_card_nodes=len(
                    {r["player_token"] for r in with_menu}
                ),
                runs_with_recorded_three_card_nodes=len(with_menu),
                recorded_three_card_nodes=sum(
                    r["recorded_three_card_nodes"] for r in selected
                ),
                reaches_illustrative_scale=len(eligible) >= 50
                and len(selected) >= 1000,
            )
        )
    unknown = tokens - complete
    result = dict(
        raw_pool_runs=len(rows),
        identified_runs=sum(bool(r["player_token"]) for r in rows),
        identified_accounts=len(tokens),
        anonymous_runs=sum(not r["player_token"] for r in rows),
        history_resolved_accounts=len(tokens & complete),
        unresolved_accounts=len(unknown),
        runs_from_unresolved_accounts=sum(r["player_token"] in unknown for r in rows),
        unknown_tokens=sorted(unknown),
        capacity=capacity,
        scope="Exact target versions, FOOL A10 standard solo; custom/modifiers and first-floor abandonment excluded.",
        caveat="Recorded menus are not certified causal snapshots; no native reconstruction coverage is claimed.",
        history_sha256=history_digest,
        pool_manifest_sha256=sha256(pool / "target-records.jsonl"),
        source_complete=pool_audit.get("source_complete", False),
    )
    write_json(output / "cohort_capacity.json", result)
    write_jsonl(output / "run_capacity.jsonl", rows)
    experienced = {
        token for token in tokens & accounts.keys() if accounts[token]["n"] >= 10
    }
    write_jsonl(
        output / "experienced_candidates.jsonl",
        (
            dict(
                row,
                history_runs=accounts[row["player_token"]]["n"],
                history_wr=accounts[row["player_token"]]["wr"],
            )
            for row in rows
            if row["player_token"] in experienced
        ),
    )
    with (output / "cohort_capacity.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(capacity[0]))
        writer.writeheader()
        writer.writerows(capacity)
    report = [
        "# 愚者研究样本容量审计",
        "",
        f"目标版本基础池：{len(tokens)} 个可识别账号、{result['identified_runs']} 局；"
        f"另有 {result['anonymous_runs']} 局匿名对局。",
        f"已完成历史核查 {result['history_resolved_accounts']} 个账号；"
        f"未决 {len(unknown)} 个账号、{result['runs_from_unresolved_accounts']} 局。"
        "未决账号没有按零胜率处理。",
        "",
        "| 历史局数门槛 | 胜率门槛 | 账号 | 目标版本对局 | 含三选一记录的局 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in capacity:
        report.append(
            f"| {row['min_history_runs']} | {row['min_history_wr']:.0%} | "
            f"{row['accounts']} | {row['target_runs']} | "
            f"{row['runs_with_recorded_three_card_nodes']} |"
        )
    report.extend(
        [
            "",
            "这里的对局均已按 run_hash 去重，限制为 v0.113.0/0.113.1、FOOL、A10、"
            "标准单人，排除自定义、修饰符和第一层未完成即放弃的局。",
            "历史门槛使用全版本、全角色 A10 标准单人战绩；只统计目标版本中实际贡献对局的账号。",
            "三选一记录要求恰好三个不同卡牌选项且最多抓取一个。它仅反映原始日志容量，"
            "尚未验证决策前状态，不能当作可用于 AIPW 的轨迹。",
            "匿名对局不参与白名单，也无法控制账号水平。",
            "本表仅比较容量；实际主队列由当前配置的cohort_policy指定。"
            "宽松门槛下的人群不能自动称为高玩。",
            "`experienced_candidates.jsonl` 保存历史至少10局、不限胜率的扩样候选池，"
            "包含已核实历史局数和胜率，供后续重建；不代表通过因果估计质检。",
            "各卡牌分情景的 N≥50 仍需在重建后单独核查；总局数达到 1000 不保证覆盖。",
        ]
    )
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return result
