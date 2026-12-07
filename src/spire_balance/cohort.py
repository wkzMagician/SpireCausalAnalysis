"""Freeze a Codex cohort with complete uploaded account histories."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

from .capacity import recorded_three_card_nodes
from .io import read_records, sha256, write_json, write_jsonl
from .schema import load_history


def select_cohort(pool, history_directory, output, config):
    if config.cohort_policy != "fixed":
        raise ValueError("select-cohort requires cohort_policy=fixed")
    pool, history_directory, output = map(Path, (pool, history_directory, output))
    output.mkdir(parents=True, exist_ok=True)
    history_path = history_directory / "history.jsonl"
    history_digest = sha256(history_path)
    history = load_history(history_path, config)
    history_audit = json.loads(
        (history_directory / "history_audit.json").read_text(encoding="utf-8")
    )
    complete = {p["player_token"] for p in history_audit["players"] if p["complete"]}
    summary = history.groupby("player_token")["won"].agg(["count", "sum"])
    accounts = {
        t: dict(n=int(r["count"]), wins=int(r["sum"]), wr=float(r["sum"] / r["count"]))
        for t, r in summary.iterrows()
        if t in complete
    }
    manifest = {r["run_hash"]: r for r in read_records(pool / "target-records.jsonl")}
    tokens = {r["player_token"] for r in manifest.values() if r["player_token"]}
    eligible = {
        t
        for t in tokens & accounts.keys()
        if config.player_eligible(accounts[t]["n"], accounts[t]["wr"])
    }
    selected = {
        key: dict(row)
        for key, row in manifest.items()
        if row["player_token"] in eligible
    }
    run_counts, menu_runs, seen = Counter(), Counter(), set()
    wins = 0
    destination = output / "native-runs.jsonl.gz"
    partial = destination.with_suffix(".gz.writing")
    source_hashes = {}
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as stream:
        for source in sorted({r["source_shard"] for r in selected.values()}):
            source_hashes[source] = sha256(source)
            for run in read_records(source):
                key = run["run_hash"]
                if key not in selected or key in seen:
                    continue
                row, token = selected[key], run.get("player_token")
                if token != row["player_token"]:
                    raise ValueError(f"native/manifest player mismatch: {key}")
                seen.add(key)
                menus = recorded_three_card_nodes(run)
                row.update(
                    recorded_three_card_nodes=menus,
                    history_runs=accounts[token]["n"],
                    history_wr=accounts[token]["wr"],
                )
                run_counts[token] += 1
                menu_runs[token] += menus > 0
                wins += int(run["win"])
                stream.write(json.dumps(run, ensure_ascii=False) + "\n")
    if seen != selected.keys():
        raise ValueError("selected trajectories are missing from the source shards")
    if sha256(history_path) != history_digest:
        raise RuntimeError("history changed during selection; rerun select-cohort")
    partial.replace(destination)
    write_jsonl(output / "selected-runs.jsonl", selected.values())
    write_jsonl(
        output / "decision-candidates.jsonl",
        (r for r in selected.values() if r["recorded_three_card_nodes"] > 0),
    )
    write_jsonl(
        output / "history.jsonl",
        (r for r in read_records(history_path) if r["player_token"] in eligible),
    )
    write_json(
        output / "history_audit.json",
        dict(
            complete=True,
            scope="Complete all-version A10 standard-solo query histories for selected accounts only",
            players=[
                dict(
                    player_token=t,
                    complete=True,
                    n=accounts[t]["n"],
                    wins=accounts[t]["wins"],
                )
                for t in sorted(eligible)
            ],
        ),
    )
    players = [
        dict(
            player_token=t,
            history_runs=accounts[t]["n"],
            history_wins=accounts[t]["wins"],
            history_wr=accounts[t]["wr"],
            target_runs=run_counts[t],
            runs_with_recorded_menus=menu_runs[t],
        )
        for t in sorted(eligible)
    ]
    with (output / "player_whitelist.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "player_token",
                "history_runs",
                "history_wins",
                "history_wr",
                "target_runs",
                "runs_with_recorded_menus",
            ],
        )
        writer.writeheader()
        writer.writerows(players)
    unknown = tokens - complete
    audit = dict(
        source="Spire Codex only",
        config=config.as_dict(),
        min_history_runs=config.fixed_min_runs,
        min_history_wr=config.fixed_min_wr,
        accounts=len(eligible),
        target_runs=len(selected),
        accounts_with_recorded_menus=sum(n > 0 for n in menu_runs.values()),
        runs_with_recorded_menus=sum(menu_runs.values()),
        recorded_three_card_nodes=sum(
            r["recorded_three_card_nodes"] for r in selected.values()
        ),
        target_wins=wins,
        target_wr=wins / len(selected) if selected else None,
        median_player_history_wr=median(accounts[t]["wr"] for t in eligible)
        if eligible
        else None,
        unresolved_accounts=len(unknown),
        excluded_unresolved_runs=sum(
            r["player_token"] in unknown for r in manifest.values()
        ),
        selected_account_histories_complete=True,
        history_scope="All versions and characters, A10 standard solo; first-floor abandonment excluded. Selection uses outcomes per protocol; fold-local U remains pre-run only.",
        trajectory_status="Native trajectories and recorded menus; pre-decision reconstruction and causal quality checks remain pending.",
        history_sha256=history_digest,
        pool_manifest_sha256=sha256(pool / "target-records.jsonl"),
        native_runs_sha256=sha256(destination),
        source_shard_sha256=source_hashes,
    )
    write_json(output / "cohort_audit.json", audit)
    report = [
        "# Spire Codex 固定门槛研究队列",
        "",
        f"只使用 Spire Codex；历史 A10 标准单人至少 {config.fixed_min_runs} 局，胜率至少 {config.fixed_min_wr:.0%}。",
        "胜率使用全版本、全角色已上传历史。所有入选账号均已完成历史查询；平台无法覆盖玩家从未上传的对局。",
        "",
        f"入选 {len(eligible)} 个账号、{len(selected)} 局目标版本愚者对局；其中 {audit['runs_with_recorded_menus']} 局、{audit['accounts_with_recorded_menus']} 个账号含三选一记录。",
        f"另有 {len(unknown)} 个账号、{audit['excluded_unresolved_runs']} 局因历史核查未完成而排除，没有当作零胜率。",
        "",
        "保留所有合格对局，不为凑整到500局而抽样。版本、角色、进阶、模式和因果估计公式沿用原设定。",
        "这批人称为有经验玩家；原20局/50%、10局/35%的方案保存在 config.protocol.toml。",
        "这些是原始轨迹及可辨认的抓牌记录，尚未认证决策前卡组、资源和Boss等控制变量。",
        "完成重建后再报告因果可用局数、各卡各情景N≥50覆盖和重叠度，当前不输出平衡性结论。",
        "",
        "文件：native-runs.jsonl.gz为原始轨迹；selected-runs.jsonl为清单；decision-candidates.jsonl为含菜单记录的子集；player_whitelist.csv为账号筛选依据；history.jsonl为冻结历史。",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return audit
