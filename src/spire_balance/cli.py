import argparse
import json
import sys
from pathlib import Path

import httpx

from .capacity import audit_capacity
from .codex_replay import convert_directory
from .cohort import select_cohort
from .collection import collect_player_history, collect_replays
from .config import load_config
from .demo import make_demo
from .download import fetch, fetch_archives, fetch_native_metrics, fetch_replay_index
from .native_pool import fetch_native_index, filter_native_pool
from .pipeline import estimate
from .prepare import audit_native, prepare


def parser():
    root = argparse.ArgumentParser(description="Spire Codex 单卡机会成本 AIPW 评估")
    root.add_argument(
        "--config", type=Path, help="TOML configuration (default: protocol defaults)"
    )
    commands = root.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch", help="Download documented Codex exports")
    command.add_argument("--output", type=Path, default=Path("data/raw"))
    command.add_argument(
        "--full-history",
        action="store_true",
        help="Also download the complete multi-GB history dump",
    )
    command.add_argument(
        "--pages",
        type=int,
        help="Bounded paginated sampling instead of complete version files",
    )
    command.add_argument("--limit", type=int, default=1000)
    command = commands.add_parser(
        "replay-index",
        help="Browse official replay index and filter target versions locally",
    )
    command.add_argument("--output", type=Path, default=Path("data/replays"))
    command.add_argument("--max-pages", type=int, default=200)
    command = commands.add_parser(
        "native-index",
        help="Browse ordinary FOOL A10 solo runs, including runs without replay",
    )
    command.add_argument("--output", type=Path, default=Path("data/native-study"))
    command.add_argument("--max-pages", type=int, default=250)
    command = commands.add_parser(
        "native-pool",
        help="Filter ordinary bulk exports and audit candidate account/run capacity",
    )
    command.add_argument("--raw", type=Path, default=Path("data/raw"))
    command.add_argument("--output", type=Path, default=Path("data/native-study/pool"))
    command = commands.add_parser(
        "cohort-capacity", help="Measure accounts/runs at each history threshold"
    )
    command.add_argument("--pool", type=Path, default=Path("data/native-study/pool"))
    command.add_argument(
        "--history-directory", type=Path, default=Path("data/player-history")
    )
    command.add_argument("--output", type=Path, default=Path("outputs/native-capacity"))
    command = commands.add_parser(
        "select-cohort", help="Freeze a Codex-only fixed-threshold cohort"
    )
    command.add_argument("--pool", type=Path, default=Path("data/native-study/pool"))
    command.add_argument(
        "--history-directory", type=Path, default=Path("data/player-history")
    )
    command.add_argument("--output", type=Path, default=Path("data/selected-cohort"))
    command = commands.add_parser(
        "definitions",
        help="Fetch hash-verified beta definitions for exact game patches",
    )
    command.add_argument("--output", type=Path, default=Path("data/raw"))
    command = commands.add_parser(
        "native-metrics", help="Fetch version-scoped native Codex Lift tables"
    )
    command.add_argument("--output", type=Path, default=Path("data/native-metrics"))
    for name, help_text in [
        (
            "player-history",
            "Collect all-version history for indexed candidate accounts",
        ),
        ("collect-replays", "Download and audit target-version replay/native pairs"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--candidates", type=Path, default=Path("data/replays/candidates.jsonl")
        )
        command.add_argument(
            "--output",
            type=Path,
            default=Path(
                "data/player-history"
                if name == "player-history"
                else "data/replays/pairs"
            ),
        )
        if name == "collect-replays":
            command.add_argument(
                "--history-directory", type=Path, default=Path("data/player-history")
            )
    command = commands.add_parser(
        "convert-replays", help="Forward replay and verify native resource checksums"
    )
    command.add_argument("--pairs", type=Path, default=Path("data/replays/pairs"))
    command.add_argument(
        "--definitions", type=Path, default=Path("data/raw/definitions")
    )
    command.add_argument("--output", type=Path, default=Path("data/verified"))
    command.add_argument(
        "--metrics-directory", type=Path, default=Path("data/native-metrics")
    )
    command = commands.add_parser(
        "audit", help="Audit native data availability without inferring snapshots"
    )
    command.add_argument("--runs", type=Path, required=True)
    command.add_argument(
        "--output", type=Path, default=Path("outputs/native_audit.json")
    )
    command = commands.add_parser(
        "prepare", help="Whitelist and forward replay verified decision trajectories"
    )
    command.add_argument("--history", type=Path, required=True)
    command.add_argument("--runs", type=Path, required=True)
    command.add_argument("--cards", type=Path, required=True)
    command.add_argument("--output", type=Path, default=Path("data/prepared"))
    command.add_argument(
        "--history-complete",
        action="store_true",
        help="Declare that the all-version history is complete, not a sampled page",
    )
    command = commands.add_parser(
        "estimate", help="Cross-fit nuisances, estimate effects, diagnose and classify"
    )
    command.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    command.add_argument("--output", type=Path, default=Path("outputs/analysis"))
    command = commands.add_parser(
        "demo", help="Run the entire pipeline using explicitly SYNTHETIC data"
    )
    command.add_argument("--output", type=Path, default=Path("outputs/demo"))
    command.add_argument("--runs", type=int, default=960)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "fetch":
            result = fetch(
                args.output,
                config.versions,
                full_history=args.full_history,
                pages=args.pages,
                limit=args.limit,
            )
        elif args.command == "replay-index":
            result = fetch_replay_index(args.output, config, args.max_pages)
        elif args.command == "native-index":
            result = fetch_native_index(args.output, config, args.max_pages)
        elif args.command == "native-pool":
            result = filter_native_pool(args.raw, args.output, config)
        elif args.command == "cohort-capacity":
            result = audit_capacity(
                args.pool, args.history_directory, args.output, config
            )
        elif args.command == "select-cohort":
            result = select_cohort(
                args.pool, args.history_directory, args.output, config
            )
        elif args.command == "definitions":
            with httpx.Client(timeout=90, follow_redirects=True) as client:
                archived = fetch_archives(client, args.output, config.versions)
            result = dict(
                commit=archived["commit"], files_downloaded=len(archived["files"])
            )
        elif args.command == "native-metrics":
            result = fetch_native_metrics(args.output, config)
        elif args.command == "player-history":
            result = collect_player_history(args.candidates, args.output, config)
        elif args.command == "collect-replays":
            result = collect_replays(
                args.candidates,
                args.output,
                config,
                history_directory=args.history_directory,
            )
        elif args.command == "convert-replays":
            result = convert_directory(
                args.pairs,
                args.definitions,
                args.output,
                config,
                args.metrics_directory,
            )
        elif args.command == "audit":
            result = audit_native(args.runs, args.output, config)
        elif args.command == "prepare":
            result = prepare(
                args.history,
                args.runs,
                args.cards,
                args.output,
                config,
                history_complete=args.history_complete,
            )
        elif args.command == "estimate":
            result = estimate(args.prepared, args.output, config)
        else:
            if config.character != "FOOL":
                raise ValueError("the built-in synthetic fixture is for FOOL only")
            source = make_demo(args.output / "synthetic", args.runs, config.seed)
            prepared = args.output / "prepared"
            prepare(
                source / "history.jsonl",
                source / "runs.jsonl",
                source / "cards.json",
                prepared,
                config,
                history_complete=True,
            )
            result = estimate(prepared, args.output / "analysis", config)
        compact = {
            k: v
            for k, v in result.items()
            if k
            not in {
                "config",
                "prepare_audit",
                "dependencies",
                "prepared_sha256",
                "strict_gold_cells",
                "selected_gold_cells",
                "source_audits",
                "implementation_sha256",
            }
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, httpx.HTTPError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
