"""Command-line entry point for SONA simulation modes and dashboard."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .orchestration import SONARunConfig, SUPPORTED_MODES, run_sona

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = PROJECT_ROOT / "dashboard" / "app.py"


def _run_command(args):
    if args.config:
        config = SONARunConfig.from_json(args.config)
    else:
        config = SONARunConfig()
    updates = {}
    if args.mode:
        updates["mode"] = args.mode
    if args.seed is not None:
        updates["seed"] = args.seed
        if config.seeds is not None:
            updates["seeds"] = tuple(args.seed + offset for offset in range(len(config.seeds)))
    if args.output_root:
        updates["output_root"] = str(args.output_root)
    if updates:
        config = replace(config, **updates)
    config.validate()
    result = run_sona(config)
    manifest_path = result["output_locations"]["run_manifest"]
    print(f"SONA run completed: {manifest_path}")
    print(json.dumps(result["outcomes"], indent=2, allow_nan=False))
    return 0


def _dashboard_command(args):
    import streamlit.web.cli as streamlit_cli

    sys.argv = ["streamlit", "run", str(DASHBOARD), "--server.port", str(args.port)]
    if args.address:
        sys.argv.extend(["--server.address", args.address])
    streamlit_cli.main()
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["dashboard"]
    parser = argparse.ArgumentParser(prog="sona", description="SONA AI-native wireless research application")
    commands = parser.add_subparsers(dest="command", required=True)

    dashboard = commands.add_parser("dashboard", help="launch the Streamlit research dashboard")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.add_argument("--address", type=str, default=None)
    dashboard.set_defaults(handler=_dashboard_command)

    run = commands.add_parser("run", help="execute one reproducible simulation mode")
    run.add_argument("--mode", choices=SUPPORTED_MODES, help="overrides mode in the JSON configuration")
    run.add_argument("--config", type=Path, help="mode-specific JSON configuration")
    run.add_argument("--seed", type=int, help="overrides the primary random seed")
    run.add_argument("--output-root", type=Path, help="base directory for a unique run folder")
    run.set_defaults(handler=_run_command)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
