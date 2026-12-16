"""CLI entry point for `stratgen-skill` (`uvx stratgen-skill`, login, doctor, stdio/HTTP MCP)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stratgen_skill import __author__, __version__
from stratgen_skill.auth import (
    DEFAULT_CLOUD_URL,
    clear_cloud_credentials,
    resolve_execution_mode,
    save_cloud_credentials,
)
from stratgen_skill.mcp_server import StratGenMcpServer
from stratgen_skill.router import StratGenRouter
from stratgen_skill.updater import check_for_updates

__all__ = ["main"]


def main() -> None:
    """Parse CLI arguments and run subcommands or launch the MCP server (stdio/HTTP)."""
    parser = argparse.ArgumentParser(
        prog="stratgen-skill",
        description="StratGen Portable 5-Pillar Quant AI Skill & MCP Server (Free Python + Cloud Pro Tensor v2).",
    )
    parser.add_argument("--profile", default="all", choices=["discovery", "validation", "portfolio", "all"])
    parser.add_argument("--mode", default="auto", choices=["auto", "local", "cloud"])
    parser.add_argument("--workspace", default=None, help="Directory for local data/portfolios/exports.")
    parser.add_argument("--http", action="store_true", help="Run as Streamable HTTP MCP server instead of stdio.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5199)

    sub = parser.add_subparsers(dest="command")
    p_login = sub.add_parser("login", help="Authenticate with StratGen Cloud Pro (Tensor v2 + Cloud Persistence).")
    p_login.add_argument("--api-key", required=True)
    p_login.add_argument("--cloud-url", default=DEFAULT_CLOUD_URL)

    sub.add_parser("logout", help="Clear StratGen Cloud Pro credentials and revert to Free Local Python Mode.")
    sub.add_parser("status", help="Show active mode, engine, and Global Execution Rules.")
    sub.add_parser("doctor", help="Verify Python dependencies, sample data, and engine readiness.")
    p_upd = sub.add_parser("check-updates", help="Check GitHub for a newer stratgen-skill release.")
    p_upd.add_argument("--force", action="store_true", help="Bypass the 12-hour cache and check GitHub now.")

    args = parser.parse_args()
    ws = Path(args.workspace) if args.workspace else None

    if args.command == "login":
        print(json.dumps(save_cloud_credentials(args.api_key, args.cloud_url), indent=2))
        return
    if args.command == "logout":
        print(json.dumps(clear_cloud_credentials(), indent=2))
        return
    if args.command == "status":
        router = StratGenRouter(workspace_dir=ws, mode=args.mode)
        print(json.dumps(router.get_status(), indent=2))
        return
    if args.command == "check-updates":
        print(json.dumps(check_for_updates(force=args.force), indent=2))
        return
    if args.command == "doctor":
        router = StratGenRouter(workspace_dir=ws, mode=args.mode)
        syms = router.data.list_symbols()
        print(
            json.dumps(
                {
                    "status": "healthy",
                    "version": __version__,
                    "mode": resolve_execution_mode(args.mode),
                    "available_symbols": len(syms),
                    "global_rules": {
                        "slippage_ticks": router.settings.slippage_ticks,
                        "round_trip_commission": router.settings.round_trip_commission,
                        "exit_on_bar_close": router.settings.exit_on_bar_close,
                    },
                    "update_check": check_for_updates(force=False),
                },
                indent=2,
            )
        )
        return

    router = StratGenRouter(workspace_dir=ws, mode=args.mode)
    server = StratGenMcpServer(router=router, profile=args.profile)
    if args.http:
        server.run_http(host=args.host, port=args.port)
    else:
        server.run_stdio()


if __name__ == "__main__":
    main()
