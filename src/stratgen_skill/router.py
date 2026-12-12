"""Unified tool router: runs all 5 Pillars + 12 Portfolio tools locally in Python or forwards to StratGen Cloud Pro."""

from __future__ import annotations

import csv
import json
import urllib.request
import webbrowser
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd

from stratgen_skill import __version__
from stratgen_skill.auth import load_cloud_credentials, resolve_execution_mode
from stratgen_skill.config import StratGenSettings
from stratgen_skill.updater import build_update_notice, check_for_updates
from stratgen_skill.engine.backtester import run_bar_close_backtest
from stratgen_skill.engine.charts import (
    build_equity_vs_buyhold_html,
    build_monte_carlo_html,
    build_ohlcv_trades_html,
    save_chart_html,
)
from stratgen_skill.engine.codegen import (
    generate_multicharts_code,
    generate_ninjatrader8_code,
    generate_python_code,
    generate_tradestation_code,
)
from stratgen_skill.engine.data import DataRegistry
from stratgen_skill.engine.indicators import SIGNAL_CATALOG, mirror_rule_to_short, validate_rule_expression
from stratgen_skill.engine.montecarlo import run_monte_carlo
from stratgen_skill.engine.portfolio import PortfolioManager, compute_parameter_heatmap
from stratgen_skill.engine.walkforward import run_walkforward


class StratGenRouter:
    """Executes StratGen tools in Free Local Python Mode or forwards to StratGen Cloud Pro (Tensor v2)."""

    def __init__(self, workspace_dir: Optional[Path] = None, mode: str = "auto"):
        self.workspace_dir = workspace_dir or (Path.cwd() / ".stratgen_workspace")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.requested_mode = mode
        self.settings = StratGenSettings()
        self.data = DataRegistry(self.workspace_dir)
        self.portfolio = PortfolioManager(self.workspace_dir)
        self.custom_signals: Dict[str, str] = {}

        # Session state for Pillar 1 -> 5 chronological tracking
        self.last_backtest: Optional[Dict[str, Any]] = None
        self.last_walkforward: Optional[Dict[str, Any]] = None
        self.last_monte_carlo: Optional[Dict[str, Any]] = None
        self._last_notified_version: Optional[str] = None
        self.holdout_lock: Dict[str, Any] = {
            "reserved": False,
            "consumed": False,
            "symbol": None,
            "holdout_start_date": None,
            "holdout_end_date": None,
            "locked_params": None,
            "locked_rules": None,
        }

    def get_status(self) -> Dict[str, Any]:
        mode_info = resolve_execution_mode(self.requested_mode)
        return {
            "status": "ok",
            "server": "StratGen Portable Skill & MCP Server",
            "version": __version__,
            **mode_info,
            "global_rules": {
                "slippage_ticks": self.settings.slippage_ticks,
                "round_trip_commission": self.settings.round_trip_commission,
                "exit_on_bar_close": self.settings.exit_on_bar_close,
            },
            "workspace_dir": str(self.workspace_dir),
            "portfolio_strategies": len(self.portfolio.strategies),
            "blind_holdout_lock": self.holdout_lock,
            "update_check": check_for_updates(force=False),
        }

    def _forward_to_cloud(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        creds = load_cloud_credentials()
        api_key = creds.get("api_key")
        url = creds.get("cloud_url")
        if not api_key or not url:
            return {
                "status": "error",
                "error": "StratGen Cloud Pro requires authentication. Run `stratgen-skill login --api-key YOUR_KEY`.",
                "upgrade_url": "https://stratgen.ai/cloud-pro",
            }
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if "error" in body:
                return {"status": "error", "cloud_error": body["error"]}
            return body.get("result", body)

    def _maybe_attach_update_notice(self, tool_name: str, result: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "check_for_updates" or not isinstance(result, dict):
            return result
        check = check_for_updates(force=False)
        notice = build_update_notice(check)
        if notice and notice["latest_version"] != self._last_notified_version:
            self._last_notified_version = notice["latest_version"]
            enriched = dict(result)
            enriched["update_available"] = notice
            return enriched
        return result

    def dispatch(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        arguments = args or {}
        # Local version check always runs against the installed client/MCP package
        if tool_name == "check_for_updates":
            return self._tool_check_for_updates(arguments)

        mode_info = resolve_execution_mode(self.requested_mode)
        if mode_info["mode"] == "cloud_pro" and mode_info["authenticated"]:
            result = self._forward_to_cloud(tool_name, arguments)
            return self._maybe_attach_update_notice(tool_name, result)

        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None:
            return {"status": "error", "error": f"Unknown StratGen tool: {tool_name}"}
        try:
            result = handler(arguments)
        except Exception as ex:
            return {"status": "error", "tool": tool_name, "error": str(ex)}
        return self._maybe_attach_update_notice(tool_name, result)

    # --- Pillar 1: Idea Generation & Settings ---

    def _tool_check_for_updates(self, args: Dict[str, Any]) -> Dict[str, Any]:
        force = bool(args.get("force", True))
        res = check_for_updates(force=force)
        if res.get("update_available") and res.get("latest_version"):
            self._last_notified_version = res["latest_version"]
        return res

    def _tool_get_available_signals(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cat = args.get("category", "All")
        if cat and cat != "All" and cat in SIGNAL_CATALOG:
            catalog = {cat: SIGNAL_CATALOG[cat]}
        else:
            catalog = SIGNAL_CATALOG
        return {"status": "success", "catalog": catalog, "custom_signals": self.custom_signals}

    def _tool_get_stratgen_settings(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "success", "settings": self.settings.to_dict()}

    def _tool_update_stratgen_settings(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.settings.update(**args)
        return {"status": "success", "settings": self.settings.to_dict()}

    def _tool_get_imported_data_symbols(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "success", "symbols": self.data.list_symbols()}

    def _tool_import_csv_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.import_csv(
            csv_path=args["csv_path"],
            symbol=args["symbol"],
            timeframe=args.get("timeframe", "Daily"),
        )

    def _tool_fetch_yahoo_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.fetch_yahoo_data(
            symbol=args["symbol"],
            timeframe=args.get("timeframe", "Daily"),
            start_date=args.get("start_date", "2015-01-01"),
            end_date=args.get("end_date"),
            yahoo_ticker=args.get("yahoo_ticker"),
        )

    def _tool_fetch_stooq_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.fetch_stooq_data(
            symbol=args["symbol"],
            stooq_ticker=args.get("stooq_ticker"),
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
        )

    def _tool_fetch_binance_crypto_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.fetch_binance_crypto_data(
            symbol=args.get("symbol", "BTCUSD"),
            binance_pair=args.get("binance_pair"),
            timeframe=args.get("timeframe", "Daily"),
            limit=int(args.get("limit", 1000)),
        )

    def _tool_fetch_alpaca_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.fetch_alpaca_data(
            symbol=args["symbol"],
            timeframe=args.get("timeframe", "1m"),
            start_date=args.get("start_date", "2024-01-01"),
            end_date=args.get("end_date"),
            feed=args.get("feed", "iex"),
            api_key=args.get("api_key"),
            api_secret=args.get("api_secret"),
            max_pages=int(args.get("max_pages", 25)),
        )

    def _tool_fetch_databento_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.data.fetch_databento_data(
            symbol=args.get("symbol", "NQ"),
            timeframe=args.get("timeframe", "1m"),
            start_date=args.get("start_date", "2024-01-01"),
            end_date=args.get("end_date"),
            dataset=args.get("dataset", "GLBX.MDP3"),
            databento_symbol=args.get("databento_symbol"),
            stype_in=args.get("stype_in", "continuous"),
            api_key=args.get("api_key"),
        )

    def _tool_set_active_signals(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.settings.active_entry_signals = list(args.get("entry_signals", []))
        self.settings.active_exit_signals = list(args.get("exit_signals", []))
        return {
            "status": "success",
            "active_entry_signals": self.settings.active_entry_signals,
            "active_exit_signals": self.settings.active_exit_signals,
        }

    def _tool_compile_strategy_rules(self, args: Dict[str, Any]) -> Dict[str, Any]:
        errors = []
        normalized = {}
        for key in ("long_entry_expression", "short_entry_expression", "long_exit_expression", "short_exit_expression"):
            expr = args.get(key)
            if expr:
                chk = validate_rule_expression(expr)
                if not chk["valid"]:
                    errors.append(f"{key}: {chk['error']}")
                else:
                    normalized[key] = chk["normalized"]
        if errors:
            return {"status": "error", "compiled": False, "errors": errors}
        return {"status": "success", "compiled": True, "normalized": normalized}

    def _tool_register_custom_signal(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name = args["name"].strip()
        expr = args["expression"].strip()
        chk = validate_rule_expression(expr)
        if not chk["valid"]:
            return {"status": "error", "error": chk["error"]}
        self.custom_signals[name] = expr
        return {"status": "success", "registered": name, "expression": expr}

    def _tool_remove_custom_signal(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name = args["name"].strip()
        removed = self.custom_signals.pop(name, None) is not None
        return {"status": "success", "removed": removed, "name": name}

    def _tool_get_installed_custom_signals(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "success", "custom_signals": self.custom_signals}

    # --- Pillar 2: Short-Window Initial Backtest (1-2 Years) ---

    def _tool_run_backtest(self, args: Dict[str, Any]) -> Dict[str, Any]:
        symbol = args.get("symbol", self.settings.active_symbol)
        timeframe = args.get("timeframe", self.settings.active_timeframe)
        years = float(args.get("years", self.settings.pillar2_years))

        df = self.data.load_bars(
            symbol=symbol,
            timeframe=timeframe,
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
        )
        # If no explicit start/end date given, slice Pillar 2 window (1-2 yrs) BEFORE the 6-month blind holdout
        if not args.get("start_date") and not args.get("end_date"):
            holdout_months = int(args.get("exclude_recent_months", self.settings.pillar5_holdout_months))
            end_dt = pd.Timestamp(df["Date"].iloc[-1]) - pd.DateOffset(months=holdout_months)
            start_dt = end_dt - pd.DateOffset(days=int(round(years * 365.25)))
            df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)].reset_index(drop=True)

        trial_cfg = deepcopy(self.settings)
        for k in ("slippage_ticks", "round_trip_commission", "exit_on_bar_close", "stop_loss_pct", "profit_target_pct", "trailing_stop_pct", "stop_loss_dollars", "profit_target_dollars", "max_hold_bars", "principal_account_size", "contracts"):
            if k in args and args[k] is not None:
                setattr(trial_cfg, k, args[k])

        long_entry = args.get("long_entry_expression")
        short_entry = args.get("short_entry_expression")
        long_exit = args.get("long_exit_expression")
        short_exit = args.get("short_exit_expression")
        if args.get("auto_mirror_short") and not short_entry and long_entry:
            short_entry = mirror_rule_to_short(long_entry)
        if args.get("auto_mirror_short") and not short_exit and long_exit:
            short_exit = mirror_rule_to_short(long_exit)

        res = run_bar_close_backtest(
            df=df,
            symbol=symbol,
            long_entry_expr=long_entry,
            short_entry_expr=short_entry,
            long_exit_expr=long_exit,
            short_exit_expr=short_exit,
            settings=trial_cfg,
            custom_signals=self.custom_signals,
            min_ret_dd_override=args.get("min_ret_dd"),
            max_dd_pct_override=args.get("max_dd_pct"),
        )
        res["pillar"] = 2
        res["timeframe"] = timeframe
        res["params"] = {
            "stop_loss_pct": trial_cfg.stop_loss_pct,
            "profit_target_pct": trial_cfg.profit_target_pct,
            "trailing_stop_pct": trial_cfg.trailing_stop_pct,
        }
        self.last_backtest = res
        return {
            "status": "success",
            "pillar": 2,
            "symbol": res["symbol"],
            "start_date": res["start_date"],
            "end_date": res["end_date"],
            "bars": res["bars"],
            "global_rules_applied": res["global_rules_applied"],
            "metrics": {k: v for k, v in res["metrics"].items() if k not in ("equity_curve", "daily_pnl")},
        }

    def _tool_evaluate_backtest_results(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.last_backtest:
            return {"status": "error", "error": "No Pillar 2 backtest has been run yet."}
        m = self.last_backtest["metrics"]
        return {
            "status": "success",
            "pillar": 2,
            "passed_pillar2": m["passed_gate"],
            "ret_dd": m["ret_dd"],
            "max_drawdown": m["max_drawdown"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "trades_count": m["trades_count"],
            "gate_reasons": m["gate_reasons"],
            "next_step": "Proceed to Pillar 3 (run_walkforward_analysis)" if m["passed_gate"] else "Refine signals in Pillar 1 before advancing.",
        }

    def _tool_get_strategy_metrics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = self.last_walkforward or self.last_backtest
        if not source:
            return {"status": "error", "error": "No strategy run available yet."}
        m = source.get("oos_metrics") or source.get("metrics")
        return {"status": "success", "metrics": {k: v for k, v in m.items() if k not in ("equity_curve", "daily_pnl")}}

    # --- Pillar 3: Rolling Walk-Forward Analysis (6-8 Years) ---

    def _tool_run_walkforward_analysis(self, args: Dict[str, Any]) -> Dict[str, Any]:
        symbol = args.get("symbol", self.settings.active_symbol)
        timeframe = args.get("timeframe", self.settings.active_timeframe)
        years = float(args.get("years", self.settings.pillar3_years))
        reserve_months = int(args.get("reserve_blind_holdout_months", self.settings.pillar5_holdout_months))

        df = self.data.load_bars(symbol=symbol, timeframe=timeframe)
        explicit_start = args.get("start_date")
        if not explicit_start:
            latest_dt = pd.Timestamp(df["Date"].iloc[-1])
            start_dt = latest_dt - pd.DateOffset(days=int(round(years * 365.25))) - pd.DateOffset(months=reserve_months)
            df = df[df["Date"] >= start_dt].reset_index(drop=True)

        trial_cfg = deepcopy(self.settings)
        for k in ("slippage_ticks", "round_trip_commission", "exit_on_bar_close", "principal_account_size", "contracts"):
            if k in args and args[k] is not None:
                setattr(trial_cfg, k, args[k])

        res = run_walkforward(
            df=df,
            symbol=symbol,
            long_entry_expr=args.get("long_entry_expression"),
            short_entry_expr=args.get("short_entry_expression"),
            long_exit_expr=args.get("long_exit_expression"),
            short_exit_expr=args.get("short_exit_expression"),
            settings=trial_cfg,
            custom_signals=self.custom_signals,
            windows=int(args.get("windows", 6)),
            in_sample_ratio=float(args.get("in_sample_ratio", 0.70)),
            is_days=int(args["is_days"]) if args.get("is_days") is not None else None,
            oos_days=int(args["oos_days"]) if args.get("oos_days") is not None else None,
            start_date=explicit_start,
            auto_mirror_short=bool(args.get("auto_mirror_short", False)),
            reserve_blind_holdout_months=reserve_months,
            sl_grid=args.get("sl_grid"),
            pt_grid=args.get("pt_grid"),
            sl_dollars_grid=args.get("sl_dollars_grid"),
            pt_dollars_grid=args.get("pt_dollars_grid"),
            p1_grid=args.get("p1_grid"),
            p2_grid=args.get("p2_grid"),
            min_ret_dd_override=args.get("min_ret_dd"),
            max_dd_pct_override=args.get("max_dd_pct"),
        )
        res["timeframe"] = timeframe
        self.last_walkforward = res

        # Lock Pillar 5B anti-leakage holdout state
        bh = res["blind_holdout"]
        self.holdout_lock = {
            "reserved": bh["reserved"],
            "consumed": False,
            "symbol": res["symbol"],
            "timeframe": timeframe,
            "holdout_start_date": bh["holdout_start_date"],
            "holdout_end_date": bh["holdout_end_date"],
            "locked_params": res["locked_final_params"],
            "locked_rules": res["rules"],
        }

        return {
            "status": "success",
            "pillar": 3,
            "symbol": res["symbol"],
            "wfo_start_date": res["wfo_start_date"],
            "wfo_end_date": res["wfo_end_date"],
            "windows_completed": res["windows_completed"],
            "risk_mode": res["risk_mode"],
            "blind_holdout": bh,
            "locked_final_params": res["locked_final_params"],
            "global_rules_applied": res["global_rules_applied"],
            "oos_metrics": {k: v for k, v in res["oos_metrics"].items() if k not in ("equity_curve", "daily_pnl")},
            "windows": res["windows"],
        }

    def _tool_evaluate_walkforward_results(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.last_walkforward:
            return {"status": "error", "error": "No Pillar 3 Walk-Forward run available yet."}
        m = self.last_walkforward["oos_metrics"]
        return {
            "status": "success",
            "pillar": 3,
            "passed_pillar3": m["passed_gate"],
            "oos_ret_dd": m["ret_dd"],
            "oos_max_drawdown": m["max_drawdown"],
            "oos_max_drawdown_pct": m["max_drawdown_pct"],
            "oos_trades_count": m["trades_count"],
            "gate_reasons": m["gate_reasons"],
            "next_step": "Proceed to Pillar 4 (run_monte_carlo_analysis with simulations=1000, oos_only=true)" if m["passed_gate"] else "Try run_separate_long_short_walkforward (independent Long-Only + Short-Only WFO -> Combine L+S) or refine rules in Pillar 1.",
        }

    def _tool_run_separate_long_short_walkforward(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        StratGenV3 Desktop Directional Workflow:
          1. Run an independent Long-Only Walk-Forward (optimizing its own p1/p2 & SL/PT per window).
          2. Run an independent Short-Only Walk-Forward (using explicit short_entry_expression or directional mirror).
          3. Stitch combined Both (L+S) OOS trades & metrics, optionally add Long, Short, and Combined L+S to Portfolio,
             and store independent `long_windows` + `short_windows` for exact `nq1440LS` code export.
        """
        from stratgen_skill.engine.backtester import TradeRecord, compute_performance_metrics

        symbol = args.get("symbol", self.settings.active_symbol)
        timeframe = args.get("timeframe", self.settings.active_timeframe)
        years = float(args.get("years", self.settings.pillar3_years))
        reserve_months = int(args.get("reserve_blind_holdout_months", self.settings.pillar5_holdout_months))

        long_entry = args.get("long_entry_expression")
        short_entry = args.get("short_entry_expression")
        long_exit = args.get("long_exit_expression")
        short_exit = args.get("short_exit_expression")
        if not short_entry and long_entry and args.get("auto_mirror_short", True):
            short_entry = mirror_rule_to_short(long_entry)
        if not short_exit and long_exit and args.get("auto_mirror_short", True):
            short_exit = mirror_rule_to_short(long_exit)
        if not long_entry or not short_entry:
            return {
                "status": "error",
                "error": "Both long_entry_expression and short_entry_expression (or auto_mirror_short=true) are required.",
            }

        df = self.data.load_bars(symbol=symbol, timeframe=timeframe)
        explicit_start = args.get("start_date")
        if not explicit_start:
            latest_dt = pd.Timestamp(df["Date"].iloc[-1])
            start_dt = latest_dt - pd.DateOffset(days=int(round(years * 365.25))) - pd.DateOffset(months=reserve_months)
            df = df[df["Date"] >= start_dt].reset_index(drop=True)

        trial_cfg = deepcopy(self.settings)
        for k in ("slippage_ticks", "round_trip_commission", "exit_on_bar_close", "principal_account_size", "contracts"):
            if k in args and args[k] is not None:
                setattr(trial_cfg, k, args[k])

        common_kw = dict(
            df=df,
            symbol=symbol,
            settings=trial_cfg,
            custom_signals=self.custom_signals,
            windows=int(args.get("windows", 6)),
            in_sample_ratio=float(args.get("in_sample_ratio", 0.70)),
            is_days=int(args["is_days"]) if args.get("is_days") is not None else None,
            oos_days=int(args["oos_days"]) if args.get("oos_days") is not None else None,
            start_date=explicit_start,
            reserve_blind_holdout_months=reserve_months,
            sl_grid=args.get("sl_grid"),
            pt_grid=args.get("pt_grid"),
            sl_dollars_grid=args.get("sl_dollars_grid"),
            pt_dollars_grid=args.get("pt_dollars_grid"),
            p1_grid=args.get("p1_grid"),
            p2_grid=args.get("p2_grid"),
            min_ret_dd_override=args.get("min_ret_dd"),
            max_dd_pct_override=args.get("max_dd_pct"),
        )

        # 1. Independent Long-Only WFO
        wf_long = run_walkforward(
            long_entry_expr=long_entry,
            short_entry_expr=None,
            long_exit_expr=long_exit,
            short_exit_expr=None,
            **common_kw,
        )
        # 2. Independent Short-Only WFO
        wf_short = run_walkforward(
            long_entry_expr=None,
            short_entry_expr=short_entry,
            long_exit_expr=None,
            short_exit_expr=short_exit,
            **common_kw,
        )

        # 3. Stitch Combined Both (L+S) OOS trades & metrics
        combined_trades = sorted(
            wf_long["oos_trades"] + wf_short["oos_trades"],
            key=lambda t: t.get("exit_time", ""),
        )
        combined_metrics = compute_performance_metrics(
            trades=[TradeRecord(**t) for t in combined_trades],
            principal_account_size=trial_cfg.principal_account_size,
            min_ret_dd=args.get("min_ret_dd") if args.get("min_ret_dd") is not None else trial_cfg.min_ret_dd,
            max_dd_pct_of_principal=(
                args.get("max_dd_pct") if args.get("max_dd_pct") is not None else trial_cfg.max_dd_pct_of_principal
            ),
        )

        combined_rules = {
            "long_entry": wf_long["rules"].get("long_entry"),
            "long_exit": wf_long["rules"].get("long_exit"),
            "short_entry": wf_short["rules"].get("short_entry"),
            "short_exit": wf_short["rules"].get("short_exit"),
        }

        combined_wf = {
            "symbol": wf_long["symbol"],
            "timeframe": timeframe,
            "pillar": 3,
            "mode": "separate_long_short_combined",
            "wfo_start_date": wf_long["wfo_start_date"],
            "wfo_end_date": wf_long["wfo_end_date"],
            "windows_completed": wf_long["windows_completed"],
            "risk_mode": wf_long["risk_mode"],
            "blind_holdout": wf_long["blind_holdout"],
            "locked_final_params": wf_long["locked_final_params"],
            "locked_final_params_long": wf_long["locked_final_params"],
            "locked_final_params_short": wf_short["locked_final_params"],
            "global_rules_applied": wf_long["global_rules_applied"],
            "rules": combined_rules,
            "oos_metrics": combined_metrics,
            "windows": wf_long["windows"],
            "long_windows": wf_long["windows"],
            "short_windows": wf_short["windows"],
            "oos_trades": combined_trades,
        }
        self.last_walkforward = combined_wf

        bh = wf_long["blind_holdout"]
        self.holdout_lock = {
            "reserved": bh["reserved"],
            "consumed": False,
            "symbol": wf_long["symbol"],
            "timeframe": timeframe,
            "holdout_start_date": bh["holdout_start_date"],
            "holdout_end_date": bh["holdout_end_date"],
            "locked_params": wf_long["locked_final_params"],
            "locked_rules": combined_rules,
        }

        added_portfolio: Dict[str, Any] = {}
        if args.get("add_to_portfolio", True):
            prefix = args.get("strategy_name") or f"{wf_long['symbol']}_SepLS"
            e_l = self.portfolio.add_strategy(
                name=f"{prefix}_Long",
                symbol=wf_long["symbol"],
                timeframe=timeframe,
                rules=wf_long["rules"],
                metrics=wf_long["oos_metrics"],
                trades=wf_long["oos_trades"],
                params=wf_long["locked_final_params"],
                start_date=wf_long["wfo_start_date"],
                end_date=wf_long["wfo_end_date"],
            )
            e_s = self.portfolio.add_strategy(
                name=f"{prefix}_Short",
                symbol=wf_short["symbol"],
                timeframe=timeframe,
                rules=wf_short["rules"],
                metrics=wf_short["oos_metrics"],
                trades=wf_short["oos_trades"],
                params=wf_short["locked_final_params"],
                start_date=wf_short["wfo_start_date"],
                end_date=wf_short["wfo_end_date"],
            )
            e_c = self.portfolio.add_strategy(
                name=f"{prefix}_Combined_LS",
                symbol=wf_long["symbol"],
                timeframe=timeframe,
                rules=combined_rules,
                metrics=combined_metrics,
                trades=combined_trades,
                params={"long": wf_long["locked_final_params"], "short": wf_short["locked_final_params"]},
                start_date=wf_long["wfo_start_date"],
                end_date=wf_long["wfo_end_date"],
            )
            added_portfolio = {
                "long_strategy": e_l["strategy_name"],
                "short_strategy": e_s["strategy_name"],
                "combined_strategy": e_c["strategy_name"],
            }

        return {
            "status": "success",
            "pillar": 3,
            "mode": "separate_long_short_combined",
            "symbol": wf_long["symbol"],
            "risk_mode": wf_long["risk_mode"],
            "windows_completed": wf_long["windows_completed"],
            "long_oos_metrics": {k: v for k, v in wf_long["oos_metrics"].items() if k not in ("equity_curve", "daily_pnl")},
            "short_oos_metrics": {k: v for k, v in wf_short["oos_metrics"].items() if k not in ("equity_curve", "daily_pnl")},
            "combined_oos_metrics": {k: v for k, v in combined_metrics.items() if k not in ("equity_curve", "daily_pnl")},
            "long_windows": wf_long["windows"],
            "short_windows": wf_short["windows"],
            "portfolio_entries": added_portfolio,
        }

    # --- Pillar 4: Monte Carlo Stress Test (1,000 Sims on WFO OOS Trades Only or Portfolio) ---

    def _tool_run_monte_carlo_analysis(self, args: Dict[str, Any]) -> Dict[str, Any]:
        scope = args.get("scope", "strategy")
        simulations = int(args.get("simulations", self.settings.pillar4_mc_simulations))
        oos_only = bool(args.get("oos_only", True))
        starting_equity = float(args.get("starting_equity", self.settings.principal_account_size))
        confidence_level = float(args.get("confidence_level", 0.95))
        min_median = float(args.get("min_median_ret_dd", self.settings.pillar4_min_median_ret_dd))

        if scope == "portfolio":
            trades = self.portfolio.get_all_trades()
            oos_only = False  # Portfolio combines all saved portfolio strategy trades
        else:
            if not self.last_walkforward:
                return {
                    "status": "error",
                    "error": "Pillar 4 requires Pillar 3 Walk-Forward OOS trades. Run `run_walkforward_analysis` first (or pass scope='portfolio').",
                }
            trades = self.last_walkforward["oos_trades"]

        res = run_monte_carlo(
            trades=trades,
            simulations=simulations,
            starting_equity=starting_equity,
            confidence_level=confidence_level,
            oos_only=oos_only,
            min_median_ret_dd=min_median,
        )
        res["scope"] = scope
        self.last_monte_carlo = res
        return res

    # --- Pillar 5B: One-Shot Blind 6-Month Holdout Backtest ---

    def _tool_run_blind_holdout_backtest(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.holdout_lock.get("reserved"):
            return {
                "status": "error",
                "error": "No 6-month blind holdout window is reserved. Run Pillar 3 (`run_walkforward_analysis` with `reserve_blind_holdout_months=6`) first.",
            }
        if self.holdout_lock.get("consumed"):
            return {
                "status": "error",
                "anti_leakage_block": True,
                "error": "Blind 6-month holdout is strictly ONE-SHOT and has already been consumed for this Walk-Forward run. Re-testing/tuning on the holdout window is prohibited.",
            }

        symbol = self.holdout_lock["symbol"]
        timeframe = self.holdout_lock["timeframe"]
        start_dt = pd.Timestamp(self.holdout_lock["holdout_start_date"])
        end_dt = pd.Timestamp(self.holdout_lock["holdout_end_date"])

        # Load with 60-bar warmup so indicators are valid on day 1 of holdout
        full_df = self.data.load_bars(symbol=symbol, timeframe=timeframe)
        holdout_mask = full_df["Date"] >= start_dt
        if not holdout_mask.any():
            return {"status": "error", "error": "No bars found in reserved blind holdout range."}
        first_idx = int(holdout_mask.idxmax())
        warmup_start = max(0, first_idx - 60)
        slice_df = full_df.iloc[warmup_start:].reset_index(drop=True)

        locked_cfg = deepcopy(self.settings)
        locked_params = self.holdout_lock["locked_params"]
        if locked_params.get("risk_mode") == "currency":
            locked_cfg.stop_loss_pct = None
            locked_cfg.profit_target_pct = None
            locked_cfg.stop_loss_dollars = locked_params.get("stop_loss_dollars")
            locked_cfg.profit_target_dollars = locked_params.get("profit_target_dollars")
        else:
            locked_cfg.stop_loss_dollars = None
            locked_cfg.profit_target_dollars = None
            locked_cfg.stop_loss_pct = locked_params.get("stop_loss_pct")
            locked_cfg.profit_target_pct = locked_params.get("profit_target_pct")

        rules = self.holdout_lock["locked_rules"]
        res = run_bar_close_backtest(
            df=slice_df,
            symbol=symbol,
            long_entry_expr=rules.get("long_entry"),
            short_entry_expr=rules.get("short_entry"),
            long_exit_expr=rules.get("long_exit"),
            short_exit_expr=rules.get("short_exit"),
            settings=locked_cfg,
            custom_signals=self.custom_signals,
            is_oos=True,
        )
        # Filter strictly to trades entered during the unseen holdout period
        blind_trades = [t for t in res["trades"] if pd.Timestamp(t["entry_time"]) >= start_dt]
        from stratgen_skill.engine.backtester import TradeRecord, compute_performance_metrics

        blind_metrics = compute_performance_metrics(
            trades=[TradeRecord(**t) for t in blind_trades],
            principal_account_size=locked_cfg.principal_account_size,
            min_ret_dd=0.0,  # Pillar 5B graduation check: profitable on blind 6-month holdout
            max_dd_pct_of_principal=locked_cfg.max_dd_pct_of_principal,
        )
        profitable = blind_metrics["net_profit"] > 0 and blind_metrics["max_drawdown_pct"] <= locked_cfg.max_dd_pct_of_principal
        self.holdout_lock["consumed"] = True

        return {
            "status": "success",
            "pillar": "5B_Blind_Holdout",
            "one_shot_consumed": True,
            "symbol": symbol,
            "holdout_start_date": start_dt.strftime("%Y-%m-%d"),
            "holdout_end_date": end_dt.strftime("%Y-%m-%d"),
            "locked_params": locked_params,
            "blind_metrics": {k: v for k, v in blind_metrics.items() if k not in ("equity_curve", "daily_pnl")},
            "graduated_to_live": profitable,
            "verdict": (
                "GRADUATED TO LIVE: Blind 6-month one-shot holdout is profitable within drawdown limits. Ready for code export."
                if profitable
                else "HOLD / REJECT: Blind 6-month one-shot holdout was not profitable or exceeded max drawdown."
            ),
        }

    # --- Full 12-Feature Portfolio Lab (StratGenV3 Desktop Parity) ---

    def _tool_get_portfolio_summary(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.portfolio.get_summary(principal_account_size=self.settings.principal_account_size)

    def _tool_manage_portfolio(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args["action"]
        if action == "summary":
            return self.portfolio.get_summary(self.settings.principal_account_size)
        if action == "add":
            source = self.last_walkforward or self.last_backtest
            if not source:
                return {"status": "error", "error": "No completed backtest or walk-forward run to add to portfolio."}
            metrics = source.get("oos_metrics") or source.get("metrics")
            trades = source.get("oos_trades") or source.get("trades", [])
            name = args.get("strategy_name") or f"{source['symbol']}_Strat_{len(self.portfolio.strategies) + 1}"
            entry = self.portfolio.add_strategy(
                name=name,
                symbol=source["symbol"],
                timeframe=source.get("timeframe", self.settings.active_timeframe),
                rules=source.get("rules", {}),
                metrics=metrics,
                trades=trades,
                params=source.get("locked_final_params") or source.get("params", {}),
                start_date=source.get("wfo_start_date") or source.get("start_date", ""),
                end_date=source.get("wfo_end_date") or source.get("end_date", ""),
                added_on=args.get("added_on"),
            )
            return {"status": "success", "added": entry["strategy_name"], "id": entry["id"], "side": entry["side"]}
        if action == "remove":
            return self.portfolio.remove_strategy(args.get("strategy_id") or args.get("strategy_name", ""))
        if action == "rename":
            return self.portfolio.rename_strategy(
                identifier=args.get("strategy_id") or args.get("strategy_name", ""),
                new_name=args["new_name"],
            )
        if action == "clear":
            return self.portfolio.clear()
        if action == "save":
            return self.portfolio.save(args.get("portfolio_file"))
        if action == "load":
            return self.portfolio.load(args.get("portfolio_file"))
        return {"status": "error", "error": f"Unsupported manage_portfolio action: {action}"}

    def _tool_build_strategy_portfolio(self, args: Dict[str, Any]) -> Dict[str, Any]:
        symbols = args.get("symbols", ["ES", "NQ"])
        long_expr = args.get("long_entry_expression", "ZSCORE(20) < -1.5")
        long_exit = args.get("long_exit_expression", "ZSCORE(20) >= 0.0")
        added = []
        for sym in symbols:
            self._tool_run_walkforward_analysis(
                {
                    "symbol": sym,
                    "timeframe": args.get("timeframe", "Daily"),
                    "long_entry_expression": long_expr,
                    "long_exit_expression": long_exit,
                    "windows": args.get("windows", 4),
                    "reserve_blind_holdout_months": args.get("reserve_blind_holdout_months", 6),
                }
            )
            if args.get("add_to_portfolio", True):
                res = self._tool_manage_portfolio({"action": "add", "strategy_name": f"{sym}_WFO_Portfolio"})
                added.append(res)
        return {"status": "success", "added_strategies": added, "portfolio": self.portfolio.get_summary(self.settings.principal_account_size)}

    def _tool_check_portfolio_incubation(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.portfolio.check_incubation(
            data_registry=self.data,
            settings=self.settings,
            as_of_date=args.get("as_of_date"),
        )

    def _tool_get_portfolio_equity_curve(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.portfolio.get_equity_curve(
            principal_account_size=float(args.get("starting_equity", self.settings.principal_account_size)),
            export_html=bool(args.get("export_html", True)),
        )

    def _tool_run_correlation_analysis(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.portfolio.run_correlation(
            strategy_names=args.get("strategy_names"),
            metric=args.get("metric", "DailyPnL"),
        )

    def _tool_combine_portfolio_long_short(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.portfolio.combine_long_short(
            long_identifier=args["long_strategy"],
            short_identifier=args["short_strategy"],
            combined_name=args.get("combined_name"),
            principal_account_size=self.settings.principal_account_size,
        )

    def _tool_get_parameter_heatmap(self, args: Dict[str, Any]) -> Dict[str, Any]:
        target_name = args.get("strategy_name")
        if target_name:
            strat = self.portfolio.find_strategy(target_name)
            if not strat:
                return {"status": "error", "error": f"Strategy '{target_name}' not found in portfolio."}
            symbol = strat["symbol"]
            rules = strat["rules"]
            tf = strat.get("timeframe", "Daily")
        else:
            source = self.last_walkforward or self.last_backtest
            if not source:
                return {"status": "error", "error": "No active strategy available for parameter heatmap."}
            symbol = source["symbol"]
            rules = source["rules"]
            tf = source.get("timeframe", "Daily")

        df = self.data.load_bars(symbol=symbol, timeframe=tf)
        return compute_parameter_heatmap(
            df=df,
            symbol=symbol,
            rules=rules,
            settings=self.settings,
            param_x=args.get("parameter_x", "stop_loss_pct"),
            param_y=args.get("parameter_y", "profit_target_pct"),
            x_values=args.get("x_values"),
            y_values=args.get("y_values"),
            metric=args.get("metric", "Ret/DD"),
        )

    def _tool_export_trades(self, args: Dict[str, Any]) -> Dict[str, Any]:
        fmt = args.get("format", "csv").lower()
        target_name = args.get("strategy_name")
        if target_name:
            strat = self.portfolio.find_strategy(target_name)
            trades = strat.get("trades", []) if strat else []
        elif self.last_walkforward:
            trades = self.last_walkforward["oos_trades"]
        elif self.last_backtest:
            trades = self.last_backtest["trades"]
        else:
            trades = self.portfolio.get_all_trades()

        if not trades:
            return {"status": "error", "error": "No trades available to export."}

        out_dir = self.workspace_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = Path(args["destination_path"]) if args.get("destination_path") else (out_dir / f"stratgen_trades.{fmt}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "json":
            dest.write_text(json.dumps(trades, indent=2), encoding="utf-8")
        else:
            with dest.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(trades[0].keys()))
                writer.writeheader()
                writer.writerows(trades)
        return {"status": "success", "format": fmt, "trades_exported": len(trades), "path": str(dest)}

    # --- Multi-Platform Code Export ---

    def _resolve_export_context(self, args: Dict[str, Any]):
        name = args.get("strategy_name")
        mode = args.get("mode", "auto")
        wfo_windows = args.get("wfo_windows")
        wfo_windows_long = args.get("wfo_windows_long")
        wfo_windows_short = args.get("wfo_windows_short")
        if wfo_windows is None and self.last_walkforward and mode in ("auto", "walkforward"):
            wfo_windows = self.last_walkforward.get("windows")
            wfo_windows_long = self.last_walkforward.get("long_windows") or wfo_windows
            wfo_windows_short = self.last_walkforward.get("short_windows") or wfo_windows
        resolved_mode = "walkforward" if (mode == "walkforward" or (mode == "auto" and wfo_windows)) else "backtest"
        if resolved_mode == "backtest":
            wfo_windows = None
            wfo_windows_long = None
            wfo_windows_short = None

        if name:
            strat = self.portfolio.find_strategy(name)
            if strat:
                return (
                    strat["strategy_name"],
                    strat["symbol"],
                    strat.get("timeframe", self.settings.active_timeframe),
                    strat["rules"],
                    resolved_mode,
                    wfo_windows,
                    wfo_windows_long,
                    wfo_windows_short,
                )
        source = self.last_walkforward or self.last_backtest
        if source:
            return (
                name,
                args.get("symbol", source["symbol"]),
                source.get("timeframe", self.settings.active_timeframe),
                source["rules"],
                resolved_mode,
                wfo_windows,
                wfo_windows_long,
                wfo_windows_short,
            )
        return (
            name,
            args.get("symbol", self.settings.active_symbol),
            args.get("timeframe", self.settings.active_timeframe),
            {
                "long_entry": args.get("long_entry_expression"),
                "short_entry": args.get("short_entry_expression"),
                "long_exit": args.get("long_exit_expression"),
                "short_exit": args.get("short_exit_expression"),
            },
            resolved_mode,
            wfo_windows,
            wfo_windows_long,
            wfo_windows_short,
        )

    def _tool_generate_ninjatrader_code(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name, sym, tf, rules, mode, wf_win, wf_l, wf_s = self._resolve_export_context(args)
        return generate_ninjatrader8_code(
            name,
            sym,
            rules,
            self.settings,
            mode=mode,
            wfo_windows=wf_win,
            wfo_windows_long=wf_l,
            wfo_windows_short=wf_s,
            timeframe=tf,
        )

    def _tool_generate_tradestation_code(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name, sym, tf, rules, mode, wf_win, _, _ = self._resolve_export_context(args)
        return generate_tradestation_code(name, sym, rules, self.settings, mode=mode, wfo_windows=wf_win, timeframe=tf)

    def _tool_generate_multicharts_code(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name, sym, tf, rules, mode, wf_win, _, _ = self._resolve_export_context(args)
        return generate_multicharts_code(name, sym, rules, self.settings, mode=mode, wfo_windows=wf_win, timeframe=tf)

    def _tool_generate_python_code(self, args: Dict[str, Any]) -> Dict[str, Any]:
        name, sym, tf, rules, mode, wf_win, _, _ = self._resolve_export_context(args)
        return generate_python_code(name, sym, rules, self.settings, mode=mode, wfo_windows=wf_win, timeframe=tf)

    # --- Interactive Animated HTML Charts (Apache ECharts 5 + TradingView Lightweight Charts v4) ---

    def _resolve_chart_source(self, source_pref: str = "auto"):
        pref = (source_pref or "auto").lower()
        if pref == "walkforward":
            src = self.last_walkforward
        elif pref == "backtest":
            src = self.last_backtest
        else:
            src = self.last_walkforward or self.last_backtest
        if not src:
            return None, None, None, None
        is_wfo = "oos_trades" in src
        trades = src["oos_trades"] if is_wfo else src.get("trades", [])
        metrics = src["oos_metrics"] if is_wfo else src.get("metrics", {})
        return src, trades, metrics, is_wfo

    def _tool_generate_equity_chart(self, args: Dict[str, Any]) -> Dict[str, Any]:
        src, trades, metrics, is_wfo = self._resolve_chart_source(args.get("source", "auto"))
        if not src or not trades:
            return {"status": "error", "error": "No backtest or walk-forward trades available to chart."}
        symbol = src["symbol"]
        tf = src.get("timeframe", self.settings.active_timeframe)
        df = self.data.load_bars(symbol=symbol, timeframe=tf)
        title = args.get("title") or ("Walk-Forward Equity" if is_wfo else f"{symbol} Backtest Equity")
        html_str = build_equity_vs_buyhold_html(
            df=df,
            trades=trades,
            metrics=metrics,
            symbol=symbol,
            title=title,
            starting_equity=self.settings.principal_account_size,
            contracts=self.settings.contracts,
        )
        fname = args.get("filename") or f"{symbol.lower()}_{'wfo' if is_wfo else 'bt'}_equity.html"
        out_path = save_chart_html(self.workspace_dir, fname, html_str, destination_path=args.get("destination_path"))
        if args.get("open_in_browser", False):
            webbrowser.open(out_path.as_uri())
        resp: Dict[str, Any] = {
            "status": "success",
            "chart_type": "equity_vs_buyhold",
            "library": "Zero-CDN HTML5 Canvas (CSP-safe)",
            "zero_cdn": True,
            "symbol": symbol,
            "path": str(out_path),
            "inline_preview_hint": (
                "Zero-CDN CSP-safe HTML ready for inline chat preview: copy into the conversation artifact "
                "directory with UserFacing=true and embed via <agent-embed src=\"file:///...\"></agent-embed>."
            ),
            "metrics_displayed": {
                "net_profit": metrics.get("net_profit"),
                "max_drawdown": metrics.get("max_drawdown"),
                "ret_dd": metrics.get("ret_dd"),
                "sharpe": metrics.get("sharpe"),
            },
        }
        if args.get("include_html", False):
            resp["html"] = html_str
        return resp

    def _tool_generate_trades_chart(self, args: Dict[str, Any]) -> Dict[str, Any]:
        src, trades, _, is_wfo = self._resolve_chart_source(args.get("source", "auto"))
        if not src or not trades:
            return {"status": "error", "error": "No backtest or walk-forward trades available to plot on OHLCV."}
        symbol = src["symbol"]
        tf = src.get("timeframe", self.settings.active_timeframe)
        df = self.data.load_bars(symbol=symbol, timeframe=tf)
        title = args.get("title") or (f"{symbol} Walk-Forward Trades" if is_wfo else f"{symbol} Backtest Trades")
        html_str = build_ohlcv_trades_html(df=df, trades=trades, symbol=symbol, title=title)
        fname = args.get("filename") or f"{symbol.lower()}_{'wfo' if is_wfo else 'bt'}_trades.html"
        out_path = save_chart_html(self.workspace_dir, fname, html_str, destination_path=args.get("destination_path"))
        if args.get("open_in_browser", False):
            webbrowser.open(out_path.as_uri())
        resp: Dict[str, Any] = {
            "status": "success",
            "chart_type": "ohlcv_visual_trades",
            "library": "Zero-CDN HTML5 Canvas (CSP-safe)",
            "zero_cdn": True,
            "symbol": symbol,
            "trades_plotted": len(trades),
            "path": str(out_path),
            "inline_preview_hint": (
                "Zero-CDN CSP-safe HTML ready for inline chat preview: copy into the conversation artifact "
                "directory with UserFacing=true and embed via <agent-embed src=\"file:///...\"></agent-embed>."
            ),
        }
        if args.get("include_html", False):
            resp["html"] = html_str
        return resp

    def _tool_generate_monte_carlo_chart(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.last_monte_carlo or self.last_monte_carlo.get("status") != "success":
            return {"status": "error", "error": "No Monte Carlo result available. Run run_monte_carlo_analysis first."}
        title = args.get("title") or "Monte Carlo Simulation (OOS)"
        html_str = build_monte_carlo_html(mc_result=self.last_monte_carlo, title=title)
        fname = args.get("filename") or "monte_carlo_oos.html"
        out_path = save_chart_html(self.workspace_dir, fname, html_str, destination_path=args.get("destination_path"))
        if args.get("open_in_browser", False):
            webbrowser.open(out_path.as_uri())
        resp: Dict[str, Any] = {
            "status": "success",
            "chart_type": "monte_carlo_fan",
            "library": "Zero-CDN HTML5 Canvas (CSP-safe)",
            "zero_cdn": True,
            "simulations": self.last_monte_carlo.get("simulations"),
            "median_net_profit": self.last_monte_carlo.get("median_net_profit"),
            "median_max_drawdown": self.last_monte_carlo.get("median_max_drawdown"),
            "median_ret_dd": self.last_monte_carlo.get("median_ret_dd"),
            "path": str(out_path),
            "inline_preview_hint": (
                "Zero-CDN CSP-safe HTML ready for inline chat preview: copy into the conversation artifact "
                "directory with UserFacing=true and embed via <agent-embed src=\"file:///...\"></agent-embed>."
            ),
        }
        if args.get("include_html", False):
            resp["html"] = html_str
        return resp

    # --- Cloud Pro Persistence Tools (Graceful Upgrade Prompt in Free Mode) ---

    def _tool_cloud_workspace(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "upgrade_required",
            "mode": "local_free",
            "message": (
                "Persistent multi-portfolio cloud storage & the Tensor v2 C# SIMD engine are part of StratGen Cloud Pro. "
                "Local Free mode stores your active portfolio in `.stratgen_workspace/portfolios/`. "
                "Upgrade and run `stratgen-skill login --api-key YOUR_KEY` to save unlimited portfolios, backtests, "
                "walk-forwards, Monte Carlos, and correlations in the cloud."
            ),
            "upgrade_url": "https://stratgen.ai/cloud-pro",
        }
