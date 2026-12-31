"""Zero-dependency MCP JSON-RPC 2.0 Server (stdio + Streamable HTTP) with Dynamic Tool Profiles."""

from __future__ import annotations

import importlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Any, List, Optional

from stratgen_skill import __author__, __version__
from stratgen_skill.engine.data import FREE_DATA_SOURCES_GUIDE
from stratgen_skill.engine.indicators import SIGNAL_CATALOG
from stratgen_skill.router import StratGenRouter

__all__ = [
    "TOOL_SPECS",
    "get_tools_for_profile",
    "StratGenMcpServer",
    "main",
]


# Tool registry tagged by dynamic profile so LLMs only load needed schemas
TOOL_SPECS: List[Dict[str, Any]] = [
    # --- Discovery Profile (Pillars 1 & 2) ---
    {
        "profile": "discovery",
        "name": "get_available_signals",
        "description": "Pillar 1: List native StratGen technical indicators and any installed custom signals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": [
                        "All",
                        "MovingAverage",
                        "BandsAndChannels",
                        "Oscillators",
                        "MeanReversionAndVolatility",
                        "VolumeAndFlow",
                        "RegressionAndForecast",
                        "PriceActionAndPatterns",
                        "CandlestickAndChartPatterns",
                        "ElliottWaveAndStructure",
                        "CalendarAndMacro",
                    ],
                }
            },
        },
    },
    {
        "profile": "discovery",
        "name": "get_imported_data_symbols",
        "description": "Pillar 1: List imported CSV datasets and built-in synthetic sample symbols with date ranges.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "discovery",
        "name": "import_csv_data",
        "description": "Pillar 1: Import a local OHLCV CSV file into the StratGen workspace with optional instrument spec overrides (point_value, tick_size, initial_margin, security_type).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "csv_path": {"type": "string"},
                "symbol": {"type": "string"},
                "timeframe": {"type": "string", "default": "Daily"},
                "point_value": {"type": "number", "description": "Optional point value multiplier override (e.g. 50 for ES, 20 for NQ, 125000 for 6E)."},
                "tick_size": {"type": "number", "description": "Optional minimum price increment override (e.g. 0.25 for ES, 0.0001 for 6B)."},
                "initial_margin": {"type": "number", "description": "Optional initial margin requirement in dollars."},
                "init_margin": {"type": "number", "description": "Alias for initial_margin."},
                "security_type": {"type": "string", "enum": ["Future", "Futures", "Stock", "Equities", "Crypto", "Forex", "Custom"], "description": "Optional asset class / security type."},
                "asset_class": {"type": "string", "description": "Alias for security_type."},
            },
            "required": ["csv_path", "symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_yahoo_data",
        "description": "Pillar 1 (Free Data): Fetch real historical Daily or 1h OHLCV bars from Yahoo Finance (auto-maps NQ->NQ=F, ES->ES=F, CL->CL=F, GC->GC=F, BTCUSD->BTC-USD, or any ticker like SPY, QQQ, AAPL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "timeframe": {"type": "string", "enum": ["Daily", "1h"], "default": "Daily"},
                "start_date": {"type": "string", "default": "2015-01-01"},
                "end_date": {"type": "string"},
                "yahoo_ticker": {"type": "string"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_stooq_data",
        "description": "Pillar 1 (Free Data): Fetch free multi-decade Daily OHLCV bars from Stooq.com (e.g., SPY, QQQ, ^spx, ^ndx, xauusd) with zero API key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "stooq_ticker": {"type": "string"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_binance_crypto_data",
        "description": "Pillar 1 (Free Data): Fetch real historical Crypto OHLCV bars (1m, 5m, 15m, 30m, 1h, 4h, Daily) from Binance public Vision API with zero API key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "default": "BTCUSD"},
                "binance_pair": {"type": "string"},
                "timeframe": {"type": "string", "enum": ["1m", "5m", "15m", "30m", "1h", "4h", "Daily"], "default": "Daily"},
                "limit": {"type": "integer", "default": 1000},
            },
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_alpaca_data",
        "description": "Pillar 1 (BYO Free Key): Fetch real 1m/5m/15m/1h/Daily Nasdaq & NYSE stock/ETF bars back to 2016 using user's free Alpaca paper API key (APCA_API_KEY_ID & APCA_API_SECRET_KEY).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "timeframe": {"type": "string", "enum": ["1m", "5m", "15m", "30m", "1h", "Daily"], "default": "1m"},
                "start_date": {"type": "string", "default": "2024-01-01"},
                "end_date": {"type": "string"},
                "feed": {"type": "string", "enum": ["iex", "sip"], "default": "iex"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_databento_data",
        "description": "Pillar 1 (BYO Key / $125 Free Credit): Fetch institutional 1m/1h/Daily continuous CME futures (NQ.c.0, ES.c.0, CL.c.0, GC.c.0 on GLBX.MDP3) using user's own DATABENTO_API_KEY.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "default": "NQ"},
                "timeframe": {"type": "string", "enum": ["1m", "1h", "Daily"], "default": "1m"},
                "start_date": {"type": "string", "default": "2024-01-01"},
                "end_date": {"type": "string"},
                "dataset": {"type": "string", "default": "GLBX.MDP3"},
                "databento_symbol": {"type": "string"},
                "stype_in": {"type": "string", "default": "continuous"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "fetch_lse_data",
        "description": "Pillar 1 (BYO Free Key / 50 GB/mo): Fetch historical OHLCV bars for Stocks (US/UK/CA/EU), FX, Crypto, Commodities, Futures, Indices & ETFs via London Strategic Edge (LSE Data 3.0) using LSE_API_KEY.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Local symbol name (e.g. AAPL, SPY, EUR_USD, BTCUSDT, GC)."},
                "timeframe": {
                    "type": "string",
                    "enum": ["1s", "5s", "15s", "30s", "1m", "3m", "5m", "15m", "30m", "1h", "4h", "Daily", "1w", "1mo"],
                    "default": "Daily",
                },
                "start_date": {"type": "string", "default": "2020-01-01"},
                "end_date": {"type": "string"},
                "market": {
                    "type": "string",
                    "enum": [
                        "us_stocks",
                        "uk_stocks",
                        "ca_stocks",
                        "eu_stocks",
                        "forex",
                        "crypto",
                        "futures",
                        "indices",
                        "commodities",
                        "us_options",
                        "cme",
                        "nasdaq",
                    ],
                    "description": "Optional LSE market code; auto-resolved from the LSE catalogue when omitted.",
                },
                "lse_symbol": {"type": "string", "description": "Optional remote LSE catalogue symbol spelling (e.g. EUR_USD, BTCUSDT, HIK.L)."},
                "adjusted": {"type": "boolean", "default": True, "description": "Whether to return split/dividend-adjusted candles."},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "get_stratgen_settings",
        "description": "Inspect active Global Execution Rules (2 ticks slippage, $4 RT commission, exit on bar close) and 5-Pillar thresholds.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "discovery",
        "name": "check_for_updates",
        "description": "Check GitHub (Jake0303/stratgen-skill) for a newer version of the StratGen skill and MCP server.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "force": {
                    "type": "boolean",
                    "default": True,
                    "description": "Bypass the 12-hour local cache and check GitHub immediately.",
                }
            },
        },
    },
    {
        "profile": "discovery",
        "name": "update_stratgen_settings",
        "description": "Update Global Execution Rules (slippage_ticks, round_trip_commission, exit_on_bar_close), account principal, risk params, or custom Pillar gates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slippage_ticks": {"type": "number"},
                "round_trip_commission": {"type": "number"},
                "exit_on_bar_close": {"type": "boolean"},
                "exit_on_session_close": {"type": "boolean"},
                "session_close_time": {"type": "string", "description": "Intraday flatten time HH:MM (e.g. '15:30')."},
                "time_zone": {"type": "string", "description": "Session timezone (e.g. 'America/New_York')."},
                "principal_account_size": {"type": "number"},
                "contracts": {"type": "integer"},
                "position_sizing_mode": {"type": "string", "enum": ["Fixed Size", "Fixed Dollar Risk", "Percent Equity Risk", "Fixed Notional"]},
                "fixed_dollar_risk": {"type": "number"},
                "percent_equity_risk": {"type": "number"},
                "fixed_notional": {"type": "number"},
                "position_entry_mode": {"type": "string", "enum": ["Single Entry", "Pyramiding"]},
                "max_pyramid_entries": {"type": "integer"},
                "pyramiding_exit_mode": {"type": "string"},
                "stop_loss_pct": {"type": "number"},
                "profit_target_pct": {"type": "number"},
                "stop_loss_dollars": {"type": "number"},
                "profit_target_dollars": {"type": "number"},
                "trailing_stop_pct": {"type": "number"},
                "trailing_stop_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
                "monthly_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "daily_stop_loss_dollars": {"type": "number"},
                "weekly_profit_target_dollars": {"type": "number"},
                "weekly_stop_loss_dollars": {"type": "number"},
                "periodic_profit_target_pct": {"type": "number"},
                "periodic_stop_loss_pct": {"type": "number"},
                "periodic_risk_period": {"type": "string", "enum": ["Daily", "Weekly", "Monthly"]},
                "goal_metric": {"type": "string", "enum": ["RetDD", "Sharpe", "Sortino", "NetProfitDollar", "NetProfitPercent", "Cagr", "WinRate", "LossRate", "ProfitFactor", "DrawdownDollar", "DrawdownPercent", "Expectancy", "Calmar", "TotalFees"]},
                "goal_value": {"type": "number"},
                "min_ret_dd": {"type": "number"},
                "max_dd_pct_of_principal": {"type": "number"},
                "max_dd_dollars": {"type": "number"},
                "num_entry_rules": {"type": "integer"},
                "num_exit_rules": {"type": "integer"},
                "optimization_ceiling_limit": {"type": "integer"},
                "min_trades": {"type": "integer"},
                "oos_percent": {"type": "integer"},
                "wf_in_sample_days": {"type": "integer"},
                "wf_out_sample_days": {"type": "integer"},
                "wf_start_date": {"type": "string"},
                "wf_end_date": {"type": "string"},
                "wf_execution_mode": {"type": "string", "enum": ["Isolated", "Continuous"]},
                "backtest_diverse_entries_only": {"type": "boolean"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "active_symbol": {"type": "string"},
                "active_timeframe": {"type": "string"},
                "selected_side": {"type": "string", "enum": ["Both", "Long", "Short"]},
                "strategy_name": {"type": "string"},
                "point_value": {"type": "number", "description": "Override point value multiplier for active_symbol (or instrument_symbol)."},
                "tick_size": {"type": "number", "description": "Override tick size for active_symbol (or instrument_symbol)."},
                "initial_margin": {"type": "number", "description": "Override initial margin ($) for active_symbol (or instrument_symbol)."},
                "security_type": {"type": "string", "enum": ["Future", "Futures", "Stock", "Equities", "Crypto", "Forex", "Custom"]},
                "instrument_symbol": {"type": "string", "description": "Optional target symbol for inline point_value/tick_size/initial_margin overrides."},
                "instrument_specs": {
                    "type": "object",
                    "description": "Batch map of symbol -> {point_value, tick_size, initial_margin, asset_class} overrides.",
                },
                "incubation_period_months": {"type": "integer"},
                "ninja_strategies_path": {"type": "string"},
                "debug_mode": {"type": "boolean"},
            },
        },
    },
    {
        "profile": "discovery",
        "name": "set_active_signals",
        "description": "Pillar 1: Activate specific entry and exit signal families.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entry_signals": {"type": "array", "items": {"type": "string"}},
                "exit_signals": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["entry_signals"],
        },
    },
    {
        "profile": "discovery",
        "name": "compile_strategy_rules",
        "description": "Pillar 1: Safely validate and compile entry/exit rule expressions (supports Python & C# operators).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "long_entry_expression": {"type": "string"},
                "short_entry_expression": {"type": "string"},
                "long_exit_expression": {"type": "string"},
                "short_exit_expression": {"type": "string"},
            },
        },
    },
    {
        "profile": "discovery",
        "name": "register_custom_signal",
        "description": "Pillar 1: Register a reusable named custom signal expression.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "expression": {"type": "string"}},
            "required": ["name", "expression"],
        },
    },
    {
        "profile": "discovery",
        "name": "remove_custom_signal",
        "description": "Remove a registered custom signal.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "profile": "discovery",
        "name": "get_installed_custom_signals",
        "description": "List all registered custom signals.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "discovery",
        "name": "run_backtest",
        "description": "Pillar 2: Run short-window (1-2 yr) bar-close backtest enforcing Global Defaults (2 ticks slippage, $4 RT commission, exit on bar close) and evaluating Ret/DD > 2 & Max DD <= 10%.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "timeframe": {"type": "string"},
                "years": {"type": "number", "default": 2.0},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "long_entry_expression": {"type": "string"},
                "short_entry_expression": {"type": "string"},
                "long_exit_expression": {"type": "string"},
                "short_exit_expression": {"type": "string"},
                "auto_mirror_short": {"type": "boolean", "default": False},
                "stop_loss_pct": {"type": "number"},
                "profit_target_pct": {"type": "number"},
                "stop_loss_dollars": {"type": "number"},
                "profit_target_dollars": {"type": "number"},
                "trailing_stop_pct": {"type": "number"},
                "trailing_stop_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
                "monthly_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "daily_stop_loss_dollars": {"type": "number"},
                "weekly_profit_target_dollars": {"type": "number"},
                "weekly_stop_loss_dollars": {"type": "number"},
                "periodic_profit_target_pct": {"type": "number"},
                "periodic_stop_loss_pct": {"type": "number"},
                "periodic_risk_period": {"type": "string", "enum": ["Daily", "Weekly", "Monthly"]},
                "position_sizing_mode": {"type": "string", "enum": ["Fixed Size", "Fixed Dollar Risk", "Percent Equity Risk", "Fixed Notional"]},
                "fixed_dollar_risk": {"type": "number"},
                "percent_equity_risk": {"type": "number"},
                "fixed_notional": {"type": "number"},
                "position_entry_mode": {"type": "string", "enum": ["Single Entry", "Pyramiding"]},
                "max_pyramid_entries": {"type": "integer"},
                "exit_on_session_close": {"type": "boolean"},
                "session_close_time": {"type": "string"},
                "min_ret_dd": {"type": "number"},
                "max_dd_pct": {"type": "number"},
                "max_dd_dollars": {"type": "number"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "discovery",
        "name": "discover_strategies",
        "description": "Pillar 2 (StratGenV3 Desktop Strategy Discovery Parity): Generate multi-rule candidate strategies from selected entry signals + price source (e.g., Low/Close), sweep $ or % Stop Loss / Profit Target grids with optional intraday session-close flattening (e.g. 15:30), enforce Ret/DD and $ Max DD gates, and rank Top-N strategies for continuous Walk-Forward.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Instrument symbol (e.g. 'CL', 'NQ') OR StratGenV3 sector alias (e.g. 'Energy' -> ['CL','NG','BZ','HO','RB'], 'Metals', 'Indices').",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit list of symbols to scan together (e.g. ['CL', 'NG', 'BZ', 'HO', 'RB']).",
                },
                "timeframe": {"type": "string", "default": "1m"},
                "direction": {"type": "string", "enum": ["Both", "Long", "Short"], "default": "Both"},
                "entry_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Allowed entry signal families (e.g. ['ChoppinessIndex', 'VWAP', 'RSI', 'VROC']).",
                },
                "exit_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional indicator exit signals (omit or [] for no indicator exits).",
                },
                "price_source": {
                    "type": "string",
                    "enum": ["Close", "Low", "High", "Open", "Typical", "Median", "Weighted"],
                    "default": "Close",
                },
                "entry_rule_count": {"type": "integer", "default": 2},
                "exit_rule_count": {"type": "integer", "default": 1},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "sl_dollars_min": {"type": "number"},
                "sl_dollars_max": {"type": "number"},
                "sl_dollars_step": {"type": "number"},
                "pt_dollars_min": {"type": "number"},
                "pt_dollars_max": {"type": "number"},
                "pt_dollars_step": {"type": "number"},
                "sl_grid": {"type": "array", "items": {"type": "number"}},
                "pt_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_min": {"type": "number"},
                "monthly_sl_dollars_max": {"type": "number"},
                "monthly_sl_dollars_step": {"type": "number"},
                "monthly_pt_dollars_min": {"type": "number"},
                "monthly_pt_dollars_max": {"type": "number"},
                "monthly_pt_dollars_step": {"type": "number"},
                "disable_regular_sl": {"type": "boolean", "default": False},
                "disable_regular_pt": {"type": "boolean", "default": False},
                "exit_on_session_close": {"type": "boolean", "default": False},
                "session_close_time": {"type": "string", "default": "15:30"},
                "trailing_stop_pct": {"type": "number"},
                "trailing_stop_dollars": {"type": "number"},
                "trailing_stop_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "trailing_stop_pct_grid": {"type": "array", "items": {"type": "number"}},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_grid": {"type": "array", "items": {"type": "integer"}},
                "max_hold_bars_in_profit": {"type": "integer"},
                "max_hold_bars_in_profit_grid": {"type": "array", "items": {"type": "integer"}},
                "monthly_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "daily_stop_loss_dollars": {"type": "number"},
                "weekly_profit_target_dollars": {"type": "number"},
                "weekly_stop_loss_dollars": {"type": "number"},
                "periodic_profit_target_pct": {"type": "number"},
                "periodic_stop_loss_pct": {"type": "number"},
                "periodic_risk_period": {"type": "string", "enum": ["Daily", "Weekly", "Monthly"]},
                "position_sizing_mode": {"type": "string", "enum": ["Fixed Size", "Fixed Dollar Risk", "Percent Equity Risk", "Fixed Notional"]},
                "fixed_dollar_risk": {"type": "number"},
                "percent_equity_risk": {"type": "number"},
                "fixed_notional": {"type": "number"},
                "position_entry_mode": {"type": "string", "enum": ["Single Entry", "Pyramiding"]},
                "max_pyramid_entries": {"type": "integer"},
                "goal_metric": {"type": "string"},
                "goal_value": {"type": "number"},
                "min_ret_dd": {"type": "number", "default": 2.0},
                "max_dd_dollars": {"type": "number"},
                "max_dd_pct": {"type": "number"},
                "top_n": {"type": "integer", "default": 10},
                "max_rule_combinations": {"type": "integer", "default": 40},
                "min_trades": {"type": "integer", "default": 5},
            },
            "required": ["symbol", "entry_signals"],
        },
    },
    {
        "profile": "discovery",
        "name": "evaluate_backtest_results",
        "description": "Pillar 2: Check whether the latest backtest passed Pillar 2 gates.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "discovery",
        "name": "get_strategy_metrics",
        "description": "Retrieve summary performance metrics from the latest backtest or walk-forward run.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    # --- Validation Profile (Pillars 3, 4 & 5B) ---
    {
        "profile": "validation",
        "name": "run_walkforward_analysis",
        "description": "Pillar 3: Run 6-8 year rolling Walk-Forward Analysis (excludes final 6 months by default for Pillar 5B blind holdout).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "timeframe": {"type": "string"},
                "years": {"type": "number", "default": 7.0},
                "start_date": {"type": "string"},
                "is_days": {"type": "integer"},
                "oos_days": {"type": "integer"},
                "windows": {"type": "integer", "default": 6},
                "in_sample_ratio": {"type": "number", "default": 0.70},
                "auto_mirror_short": {"type": "boolean", "default": False},
                "reserve_blind_holdout_months": {"type": "integer", "default": 6},
                "long_entry_expression": {"type": "string"},
                "short_entry_expression": {"type": "string"},
                "long_exit_expression": {"type": "string"},
                "short_exit_expression": {"type": "string"},
                "sl_grid": {"type": "array", "items": {"type": "number"}},
                "pt_grid": {"type": "array", "items": {"type": "number"}},
                "sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "disable_regular_sl": {"type": "boolean", "default": False},
                "disable_regular_pt": {"type": "boolean", "default": False},
                "p1_grid": {"type": "array", "items": {"type": "number"}},
                "p2_grid": {"type": "array", "items": {"type": "number"}},
                "exit_on_session_close": {"type": "boolean"},
                "session_close_time": {"type": "string"},
                "min_ret_dd": {"type": "number"},
                "max_dd_pct": {"type": "number"},
                "max_dd_dollars": {"type": "number"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "validation",
        "name": "run_top_n_walkforward",
        "description": "Pillar 3 (StratGenV3 Desktop Top-N Continuous WFO Parity): Run continuous rolling Walk-Forward Analysis (e.g. 2013-01-01 to today, 1095d IS / 365d OOS) across the top-N strategies from discover_strategies, rank by stitched OOS Ret/DD & Max DD, and optionally auto-generate NinjaTrader 8 code if the winning WFO passes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Instrument symbol (e.g. 'CL', 'NQ') OR StratGenV3 sector alias (e.g. 'Energy' -> ['CL','NG','BZ','HO','RB'], 'Metals', 'Indices').",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit list of symbols to scan together (e.g. ['CL', 'NG', 'BZ', 'HO', 'RB']).",
                },
                "timeframe": {"type": "string", "default": "1m"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "is_days": {"type": "integer", "default": 1095},
                "oos_days": {"type": "integer", "default": 365},
                "windows": {"type": "integer", "default": 6},
                "reserve_blind_holdout_months": {"type": "integer", "default": 0},
                "top_n": {"type": "integer", "default": 10},
                "sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "sl_dollars_min": {"type": "number"},
                "sl_dollars_max": {"type": "number"},
                "sl_dollars_step": {"type": "number"},
                "pt_dollars_min": {"type": "number"},
                "pt_dollars_max": {"type": "number"},
                "pt_dollars_step": {"type": "number"},
                "sl_grid": {"type": "array", "items": {"type": "number"}},
                "pt_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_min": {"type": "number"},
                "monthly_sl_dollars_max": {"type": "number"},
                "monthly_sl_dollars_step": {"type": "number"},
                "monthly_pt_dollars_min": {"type": "number"},
                "monthly_pt_dollars_max": {"type": "number"},
                "monthly_pt_dollars_step": {"type": "number"},
                "disable_regular_sl": {"type": "boolean", "default": False},
                "disable_regular_pt": {"type": "boolean", "default": False},
                "exit_on_session_close": {"type": "boolean"},
                "session_close_time": {"type": "string"},
                "min_ret_dd": {"type": "number", "default": 2.0},
                "max_dd_dollars": {"type": "number"},
                "max_dd_pct": {"type": "number"},
                "auto_retry_separate_long_short": {
                    "type": "boolean",
                    "default": True,
                    "description": "StratGenV3 Desktop parity: if Both-side WFO returns 0 passing strategies, automatically retry Long-Only and Short-Only separately across Top-N, combine the winners into L+S, and add to Portfolio.",
                },
                "add_to_portfolio": {"type": "boolean", "default": True},
                "auto_generate_ninjatrader_code": {"type": "boolean", "default": False},
                "strategy_name": {"type": "string"},
            },
            "required": ["symbol"],
        },
    },
    {
        "profile": "validation",
        "name": "evaluate_walkforward_results",
        "description": "Pillar 3: Evaluate stitched Walk-Forward OOS pass/fail gates (Ret/DD > 2, Max DD <= 10%).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "validation",
        "name": "run_separate_long_short_walkforward",
        "description": "Pillar 3 (StratGenV3 Separate L+S Workflow): Independently runs a Long-Only Walk-Forward and a Short-Only Walk-Forward (each optimizing its own p1/p2 & SL/PT per window), stitches combined Both (L+S) OOS metrics, adds Long + Short + Combined L+S to Portfolio, and feeds independent [L0..Ln] & [S0..Sn] windows into NinjaTrader 8 codegen.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "timeframe": {"type": "string"},
                "strategy_name": {"type": "string"},
                "years": {"type": "number", "default": 7.0},
                "start_date": {"type": "string"},
                "is_days": {"type": "integer"},
                "oos_days": {"type": "integer"},
                "windows": {"type": "integer", "default": 6},
                "in_sample_ratio": {"type": "number", "default": 0.70},
                "auto_mirror_short": {"type": "boolean", "default": True},
                "reserve_blind_holdout_months": {"type": "integer", "default": 6},
                "add_to_portfolio": {"type": "boolean", "default": True},
                "long_entry_expression": {"type": "string"},
                "short_entry_expression": {"type": "string"},
                "long_exit_expression": {"type": "string"},
                "short_exit_expression": {"type": "string"},
                "sl_grid": {"type": "array", "items": {"type": "number"}},
                "pt_grid": {"type": "array", "items": {"type": "number"}},
                "sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_sl_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "monthly_pt_dollars_grid": {"type": "array", "items": {"type": "number"}},
                "disable_regular_sl": {"type": "boolean", "default": False},
                "disable_regular_pt": {"type": "boolean", "default": False},
                "p1_grid": {"type": "array", "items": {"type": "number"}},
                "p2_grid": {"type": "array", "items": {"type": "number"}},
                "min_ret_dd": {"type": "number"},
                "max_dd_pct": {"type": "number"},
            },
            "required": ["symbol", "long_entry_expression"],
        },
    },
    {
        "profile": "validation",
        "name": "run_monte_carlo_analysis",
        "description": "Pillar 4 (or Portfolio): Run 1,000-simulation Monte Carlo strictly on WFO OOS trades (or combined portfolio trades) checking Median Ret/DD > 2.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["strategy", "portfolio"], "default": "strategy"},
                "simulations": {"type": "integer", "default": 1000},
                "oos_only": {"type": "boolean", "default": True},
                "starting_equity": {"type": "number"},
                "confidence_level": {"type": "number", "default": 0.95},
                "min_median_ret_dd": {"type": "number", "default": 2.0},
            },
        },
    },
    {
        "profile": "validation",
        "name": "run_blind_holdout_backtest",
        "description": "Pillar 5B: Run a strictly ONE-SHOT blind backtest on the reserved final 6 months excluded from Pillar 3 using locked WFO parameters.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "validation",
        "name": "get_parameter_heatmap",
        "description": "Generate a 2D parameter sensitivity heatmap matrix (Desktop Param Heatmap parity).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_name": {"type": "string"},
                "parameter_x": {"type": "string", "default": "stop_loss_pct"},
                "parameter_y": {"type": "string", "default": "profit_target_pct"},
                "x_values": {"type": "array", "items": {"type": "number"}},
                "y_values": {"type": "array", "items": {"type": "number"}},
                "metric": {"type": "string", "enum": ["Ret/DD", "Sharpe", "Net Profit", "Max Drawdown", "Trades"], "default": "Ret/DD"},
            },
        },
    },
    # --- Portfolio & Export Profile (Pillar 5 + All 12 Desktop Portfolio Tools) ---
    {
        "profile": "portfolio",
        "name": "get_portfolio_summary",
        "description": "Desktop Portfolio parity: View all portfolio strategies, Incubation PnL, and combined portfolio metrics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "profile": "portfolio",
        "name": "manage_portfolio",
        "description": "Desktop Portfolio parity: summary, add, remove, rename, clear, save, or load portfolio strategies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["summary", "add", "remove", "rename", "clear", "save", "load"]},
                "strategy_id": {"type": "string"},
                "strategy_name": {"type": "string"},
                "new_name": {"type": "string"},
                "portfolio_file": {"type": "string"},
                "added_on": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "profile": "portfolio",
        "name": "build_strategy_portfolio",
        "description": "Build and evaluate a multi-symbol Walk-Forward portfolio and add strategies to Portfolio Manager.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbols": {"type": "array", "items": {"type": "string"}},
                "timeframe": {"type": "string", "default": "Daily"},
                "long_entry_expression": {"type": "string"},
                "long_exit_expression": {"type": "string"},
                "windows": {"type": "integer", "default": 4},
                "add_to_portfolio": {"type": "boolean", "default": True},
            },
            "required": ["symbols"],
        },
    },
    {
        "profile": "portfolio",
        "name": "check_portfolio_incubation",
        "description": "Desktop 'Check PnL' parity: Evaluate post-Added On Incubation PnL & Return % for all portfolio strategies (Pillar 5A).",
        "inputSchema": {
            "type": "object",
            "properties": {"as_of_date": {"type": "string"}},
        },
    },
    {
        "profile": "portfolio",
        "name": "get_portfolio_equity_curve",
        "description": "Desktop 'Equity' parity: Compute combined portfolio equity/drawdown curve and optional standalone HTML report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "starting_equity": {"type": "number"},
                "export_html": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "run_correlation_analysis",
        "description": "Desktop 'Correlation' parity: Compute pairwise Pearson correlation matrix across portfolio strategies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_names": {"type": "array", "items": {"type": "string"}},
                "metric": {"type": "string", "enum": ["DailyPnL", "EquityCurve"], "default": "DailyPnL"},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "combine_portfolio_long_short",
        "description": "Desktop 'Combine L+S' parity: Merge a Long portfolio strategy and a Short portfolio strategy into one combined L+S strategy.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "long_strategy": {"type": "string"},
                "short_strategy": {"type": "string"},
                "combined_name": {"type": "string"},
            },
            "required": ["long_strategy", "short_strategy"],
        },
    },
    {
        "profile": "portfolio",
        "name": "generate_ninjatrader_code",
        "description": "Pillar 5: Generate zero-placeholder NinjaTrader 8 C# Backtest or Walk-Forward strategy code (Calculate.OnBarClose + AST-transpiled indicators + WFO window schedule + native optimizable p1/p2 [NinjaScriptProperty] inputs for 1-click NT8 WFO).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_name": {"type": "string"},
                "symbol": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "backtest", "walkforward"], "default": "auto"},
                "p1_name": {"type": "string", "description": "Optional custom C# [NinjaScriptProperty] name for {p1} (e.g., GapThresholdPct). Defaults to Param1 (or LongParam1/ShortParam1 for separate L+S WFO)."},
                "p2_name": {"type": "string", "description": "Optional custom C# [NinjaScriptProperty] name for {p2} (e.g., IndicatorPeriod). Defaults to Param2 (or LongParam2/ShortParam2 for separate L+S WFO)."},
                "daily_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "monthly_profit_target_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "generate_tradestation_code",
        "description": "Pillar 5: Generate zero-placeholder TradeStation EasyLanguage Backtest or Walk-Forward strategy code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_name": {"type": "string"},
                "symbol": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "backtest", "walkforward"], "default": "auto"},
                "daily_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "monthly_profit_target_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "generate_multicharts_code",
        "description": "Pillar 5: Generate zero-placeholder MultiCharts PowerLanguage Backtest or Walk-Forward strategy code ([IntrabarOrderGeneration = false]).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_name": {"type": "string"},
                "symbol": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "backtest", "walkforward"], "default": "auto"},
                "daily_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "monthly_profit_target_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "generate_python_code",
        "description": "Pillar 5: Generate zero-placeholder QuantConnect LEAN Python QCAlgorithm Backtest or Walk-Forward strategy code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_name": {"type": "string"},
                "symbol": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "backtest", "walkforward"], "default": "auto"},
                "daily_stop_loss_dollars": {"type": "number"},
                "daily_profit_target_dollars": {"type": "number"},
                "monthly_stop_loss_dollars": {"type": "number"},
                "monthly_profit_target_dollars": {"type": "number"},
                "max_hold_bars": {"type": "integer"},
                "max_hold_bars_in_profit": {"type": "integer"},
            },
        },
    },
    {
        "profile": "validation",
        "name": "generate_equity_chart",
        "description": "Generate a zero-CDN, CSP-safe animated interactive HTML5 Canvas chart comparing Strategy Equity (Marked-to-Market & Closed Trades toggle) vs Buy & Hold with KPI cards (Profit, Max DD, Sharpe, Ret/DD, Variance). Works inline in Antigravity <agent-embed> and offline browsers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": ["auto", "walkforward", "backtest"], "default": "auto"},
                "title": {"type": "string"},
                "filename": {"type": "string"},
                "destination_path": {"type": "string"},
                "include_html": {"type": "boolean", "default": False},
                "open_in_browser": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "profile": "validation",
        "name": "generate_trades_chart",
        "description": "Generate a zero-CDN, CSP-safe interactive HTML5 Canvas OHLCV candlestick chart plotting Long/Short entry & exit trade markers with a clickable Trade Ledger zoom sidebar. Works inline in Antigravity <agent-embed> and offline browsers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": ["auto", "walkforward", "backtest"], "default": "auto"},
                "title": {"type": "string"},
                "filename": {"type": "string"},
                "destination_path": {"type": "string"},
                "include_html": {"type": "boolean", "default": False},
                "open_in_browser": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "profile": "validation",
        "name": "generate_monte_carlo_chart",
        "description": "Generate a zero-CDN, CSP-safe animated interactive HTML5 Canvas Monte Carlo fan chart showing simulated OOS paths, Gold Median path, Cyan Original OOS curve, Replay/Loop controls, and Median Profit/DD/RetDD stats. Works inline in Antigravity <agent-embed> and offline browsers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "filename": {"type": "string"},
                "destination_path": {"type": "string"},
                "include_html": {"type": "boolean", "default": False},
                "open_in_browser": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "export_trades",
        "description": "Export simulated trade ledger to CSV or JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "format": {"type": "string", "enum": ["csv", "json"], "default": "csv"},
                "strategy_name": {"type": "string"},
                "destination_path": {"type": "string"},
            },
        },
    },
    {
        "profile": "portfolio",
        "name": "cloud_workspace",
        "description": "StratGen Cloud Pro (Tensor v2): Save/load multiple portfolios, backtests, walk-forwards, Monte Carlos, and correlations in the cloud.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "save", "load", "share"]},
                "workspace_name": {"type": "string"},
            },
        },
    },
]


def get_tools_for_profile(profile: str = "all") -> List[Dict[str, Any]]:
    """Return MCP tool schema definitions filtered by the requested dynamic profile."""
    prof = (profile or "all").lower()
    allowed_map = {
        "discovery": {"discovery"},
        "validation": {"discovery", "validation"},
        "portfolio": {"portfolio"},
        "all": {"discovery", "validation", "portfolio"},
    }
    allowed = allowed_map.get(prof, {"discovery", "validation", "portfolio"})
    return [
        {"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]}
        for t in TOOL_SPECS
        if t["profile"] in allowed
    ]


_HOT_RELOAD_ORDER = (
    "stratgen_skill",
    "stratgen_skill.config",
    "stratgen_skill.auth",
    "stratgen_skill.updater",
    "stratgen_skill.engine.data",
    "stratgen_skill.engine.indicators",
    "stratgen_skill.engine.backtester",
    "stratgen_skill.engine.walkforward",
    "stratgen_skill.engine.discovery",
    "stratgen_skill.engine.montecarlo",
    "stratgen_skill.engine.portfolio",
    "stratgen_skill.engine.codegen",
    "stratgen_skill.engine.charts",
    "stratgen_skill.router",
    "stratgen_skill.mcp_server",
)


def _package_latest_mtime_ns() -> int:
    pkg_root = Path(__file__).resolve().parent
    latest = 0
    for p in pkg_root.rglob("*.py"):
        try:
            mt = p.stat().st_mtime_ns
            if mt > latest:
                latest = mt
        except OSError:
            continue
    return latest


class StratGenMcpServer:
    """Standards-compliant MCP JSON-RPC 2.0 handler supporting stdio and Streamable HTTP with auto hot-reload."""

    def __init__(self, router: Optional[StratGenRouter] = None, profile: str = "all"):
        self.router = router or StratGenRouter()
        self.profile = profile
        self._loaded_mtime_ns: int = _package_latest_mtime_ns()
        self._known_tool_names: set[str] = {t["name"] for t in get_tools_for_profile(self.profile)}
        self._stdio_active: bool = False

    def auto_reload_if_changed(self) -> bool:
        """Hot-reload stratgen_skill modules in place whenever source .py files change on disk.

        Keeps the live stdio/HTTP connection and in-memory session state intact while picking up
        new versions, bug fixes, and new MCP tool definitions automatically.
        """
        if os.environ.get("STRATGEN_NO_HOT_RELOAD", "").strip().lower() in ("1", "true", "yes"):
            return False
        latest = _package_latest_mtime_ns()
        if latest <= self._loaded_mtime_ns:
            return False

        try:
            for mod_name in _HOT_RELOAD_ORDER:
                mod = sys.modules.get(mod_name)
                if mod is not None:
                    importlib.reload(mod)

            router_mod = sys.modules.get("stratgen_skill.router")
            if router_mod is not None and hasattr(router_mod, "StratGenRouter"):
                self.router.__class__ = router_mod.StratGenRouter

            # Migrate live StratGenSettings instance to the newly reloaded dataclass so new fields are populated
            config_mod = sys.modules.get("stratgen_skill.config")
            if config_mod is not None and hasattr(config_mod, "StratGenSettings"):
                old_settings = getattr(self.router, "settings", None)
                new_settings = config_mod.StratGenSettings()
                if old_settings is not None:
                    for k, v in vars(old_settings).items():
                        if hasattr(new_settings, k):
                            setattr(new_settings, k, v)
                self.router.settings = new_settings

            if not hasattr(self.router, "last_discovered_strategies"):
                self.router.last_discovered_strategies = []

            mcp_mod = sys.modules.get("stratgen_skill.mcp_server")
            new_tools = (
                mcp_mod.get_tools_for_profile(self.profile)
                if mcp_mod is not None and hasattr(mcp_mod, "get_tools_for_profile")
                else get_tools_for_profile(self.profile)
            )
            new_names = {t["name"] for t in new_tools}
            tools_changed = new_names != self._known_tool_names
            self._known_tool_names = new_names
            self._loaded_mtime_ns = latest

            pkg_mod = sys.modules.get("stratgen_skill")
            cur_ver = getattr(pkg_mod, "__version__", __version__) if pkg_mod is not None else __version__
            sys.stderr.write(f"[stratgen-mcp] Auto hot-reloaded stratgen-skill v{cur_ver}\n")
            sys.stderr.flush()

            if tools_changed and self._stdio_active:
                notif = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
                sys.stdout.write(json.dumps(notif) + "\n")
                sys.stdout.flush()
            return True
        except Exception as ex:
            sys.stderr.write(f"[stratgen-mcp] Hot-reload skipped due to error: {ex}\n")
            sys.stderr.flush()
            return False

    def handle_jsonrpc(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single MCP JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        # Notifications have no id and require no response
        if req_id is None and method.startswith("notifications/"):
            return None

        # Automatically pick up any updated stratgen_skill source files without restarting the server
        self.auto_reload_if_changed()
        pkg_mod = sys.modules.get("stratgen_skill")
        cur_version = getattr(pkg_mod, "__version__", __version__) if pkg_mod is not None else __version__
        mcp_mod = sys.modules.get("stratgen_skill.mcp_server")
        get_tools_fn = getattr(mcp_mod, "get_tools_for_profile", get_tools_for_profile) if mcp_mod is not None else get_tools_for_profile

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "stratgen-skill", "version": cur_version},
                    "capabilities": {"tools": {"listChanged": True}, "resources": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": get_tools_fn(self.profile)},
            }

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            result = self.router.dispatch(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                    "isError": result.get("status") == "error",
                },
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {"uri": "stratgen://catalog/signals", "name": "StratGen Native Signal Catalog", "mimeType": "application/json"},
                        {"uri": "stratgen://settings/global", "name": "StratGen Global Rules & Pillar Thresholds", "mimeType": "application/json"},
                        {"uri": "stratgen://data/symbols", "name": "StratGen Available Data Symbols", "mimeType": "application/json"},
                        {"uri": "stratgen://data/sources", "name": "StratGen Free Historical Data Sources & Cloud Pro Guide", "mimeType": "application/json"},
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri", "")
            if uri == "stratgen://catalog/signals":
                text = json.dumps(SIGNAL_CATALOG, indent=2)
            elif uri == "stratgen://settings/global":
                text = json.dumps(self.router.settings.to_dict(), indent=2)
            elif uri == "stratgen://data/symbols":
                text = json.dumps(self.router.data.list_symbols(), indent=2)
            elif uri == "stratgen://data/sources":
                text = json.dumps(FREE_DATA_SOURCES_GUIDE, indent=2)
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def run_stdio(self) -> None:
        """Serve MCP JSON-RPC 2.0 requests line-by-line over standard input/output."""
        self._stdio_active = True
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_jsonrpc(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
            except Exception as ex:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(ex)}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()

    def run_http(self, host: str = "127.0.0.1", port: int = 5199) -> None:
        """Start a multi-threaded Streamable HTTP MCP server on the specified host and port."""
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, payload: Dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path in ("/", "/status", "/api/status"):
                    self._send(200, server_ref.router.get_status())
                else:
                    self._send(404, {"error": "Not found"})

            def do_POST(self) -> None:
                if self.path in ("/mcp", "/api/mcp", "/message"):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    resp = server_ref.handle_jsonrpc(body)
                    self._send(200, resp or {"status": "accepted"})
                else:
                    self._send(404, {"error": "Not found"})

            def log_message(self, format: str, *args: Any) -> None:
                return

        httpd = ThreadingHTTPServer((host, port), Handler)
        sys.stderr.write(f"[stratgen-mcp] Streamable HTTP MCP server listening on http://{host}:{port}/mcp\n")
        httpd.serve_forever()


def main() -> None:
    """Entry point for the `stratgen-mcp` console script, delegating to `stratgen_skill.cli.main`."""
    from stratgen_skill.cli import main as cli_main

    cli_main()
