"""Zero-placeholder AST-to-Platform Backtest & Walk-Forward Code Transpiler.

Supports:
  1. NinjaTrader 8 (C# NinjaScript)
  2. QuantConnect LEAN (Python QCAlgorithm)
  3. TradeStation (EasyLanguage)
  4. MultiCharts (PowerLanguage)
"""

from __future__ import annotations

import ast
import re
from typing import Dict, Any, List, Optional

from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.indicators import validate_rule_expression


def _safe_identifier(name: str, default: str = "StratGenStrategy") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", name or "")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"SG_{cleaned}" if cleaned else default
    return cleaned


def _to_easylanguage_date(iso_date: str) -> int:
    """Convert YYYY-MM-DD to EasyLanguage / PowerLanguage YYYMMDD integer (e.g. 2024-01-15 -> 1240115)."""
    parts = iso_date[:10].split("-")
    year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
    return (year - 1900) * 10000 + month * 100 + day


def _to_csharp_date(iso_date: str) -> str:
    parts = iso_date[:10].split("-")
    return f"new DateTime({int(parts[0])}, {int(parts[1])}, {int(parts[2])})"


def _to_python_date(iso_date: str) -> str:
    parts = iso_date[:10].split("-")
    return f"datetime({int(parts[0])}, {int(parts[1])}, {int(parts[2])})"


class _RuleTranspiler:
    """Transpiles a validated StratGen rule AST into native NinjaScript, QuantConnect Python, EasyLanguage, or PowerLanguage."""

    def __init__(self, target: str):
        self.target = target  # "ninjatrader" | "quantconnect" | "tradestation" | "multicharts"
        self.used_indicators: List[tuple] = []

    def transpile(self, expr: Optional[str]) -> str:
        if not expr or not expr.strip():
            return "false" if self.target in ("ninjatrader", "tradestation", "multicharts") else "False"
        chk = validate_rule_expression(expr)
        if not chk["valid"]:
            raise ValueError(f"Cannot transpile invalid rule '{expr}': {chk['error']}")
        tree = ast.parse(chk["normalized"], mode="eval")
        return self._emit(tree.body)

    def _arg_val(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return -node.operand.value
        return self._emit(node)

    def _emit_indicator(self, name: str, raw_args: List[ast.AST]) -> str:
        key = name.upper()
        args = [self._arg_val(a) for a in raw_args]

        # Canonicalize aliases
        alias_map = {
            "BOLLINGERBANDUPPER": "BB_UPPER",
            "BOLLINGERBANDMIDDLE": "BB_MID",
            "BOLLINGERBANDLOWER": "BB_LOWER",
            "DONCHIANHIGH": "DONCHIAN_HIGH",
            "DONCHIANLOW": "DONCHIAN_LOW",
        }
        key = alias_map.get(key, key)
        self.used_indicators.append((key, tuple(args)))

        if self.target == "ninjatrader":
            p = int(args[0]) if len(args) >= 1 else 20
            if key == "SMA":
                return f"SMA({p})[0]"
            if key == "EMA":
                return f"EMA({p})[0]"
            if key == "WMA":
                return f"WMA({p})[0]"
            if key == "HMA":
                return f"HMA({p})[0]"
            if key == "ZLEMA":
                return f"ZLEMA({p})[0]"
            if key == "RSI":
                return f"RSI({p}, 1)[0]"
            if key == "MACD":
                f = int(args[0]) if len(args) > 0 else 12
                s = int(args[1]) if len(args) > 1 else 26
                sig = int(args[2]) if len(args) > 2 else 9
                return f"MACD({f}, {s}, {sig})[0]"
            if key == "MOM":
                return f"Momentum({p})[0]"
            if key == "ROC":
                return f"ROC({p})[0]"
            if key == "STOCH_K":
                return f"StochasticsFast(3, {p}).K[0]"
            if key == "ATR":
                return f"ATR({p})[0]"
            if key == "ZSCORE":
                return f"((StdDev({p})[0] > 1e-9) ? ((Close[0] - SMA({p})[0]) / StdDev({p})[0]) : 0.0)"
            if key == "BB_UPPER":
                m = float(args[1]) if len(args) > 1 else 2.0
                return f"Bollinger({m}, {p}).Upper[0]"
            if key == "BB_MID":
                return f"SMA({p})[0]"
            if key == "BB_LOWER":
                m = float(args[1]) if len(args) > 1 else 2.0
                return f"Bollinger({m}, {p}).Lower[0]"
            if key == "DONCHIAN_HIGH":
                return f"MAX(High, {p})[1]"
            if key == "DONCHIAN_LOW":
                return f"MIN(Low, {p})[1]"
            raise ValueError(f"Unsupported indicator for NinjaTrader 8: {name}")

        if self.target == "quantconnect":
            args_str = ", ".join(repr(a) for a in args)
            if args_str:
                return f'self._ind("{key}", {args_str})'
            return f'self._ind("{key}")'

        # TradeStation EasyLanguage & MultiCharts PowerLanguage
        p = int(args[0]) if len(args) >= 1 else 20
        if key == "SMA":
            return f"Average(Close, {p})"
        if key == "EMA":
            return f"XAverage(Close, {p})"
        if key == "WMA":
            return f"WAverage(Close, {p})"
        if key == "HMA":
            half = max(1, p // 2)
            sq = max(1, int(p ** 0.5))
            return f"WAverage(2 * WAverage(Close, {half}) - WAverage(Close, {p}), {sq})"
        if key == "ZLEMA":
            lag = max(1, (p - 1) // 2)
            return f"XAverage(Close + (Close - Close[{lag}]), {p})"
        if key == "RSI":
            return f"RSI(Close, {p})"
        if key == "MACD":
            f = int(args[0]) if len(args) > 0 else 12
            s = int(args[1]) if len(args) > 1 else 26
            return f"MACD(Close, {f}, {s})"
        if key == "MOM":
            return f"Momentum(Close, {p})"
        if key == "ROC":
            return f"RateOfChange(Close, {p})"
        if key == "STOCH_K":
            return f"FastK({p})"
        if key == "ATR":
            return f"AvgTrueRange({p})"
        if key == "ZSCORE":
            return f"Iff(StdDev(Close, {p}, 1) > 0, (Close - Average(Close, {p})) / StdDev(Close, {p}, 1), 0)"
        if key == "BB_UPPER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"BollingerBand(Close, {p}, {m})"
        if key == "BB_MID":
            return f"Average(Close, {p})"
        if key == "BB_LOWER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"BollingerBand(Close, {p}, -{m})"
        if key == "DONCHIAN_HIGH":
            return f"Highest(High, {p})[1]"
        if key == "DONCHIAN_LOW":
            return f"Lowest(Low, {p})[1]"
        raise ValueError(f"Unsupported indicator for {self.target}: {name}")

    def _emit(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                if self.target == "quantconnect":
                    return "True" if node.value else "False"
                return "true" if node.value else "false"
            return repr(node.value)

        if isinstance(node, ast.Name):
            field = node.id
            if field in ("Open", "High", "Low", "Close", "Volume"):
                if self.target == "ninjatrader":
                    return f"{field}[0]"
                if self.target == "quantconnect":
                    return f"bar.{field}"
                return field
            return field

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Unsupported function call syntax in rule expression.")
            return self._emit_indicator(node.func.id, node.args)

        if isinstance(node, ast.UnaryOp):
            operand = self._emit(node.operand)
            if isinstance(node.op, ast.USub):
                return f"(-{operand})"
            if isinstance(node.op, ast.UAdd):
                return f"(+{operand})"
            if isinstance(node.op, ast.Not):
                return f"(!({operand}))" if self.target == "ninjatrader" else f"(not ({operand}))"
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._emit(node.left)
            right = self._emit(node.right)
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            op_str = op_map.get(type(node.op))
            if not op_str:
                raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
            return f"({left} {op_str} {right})"

        if isinstance(node, ast.Compare):
            parts = []
            left = self._emit(node.left)
            op_map_cs = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=", ast.Eq: "==", ast.NotEq: "!="}
            op_map_el = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=", ast.Eq: "=", ast.NotEq: "<>"}
            cmap = op_map_el if self.target in ("tradestation", "multicharts") else op_map_cs
            for op, comp in zip(node.ops, node.comparators):
                right = self._emit(comp)
                parts.append(f"({left} {cmap[type(op)]} {right})")
                left = right
            joiner = " && " if self.target == "ninjatrader" else " and "
            return "(" + joiner.join(parts) + ")" if len(parts) > 1 else parts[0]

        if isinstance(node, ast.BoolOp):
            if self.target == "ninjatrader":
                joiner = " && " if isinstance(node.op, ast.And) else " || "
            else:
                joiner = " and " if isinstance(node.op, ast.And) else " or "
            return "(" + joiner.join(self._emit(v) for v in node.values) + ")"

        raise ValueError(f"Unsupported AST node in rule expression: {type(node).__name__}")


def transpile_rule_for_platform(expr: Optional[str], platform: str) -> str:
    """Public helper to transpile a StratGen rule expression to a specific platform."""
    return _RuleTranspiler(platform.lower()).transpile(expr)


# ---------------------------------------------------------------------------
# 1. NinjaTrader 8 (C# NinjaScript) — Backtest & Walk-Forward
# ---------------------------------------------------------------------------

def generate_ninjatrader8_code(
    strategy_name: str,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cls = _safe_identifier(strategy_name)
    sl_pct = settings.stop_loss_pct or 1.5
    pt_pct = settings.profit_target_pct or 3.0
    trail_pct = settings.trailing_stop_pct
    slip = int(round(settings.slippage_ticks))
    is_wf = mode.lower() == "walkforward" or bool(wfo_windows)

    nt = _RuleTranspiler("ninjatrader")
    long_entry_cs = nt.transpile(rules.get("long_entry"))
    short_entry_cs = nt.transpile(rules.get("short_entry"))
    long_exit_cs = nt.transpile(rules.get("long_exit"))
    short_exit_cs = nt.transpile(rules.get("short_exit"))

    wf_block = ""
    if is_wf and wfo_windows:
        lines = [
            "        private void ResolveWalkForwardParams(out double activeSlPct, out double activePtPct)",
            "        {",
            "            activeSlPct = StopLossPct;",
            "            activePtPct = ProfitTargetPct;",
        ]
        for idx, w in enumerate(wfo_windows):
            kw = "if" if idx == 0 else "else if"
            s_dt = _to_csharp_date(w["oos_start"])
            e_dt = _to_csharp_date(w["oos_end"])
            lines.append(
                f"            {kw} (Time[0] >= {s_dt} && Time[0] <= {e_dt}) "
                f"{{ activeSlPct = {w['selected_stop_loss_pct']}; activePtPct = {w['selected_profit_target_pct']}; }}"
            )
        lines.append("        }")
        wf_block = "\n" + "\n".join(lines) + "\n"
        param_call = "            ResolveWalkForwardParams(out double activeSlPct, out double activePtPct);"
    else:
        param_call = "            double activeSlPct = StopLossPct;\n            double activePtPct = ProfitTargetPct;"

    trail_code_long = (
        f"\n                double trailDd = (peakFavPrice - Close[0]) / peakFavPrice * 100.0;\n"
        f"                if (trailDd >= {trail_pct}) {{ ExitLong(\"Trail_BarClose\"); return; }}"
        if trail_pct is not None
        else ""
    )
    trail_code_short = (
        f"\n                double trailDd = (Close[0] - peakFavPrice) / peakFavPrice * 100.0;\n"
        f"                if (trailDd >= {trail_pct}) {{ ExitShort(\"Trail_BarClose\"); return; }}"
        if trail_pct is not None
        else ""
    )

    code = f"""#region Using declarations
using System;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.Strategies;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{{
    /// <summary>
    /// Generated by StratGen Skill ({symbol.upper()} | Mode: {"WalkForward" if is_wf else "Backtest"}).
    /// Global Rules: Slippage={slip} ticks, Commission=${settings.round_trip_commission:.2f} RT, Exit on Bar Close.
    /// </summary>
    public class {cls} : Strategy
    {{
        private double peakFavPrice;

        [Range(0.1, 20.0), NinjaScriptProperty]
        [Display(Name = "Stop Loss % (Bar Close)", Order = 1, GroupName = "StratGen Risk")]
        public double StopLossPct {{ get; set; }}

        [Range(0.1, 50.0), NinjaScriptProperty]
        [Display(Name = "Profit Target % (Bar Close)", Order = 2, GroupName = "StratGen Risk")]
        public double ProfitTargetPct {{ get; set; }}

        protected override void OnStateChange()
        {{
            if (State == State.SetDefaults)
            {{
                Name = "{cls}";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                Slippage = {slip};
                IncludeCommission = true;
                StopLossPct = {sl_pct};
                ProfitTargetPct = {pt_pct};
            }}
        }}
{wf_block}
        protected override void OnBarUpdate()
        {{
            if (CurrentBar < 60) return;

{param_call}

            bool longEntrySignal = {long_entry_cs};
            bool shortEntrySignal = {short_entry_cs};
            bool longExitSignal = {long_exit_cs};
            bool shortExitSignal = {short_exit_cs};

            // Global Rule: Evaluate PT, SL, Trail, and Signal Exits strictly ON BAR CLOSE
            if (Position.MarketPosition == MarketPosition.Long)
            {{
                if (Close[0] > peakFavPrice) peakFavPrice = Close[0];
                double pct = (Close[0] - Position.AveragePrice) / Position.AveragePrice * 100.0;
                if (pct <= -activeSlPct) {{ ExitLong("SL_BarClose"); return; }}
                if (pct >= activePtPct) {{ ExitLong("PT_BarClose"); return; }}{trail_code_long}
                if (longExitSignal) {{ ExitLong("SignalExit_BarClose"); return; }}
                return;
            }}
            else if (Position.MarketPosition == MarketPosition.Short)
            {{
                if (Close[0] < peakFavPrice) peakFavPrice = Close[0];
                double pct = (Position.AveragePrice - Close[0]) / Position.AveragePrice * 100.0;
                if (pct <= -activeSlPct) {{ ExitShort("SL_BarClose"); return; }}
                if (pct >= activePtPct) {{ ExitShort("PT_BarClose"); return; }}{trail_code_short}
                if (shortExitSignal) {{ ExitShort("SignalExit_BarClose"); return; }}
                return;
            }}

            if (Position.MarketPosition == MarketPosition.Flat)
            {{
                if (longEntrySignal)
                {{
                    peakFavPrice = Close[0];
                    EnterLong({settings.contracts}, "SG_Long");
                }}
                else if (shortEntrySignal)
                {{
                    peakFavPrice = Close[0];
                    EnterShort({settings.contracts}, "SG_Short");
                }}
            }}
        }}
    }}
}}
"""
    return {
        "status": "success",
        "platform": "NinjaTrader8",
        "mode": "walkforward" if is_wf else "backtest",
        "strategy_name": cls,
        "symbol": symbol.upper(),
        "filename": f"{cls}.cs",
        "walkforward_windows_embedded": len(wfo_windows or []) if is_wf else 0,
        "global_rules_embedded": {
            "calculate": "Calculate.OnBarClose",
            "slippage_ticks": slip,
            "round_trip_commission": settings.round_trip_commission,
        },
        "code": code,
    }


# ---------------------------------------------------------------------------
# 2. QuantConnect LEAN (Python QCAlgorithm) — Backtest & Walk-Forward
# ---------------------------------------------------------------------------

def generate_python_code(
    strategy_name: str,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cls = _safe_identifier(strategy_name)
    spec = get_instrument_spec(symbol)
    sl_pct = settings.stop_loss_pct or 1.5
    pt_pct = settings.profit_target_pct or 3.0
    is_wf = mode.lower() == "walkforward" or bool(wfo_windows)

    qc = _RuleTranspiler("quantconnect")
    long_entry_py = qc.transpile(rules.get("long_entry"))
    short_entry_py = qc.transpile(rules.get("short_entry"))
    long_exit_py = qc.transpile(rules.get("long_exit"))
    short_exit_py = qc.transpile(rules.get("short_exit"))

    wf_entries = []
    if is_wf and wfo_windows:
        for w in wfo_windows:
            wf_entries.append(
                f"            ({_to_python_date(w['oos_start'])}, {_to_python_date(w['oos_end'])}, "
                f"{w['selected_stop_loss_pct']}, {w['selected_profit_target_pct']}),"
            )
    wf_table_code = "\n".join(wf_entries) if wf_entries else ""

    add_security_line = (
        f'        self.symbol = self.AddEquity("{spec.symbol}", Resolution.Daily).Symbol'
        if spec.asset_class == "Equities"
        else (
            f'        self.symbol = self.AddCrypto("{spec.symbol}", Resolution.Daily).Symbol'
            if spec.asset_class == "Crypto"
            else f'        self.symbol = self.AddFuture("{spec.symbol}", Resolution.Daily).Symbol'
        )
    )

    code = f'''# region imports
from AlgorithmImports import *
from collections import deque
from datetime import datetime
import numpy as np
# endregion


class _StratGenSlippageModel:
    """Global Rule: {settings.slippage_ticks} ticks slippage per execution."""
    def __init__(self, tick_size: float, ticks: float = {settings.slippage_ticks}):
        self._slip = tick_size * ticks

    def GetSlippageApproximation(self, asset, order):
        return self._slip


class {cls}(QCAlgorithm):
    """
    Generated by StratGen Skill ({spec.symbol} | Mode: {"WalkForward" if is_wf else "Backtest"}).
    Global Rules: {settings.slippage_ticks} ticks slippage, ${settings.round_trip_commission:.2f} RT commission, Exit on Bar Close.
    """

    def Initialize(self):
        self.SetCash({settings.principal_account_size})
        self.SetStartDate(2015, 1, 1)
{add_security_line}
        sec = self.Securities[self.symbol]
        sec.SetSlippageModel(_StratGenSlippageModel(tick_size={spec.tick_size}, ticks={settings.slippage_ticks}))
        sec.SetFeeModel(ConstantFeeModel({settings.round_trip_commission / 2.0}))

        self.default_sl_pct = {sl_pct}
        self.default_pt_pct = {pt_pct}
        self.contracts = {settings.contracts}
        self.wf_schedule = [
{wf_table_code}
        ]

        self._opens = deque(maxlen=400)
        self._highs = deque(maxlen=400)
        self._lows = deque(maxlen=400)
        self._closes = deque(maxlen=400)
        self._volumes = deque(maxlen=400)
        self._entry_price = 0.0
        self._peak_fav = 0.0

    def _resolve_wf_params(self, current_time: datetime):
        for s_dt, e_dt, sl, pt in self.wf_schedule:
            if s_dt <= current_time <= e_dt:
                return sl, pt
        return self.default_sl_pct, self.default_pt_pct

    def _ind(self, kind: str, *args):
        c = np.asarray(self._closes, dtype=np.float64)
        h = np.asarray(self._highs, dtype=np.float64)
        l = np.asarray(self._lows, dtype=np.float64)
        p = int(args[0]) if len(args) >= 1 else 20
        if len(c) < max(p + 2, 30):
            return np.nan
        if kind == "SMA" or kind == "BB_MID":
            return float(np.mean(c[-p:]))
        if kind == "EMA":
            alpha = 2.0 / (p + 1.0)
            val = c[-p]
            for x in c[-p + 1:]:
                val = alpha * x + (1.0 - alpha) * val
            return float(val)
        if kind == "WMA":
            w = np.arange(1, p + 1, dtype=np.float64)
            return float(np.dot(c[-p:], w) / w.sum())
        if kind == "ZLEMA":
            lag = max(1, (p - 1) // 2)
            adj = c[-p:] + (c[-p:] - c[-p - lag:-lag])
            alpha = 2.0 / (p + 1.0)
            val = adj[0]
            for x in adj[1:]:
                val = alpha * x + (1.0 - alpha) * val
            return float(val)
        if kind == "ZSCORE":
            std = float(np.std(c[-p:]))
            return float((c[-1] - np.mean(c[-p:])) / std) if std > 1e-9 else 0.0
        if kind == "BB_UPPER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return float(np.mean(c[-p:]) + m * np.std(c[-p:]))
        if kind == "BB_LOWER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return float(np.mean(c[-p:]) - m * np.std(c[-p:]))
        if kind == "DONCHIAN_HIGH":
            return float(np.max(h[-p - 1:-1]))
        if kind == "DONCHIAN_LOW":
            return float(np.min(l[-p - 1:-1]))
        if kind == "RSI":
            d = np.diff(c[-p - 1:])
            gain = np.mean(np.clip(d, 0, None))
            loss = np.mean(np.clip(-d, 0, None))
            return 100.0 if loss == 0 else float(100.0 - 100.0 / (1.0 + gain / loss))
        if kind == "MOM":
            return float(c[-1] - c[-1 - p])
        if kind == "ROC":
            return float((c[-1] / c[-1 - p] - 1.0) * 100.0) if c[-1 - p] != 0 else 0.0
        if kind == "STOCH_K":
            hh, ll = float(np.max(h[-p:])), float(np.min(l[-p:]))
            return float((c[-1] - ll) / (hh - ll) * 100.0) if hh > ll else 50.0
        if kind == "ATR":
            tr = np.maximum(h[-p:] - l[-p:], np.maximum(np.abs(h[-p:] - c[-p - 1:-1]), np.abs(l[-p:] - c[-p - 1:-1])))
            return float(np.mean(tr))
        if kind == "MACD":
            f = int(args[0]) if len(args) > 0 else 12
            s = int(args[1]) if len(args) > 1 else 26
            return self._ind("EMA", f) - self._ind("EMA", s)
        return np.nan

    def OnData(self, data: Slice):
        if not data.Bars.ContainsKey(self.symbol):
            return
        bar = data.Bars[self.symbol]
        self._opens.append(float(bar.Open))
        self._highs.append(float(bar.High))
        self._lows.append(float(bar.Low))
        self._closes.append(float(bar.Close))
        self._volumes.append(float(bar.Volume))
        if len(self._closes) < 60:
            return

        active_sl, active_pt = self._resolve_wf_params(self.Time)
        long_entry = bool({long_entry_py})
        short_entry = bool({short_entry_py})
        long_exit = bool({long_exit_py})
        short_exit = bool({short_exit_py})

        qty = self.Portfolio[self.symbol].Quantity
        price = float(bar.Close)

        # Global Rule: Exit on Bar Close for PT, SL, Trail, and Signal Exits
        if qty > 0:
            self._peak_fav = max(self._peak_fav, price)
            pct = (price - self._entry_price) / self._entry_price * 100.0
            if pct <= -active_sl or pct >= active_pt or long_exit:
                self.Liquidate(self.symbol, "BarCloseExit")
            return
        elif qty < 0:
            self._peak_fav = min(self._peak_fav, price)
            pct = (self._entry_price - price) / self._entry_price * 100.0
            if pct <= -active_sl or pct >= active_pt or short_exit:
                self.Liquidate(self.symbol, "BarCloseExit")
            return

        if long_entry:
            self._entry_price = price
            self._peak_fav = price
            self.MarketOrder(self.symbol, self.contracts)
        elif short_entry:
            self._entry_price = price
            self._peak_fav = price
            self.MarketOrder(self.symbol, -self.contracts)
'''
    return {
        "status": "success",
        "platform": "QuantConnect_Python",
        "mode": "walkforward" if is_wf else "backtest",
        "strategy_name": cls,
        "symbol": spec.symbol,
        "filename": f"{cls}.py",
        "walkforward_windows_embedded": len(wfo_windows or []) if is_wf else 0,
        "global_rules_embedded": {
            "slippage_ticks": settings.slippage_ticks,
            "round_trip_commission": settings.round_trip_commission,
            "exit_on_bar_close": True,
        },
        "code": code,
    }


# ---------------------------------------------------------------------------
# 3 & 4. TradeStation EasyLanguage & MultiCharts PowerLanguage
# ---------------------------------------------------------------------------

def _generate_easylanguage_family(
    platform_key: str,
    platform_label: str,
    ext: str,
    strategy_name: str,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cls = _safe_identifier(strategy_name)
    sl_pct = settings.stop_loss_pct or 1.5
    pt_pct = settings.profit_target_pct or 3.0
    is_wf = mode.lower() == "walkforward" or bool(wfo_windows)

    tr = _RuleTranspiler(platform_key)
    long_entry_el = tr.transpile(rules.get("long_entry"))
    short_entry_el = tr.transpile(rules.get("short_entry"))
    long_exit_el = tr.transpile(rules.get("long_exit"))
    short_exit_el = tr.transpile(rules.get("short_exit"))

    mc_directive = "[IntrabarOrderGeneration = false];\n" if platform_key == "multicharts" else ""

    wf_lines = ["ActiveSLPct = StopLossPct;", "ActivePTPct = ProfitTargetPct;"]
    if is_wf and wfo_windows:
        for w in wfo_windows:
            s_el = _to_easylanguage_date(w["oos_start"])
            e_el = _to_easylanguage_date(w["oos_end"])
            wf_lines.append(
                f"If Date >= {s_el} and Date <= {e_el} Then Begin "
                f"ActiveSLPct = {w['selected_stop_loss_pct']}; "
                f"ActivePTPct = {w['selected_profit_target_pct']}; End;"
            )
    wf_block = "\n".join(wf_lines)

    code = f"""{mc_directive}{{
  StratGen Skill — {platform_label} Strategy: {cls} ({symbol.upper()} | Mode: {"WalkForward" if is_wf else "Backtest"})
  Global Rules: Slippage={settings.slippage_ticks} ticks, Commission=${settings.round_trip_commission:.2f} RT, Exit on Bar Close
}}
Inputs:
    StopLossPct({sl_pct}),
    ProfitTargetPct({pt_pct}),
    Contracts({settings.contracts});

Vars:
    ActiveSLPct(0),
    ActivePTPct(0),
    UnrealizedPct(0),
    LongEntrySig(false),
    ShortEntrySig(false),
    LongExitSig(false),
    ShortExitSig(false);

{wf_block}

LongEntrySig = {long_entry_el};
ShortEntrySig = {short_entry_el};
LongExitSig = {long_exit_el};
ShortExitSig = {short_exit_el};

{{ Global Rule: Evaluate PT, SL, and Signal Exits strictly ON BAR CLOSE }}
If MarketPosition = 1 Then Begin
    UnrealizedPct = (Close - EntryPrice) / EntryPrice * 100;
    If UnrealizedPct <= -ActiveSLPct Then Sell ("SL_BarClose") Next Bar at Market;
    If UnrealizedPct >= ActivePTPct Then Sell ("PT_BarClose") Next Bar at Market;
    If LongExitSig Then Sell ("SignalExit_BarClose") Next Bar at Market;
End;

If MarketPosition = -1 Then Begin
    UnrealizedPct = (EntryPrice - Close) / EntryPrice * 100;
    If UnrealizedPct <= -ActiveSLPct Then BuyToCover ("SL_BarClose") Next Bar at Market;
    If UnrealizedPct >= ActivePTPct Then BuyToCover ("PT_BarClose") Next Bar at Market;
    If ShortExitSig Then BuyToCover ("SignalExit_BarClose") Next Bar at Market;
End;

If MarketPosition = 0 Then Begin
    If LongEntrySig Then Buy ("SG_Long") Contracts Contracts Next Bar at Market
    Else If ShortEntrySig Then SellShort ("SG_Short") Contracts Contracts Next Bar at Market;
End;
"""
    return {
        "status": "success",
        "platform": platform_label,
        "mode": "walkforward" if is_wf else "backtest",
        "strategy_name": cls,
        "symbol": symbol.upper(),
        "filename": f"{cls}.{ext}",
        "walkforward_windows_embedded": len(wfo_windows or []) if is_wf else 0,
        "global_rules_embedded": {
            "slippage_ticks": settings.slippage_ticks,
            "round_trip_commission": settings.round_trip_commission,
            "exit_on_bar_close": True,
        },
        "code": code,
    }


def generate_tradestation_code(
    strategy_name: str,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return _generate_easylanguage_family(
        platform_key="tradestation",
        platform_label="TradeStation",
        ext="els",
        strategy_name=strategy_name,
        symbol=symbol,
        rules=rules,
        settings=settings,
        mode=mode,
        wfo_windows=wfo_windows,
    )


def generate_multicharts_code(
    strategy_name: str,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return _generate_easylanguage_family(
        platform_key="multicharts",
        platform_label="MultiCharts",
        ext="pla",
        strategy_name=strategy_name,
        symbol=symbol,
        rules=rules,
        settings=settings,
        mode=mode,
        wfo_windows=wfo_windows,
    )
