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
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.indicators import validate_rule_expression

__all__ = [
    "build_canonical_strategy_name",
    "transpile_rule_for_platform",
    "generate_ninjatrader8_code",
    "generate_python_code",
    "generate_tradestation_code",
    "generate_multicharts_code",
]


def _timeframe_to_minutes_tag(timeframe: str) -> str:
    tf = (timeframe or "Daily").strip().lower()
    if tf in ("daily", "1d", "1440", "1440m", "daily (1440m)"):
        return "1440"
    m = re.match(r"^(\d+)\s*h$", tf)
    if m:
        return str(int(m.group(1)) * 60)
    m = re.match(r"^(\d+)\s*m?$", tf)
    if m:
        return m.group(1)
    return "1440"


def _side_tag(rules: Dict[str, Optional[str]]) -> str:
    has_l = bool(rules.get("long_entry"))
    has_s = bool(rules.get("short_entry"))
    if has_l and has_s:
        return "LS"
    if has_s:
        return "S"
    return "L"


def build_canonical_strategy_name(
    symbol: str,
    timeframe: str,
    rules: Dict[str, Optional[str]],
    custom_name: Optional[str] = None,
) -> str:
    """
    Build StratGenV3 Desktop canonical strategy name:
      <symbol_lower><tf_minutes><side>_<yyyyMMdd_HHmmss_fff>_<6hex>
    Example: nq1440LS_20261210_151806_711_076b6c
    """
    if custom_name and re.match(r"^[A-Za-z][A-Za-z0-9_]*_\d{8}_\d{6}_\d{3}_[0-9a-fA-F]{6}$", custom_name.strip()):
        return custom_name.strip()
    now = datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S_") + f"{now.microsecond // 1000:03d}"
    short_hex = uuid.uuid4().hex[:6]
    if custom_name and custom_name.strip():
        prefix = _safe_identifier(custom_name.strip())
    else:
        sym = re.sub(r"[^a-z0-9]", "", symbol.strip().lower()) or "sym"
        tf_tag = _timeframe_to_minutes_tag(timeframe)
        prefix = f"{sym}{tf_tag}{_side_tag(rules)}"
    return f"{prefix}_{ts}_{short_hex}"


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

    def __init__(self, target: str, param_types: Optional[Dict[str, str]] = None):
        self.target = target  # "ninjatrader" | "quantconnect" | "tradestation" | "multicharts"
        self.param_types: Dict[str, str] = dict(param_types or {})
        self.used_indicators: List[tuple] = []
        self.nt_zlema_series: Dict[tuple, str] = {}
        self.nt_supertrend_series: Dict[tuple, str] = {}
        self.nt_psar_series: Dict[tuple, str] = {}

    @staticmethod
    def _is_ident(val: Any) -> bool:
        return isinstance(val, str) and bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", val))

    @staticmethod
    def _num_token(val: Any) -> str:
        if isinstance(val, str) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", val):
            return val
        s = f"{float(val):g}" if isinstance(val, float) else str(int(val))
        return s.replace("-", "m").replace(".", "p")

    def _fmt_int(self, val: Any, default: int = 20) -> str:
        if val is None:
            return str(default)
        if self._is_ident(val):
            if self.param_types.get(val) == "double":
                return f"Math.Max(1, (int)Math.Round({val}))"
            return str(val)
        return str(int(val))

    def _fmt_float(self, val: Any, default: float = 2.0) -> str:
        if val is None:
            return f"{default:g}"
        if self._is_ident(val):
            return str(val)
        return f"{float(val):g}"

    def _register_nt_zlema(self, src: str, period: Any) -> str:
        p = self._fmt_int(period, 20) if self._is_ident(period) else str(max(2, int(period)))
        key = (src, p)
        if key not in self.nt_zlema_series:
            self.nt_zlema_series[key] = f"_sgZlema_{src}_{self._num_token(period if self._is_ident(period) else max(2, int(period)))}"
        return self.nt_zlema_series[key]

    def _register_nt_supertrend(self, period: Any, mult: Any) -> str:
        p = self._fmt_int(period, 10) if self._is_ident(period) else str(max(1, int(period)))
        if self._is_ident(mult):
            m = str(mult)
            m_tok = mult
        else:
            mf = float(mult) if float(mult) > 0.0 else 3.0
            m = f"{mf:g}"
            m_tok = mf
        key = (p, m)
        if key not in self.nt_supertrend_series:
            p_tok = period if self._is_ident(period) else max(1, int(period))
            self.nt_supertrend_series[key] = f"_sgSuperTrend_{self._num_token(p_tok)}_{self._num_token(m_tok)}"
        return self.nt_supertrend_series[key]

    def _register_nt_psar(self, step: Any, max_af: Any) -> str:
        if self._is_ident(step):
            st = str(step)
            st_tok = step
        else:
            stf = max(1e-4, float(step))
            st = f"{stf:g}"
            st_tok = stf
        if self._is_ident(max_af):
            mx = str(max_af)
            mx_tok = max_af
        else:
            stf_cmp = 0.02 if self._is_ident(step) else max(1e-4, float(step))
            mxf = max(stf_cmp, float(max_af))
            mx = f"{mxf:g}"
            mx_tok = mxf
        key = (st, mx)
        if key not in self.nt_psar_series:
            self.nt_psar_series[key] = f"_sgPsar_{self._num_token(st_tok)}_{self._num_token(mx_tok)}"
        return self.nt_psar_series[key]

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

    def _extract_price_source_and_args(self, raw_args: List[ast.AST]) -> tuple[Optional[str], List[Any]]:
        """Extract optional price series name (e.g., Low, High, Open, Close, Typical) from first or last arg."""
        price_names = {"Open", "High", "Low", "Close", "Typical", "Median", "Weighted"}
        if not raw_args:
            return None, []
        if isinstance(raw_args[0], ast.Name) and raw_args[0].id in price_names:
            return raw_args[0].id, [self._arg_val(a) for a in raw_args[1:]]
        if isinstance(raw_args[-1], ast.Name) and raw_args[-1].id in price_names:
            return raw_args[-1].id, [self._arg_val(a) for a in raw_args[:-1]]
        return None, [self._arg_val(a) for a in raw_args]

    def _emit_indicator(self, name: str, raw_args: List[ast.AST]) -> str:
        key = name.upper()
        price_src, args = self._extract_price_source_and_args(raw_args)

        # Canonicalize aliases
        alias_map = {
            "BOLLINGERBANDUPPER": "BB_UPPER",
            "BOLLINGERBANDMIDDLE": "BB_MID",
            "BOLLINGERBANDLOWER": "BB_LOWER",
            "DONCHIANHIGH": "DONCHIAN_HIGH",
            "DONCHIANMID": "DONCHIAN_MID",
            "DONCHIANLOW": "DONCHIAN_LOW",
            "HIGHEST": "DONCHIAN_HIGH",
            "LOWEST": "DONCHIAN_LOW",
            "KELTNERUPPER": "KELTNER_UPPER",
            "KELTNERMIDDLE": "KELTNER_MID",
            "KELTNERLOWER": "KELTNER_LOWER",
            "CHOP": "CHOPPINESSINDEX",
            "CI": "CHOPPINESSINDEX",
            "SESSION_VWAP": "VWAP",
            "VOLUME_ROC": "VROC",
            "LINREG": "LINEARREGRESSION",
            "MLR": "LINEARREGRESSION",
            "TSF": "TIMESERIESFORECAST",
            "FORECAST": "TIMESERIESFORECAST",
            "LRS": "LINEARREGRESSIONSLOPE",
            "MACDDIF": "MACDHIST",
            "MACDDIFF": "MACDHIST",
            "STOCHK": "STOCH_K",
            "STOCHD": "STOCH_D",
            "R1": "PIVOTPOINTR1",
            "R2": "PIVOTPOINTR2",
            "S1": "PIVOTPOINTS1",
            "S2": "PIVOTPOINTS2",
        }
        key = alias_map.get(key, key)
        self.used_indicators.append((key, tuple(args)))

        if key in ("CROSSABOVE", "CROSSBELOW") and len(raw_args) == 2:
            a_expr = self._emit(raw_args[0])
            b_expr = self._emit(raw_args[1])
            if self.target in ("tradestation", "multicharts"):
                kw = "crosses above" if key == "CROSSABOVE" else "crosses below"
                return f"(({a_expr}) {kw} ({b_expr}))"
            if self.target == "ninjatrader":
                def _shift_nt_expr(expr_s: str) -> str:
                    out_s = expr_s.replace("[0]", "[1]").replace("CalcSessionVWAP(", "CalcSessionVWAPPrev(")
                    out_s = re.sub(
                        r"(Calc(?:LinearRegression|TimeSeriesForecast|LinearRegressionSlope)\([^()]*),\s*0\)",
                        r"\1, 1)",
                        out_s,
                    )
                    return out_s
                a_prev = _shift_nt_expr(a_expr)
                b_prev = _shift_nt_expr(b_expr)
                return (
                    f"(({a_expr} > {b_expr}) && ({a_prev} <= {b_prev}))"
                    if key == "CROSSABOVE"
                    else f"(({a_expr} < {b_expr}) && ({a_prev} >= {b_prev}))"
                )
            # QuantConnect Python
            return (
                f"(({a_expr}) > ({b_expr}))"
                if key == "CROSSABOVE"
                else f"(({a_expr}) < ({b_expr}))"
            )

        if self.target == "ninjatrader":
            p = self._fmt_int(args[0], 20) if len(args) >= 1 else "20"
            nt_src = f"{price_src}, " if (price_src and price_src != "Close") else ""
            if key == "CHOPPINESSINDEX":
                p_ci = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                return f"CalcChoppinessIndex({p_ci})"
            if key == "VWAP":
                vw_src = price_src or "Typical"
                return f"CalcSessionVWAP({vw_src})"
            if key == "VROC":
                p_vr = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                sm_vr = self._fmt_int(args[1], 1) if len(args) >= 2 else "1"
                return f"VROC({p_vr}, {sm_vr})[0]"
            if key == "LINEARREGRESSION":
                p_lr = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                lr_src = price_src or "Close"
                return f"CalcLinearRegression({lr_src}, {p_lr}, 0)"
            if key == "TIMESERIESFORECAST":
                p_tsf = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                f_tsf = self._fmt_int(args[1], 1) if len(args) >= 2 else "1"
                tsf_src = price_src or "Close"
                return f"CalcTimeSeriesForecast({tsf_src}, {p_tsf}, {f_tsf}, 0)"
            if key == "LINEARREGRESSIONSLOPE":
                p_lrs = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                lrs_src = price_src or "Close"
                return f"CalcLinearRegressionSlope({lrs_src}, {p_lrs}, 0)"
            if key == "KELTNER_UPPER":
                m = self._fmt_float(args[1], 2.0) if len(args) > 1 else "2"
                return f"KeltnerChannel({m}, {p}).Upper[0]"
            if key == "KELTNER_MID":
                return f"KeltnerChannel(2.0, {p}).Midline[0]"
            if key == "KELTNER_LOWER":
                m = self._fmt_float(args[1], 2.0) if len(args) > 1 else "2"
                return f"KeltnerChannel({m}, {p}).Lower[0]"
            if key == "SMA":
                return f"SMA({nt_src}{p})[0]"
            if key == "EMA":
                return f"EMA({nt_src}{p})[0]"
            if key == "WMA":
                return f"WMA({nt_src}{p})[0]"
            if key == "HMA":
                return f"HMA({nt_src}{p})[0]"
            if key == "ZLEMA":
                zl_src = price_src or "Close"
                fld = self._register_nt_zlema(zl_src, args[0] if len(args) >= 1 else 20)
                return f"{fld}.Values[0]"
            if key == "KAMA":
                p_k = self._fmt_int(args[0], 10) if len(args) >= 1 else "10"
                return f"KAMA({nt_src}2, {p_k}, 30)[0]"
            if key == "PSAR":
                st = args[0] if len(args) >= 1 else 0.02
                mx = args[1] if len(args) >= 2 else 0.20
                fld = self._register_nt_psar(st, mx)
                return f"{fld}.Values[0]"
            if key == "SUPERTREND":
                p_st = args[0] if len(args) >= 1 else 10
                m_st = args[1] if len(args) >= 2 else 3.0
                fld = self._register_nt_supertrend(p_st, m_st)
                return f"{fld}.Values[0]"
            if key == "CCI":
                return f"CCI({p})[0]"
            if key == "MFI":
                p_m = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                return f"MFI({p_m})[0]"
            if key == "ADX":
                p_a = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                return f"ADX({p_a})[0]"
            if key == "HURST":
                return f"((MAX(High, {p})[0] > MIN(Low, {p})[0] && ATR({p})[0] > 1e-9) ? ((Math.Log(MAX(High, {p})[0] - MIN(Low, {p})[0]) - Math.Log(ATR({p})[0])) / Math.Log({p})) : 0.5)"
            if key in ("VWAPUPPERSTDDEV", "VWAPUPPERSTDDEV1", "VWAPUPPERSTDDEV2", "VWAPUPPERSTDDEV3"):
                if key.endswith("3"):
                    m_v = "3"
                elif key.endswith("2"):
                    m_v = "2"
                elif key.endswith("1"):
                    m_v = "1"
                else:
                    m_v = self._fmt_float(args[0], 1.0) if args else "1"
                return f"(CalcSessionVWAP(Typical) + {m_v} * StdDev(20)[0])"
            if key in ("VWAPLOWERSTDDEV", "VWAPLOWERSTDDEV1", "VWAPLOWERSTDDEV2", "VWAPLOWERSTDDEV3"):
                if key.endswith("3"):
                    m_v = "3"
                elif key.endswith("2"):
                    m_v = "2"
                elif key.endswith("1"):
                    m_v = "1"
                else:
                    m_v = self._fmt_float(args[0], 1.0) if args else "1"
                return f"(CalcSessionVWAP(Typical) - {m_v} * StdDev(20)[0])"
            if key in ("PIVOTPOINT", "FIBPIVOTPOINT"):
                return "((High[0] + Low[0] + Close[0]) / 3.0)"
            if key == "PIVOTPOINTR1":
                return "(2.0 * ((High[0] + Low[0] + Close[0]) / 3.0) - Low[0])"
            if key == "PIVOTPOINTR2":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) + (High[0] - Low[0]))"
            if key == "PIVOTPOINTS1":
                return "(2.0 * ((High[0] + Low[0] + Close[0]) / 3.0) - High[0])"
            if key == "PIVOTPOINTS2":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) - (High[0] - Low[0]))"
            if key == "FIBR1":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) + 0.382 * (High[0] - Low[0]))"
            if key == "FIBR2":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) + 0.618 * (High[0] - Low[0]))"
            if key == "FIBS1":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) - 0.382 * (High[0] - Low[0]))"
            if key == "FIBS2":
                return "(((High[0] + Low[0] + Close[0]) / 3.0) - 0.618 * (High[0] - Low[0]))"
            if key == "RSI":
                p_r = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                return f"RSI({nt_src}{p_r}, 1)[0]"
            if key == "MACD":
                f = self._fmt_int(args[0], 12) if len(args) > 0 else "12"
                s = self._fmt_int(args[1], 26) if len(args) > 1 else "26"
                sig = self._fmt_int(args[2], 9) if len(args) > 2 else "9"
                return f"MACD({nt_src}{f}, {s}, {sig})[0]"
            if key == "MACDSIGNAL":
                f = self._fmt_int(args[0], 12) if len(args) > 0 else "12"
                s = self._fmt_int(args[1], 26) if len(args) > 1 else "26"
                sig = self._fmt_int(args[2], 9) if len(args) > 2 else "9"
                return f"MACD({nt_src}{f}, {s}, {sig}).Avg[0]"
            if key == "MACDHIST":
                f = self._fmt_int(args[0], 12) if len(args) > 0 else "12"
                s = self._fmt_int(args[1], 26) if len(args) > 1 else "26"
                sig = self._fmt_int(args[2], 9) if len(args) > 2 else "9"
                return f"MACD({nt_src}{f}, {s}, {sig}).Diff[0]"
            if key == "MOM":
                return f"Momentum({nt_src}{p})[0]"
            if key == "ROC":
                return f"ROC({nt_src}{p})[0]"
            if key == "STOCH_K":
                p_s = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                return f"StochasticsFast(3, {p_s}).K[0]"
            if key == "STOCH_D":
                p_s = self._fmt_int(args[0], 14) if len(args) >= 1 else "14"
                sm_s = self._fmt_int(args[1], 3) if len(args) >= 2 else "3"
                return f"StochasticsFast({sm_s}, {p_s}).D[0]"
            if key == "ATR":
                return f"ATR({p})[0]"
            if key == "ZSCORE":
                px_ref = f"{price_src}[0]" if price_src else "Close[0]"
                return f"((StdDev({nt_src}{p})[0] > 1e-9) ? (({px_ref} - SMA({nt_src}{p})[0]) / StdDev({nt_src}{p})[0]) : 0.0)"
            if key == "BB_UPPER":
                m = self._fmt_float(args[1], 2.0) if len(args) > 1 else "2"
                return f"Bollinger({nt_src}{m}, {p}).Upper[0]"
            if key == "BB_MID":
                return f"SMA({nt_src}{p})[0]"
            if key == "BB_LOWER":
                m = self._fmt_float(args[1], 2.0) if len(args) > 1 else "2"
                return f"Bollinger({nt_src}{m}, {p}).Lower[0]"
            if key == "DONCHIAN_HIGH":
                return f"MAX(High, {p})[1]"
            if key == "DONCHIAN_MID":
                return f"(0.5 * (MAX(High, {p})[1] + MIN(Low, {p})[1]))"
            if key == "DONCHIAN_LOW":
                return f"MIN(Low, {p})[1]"
            if key == "GAPUP":
                if args and self._is_ident(args[0]):
                    v = args[0]
                    return f"((CurrentBar >= 2 && Close[1] > 1e-6 && ((Open[0] - Close[1]) / Close[1]) >= (({v} > 0.05) ? ({v} / 100.0) : 0.005)) ? 1.0 : 0.0)"
                pct = float(args[0]) if args else 0.5
                thr = pct / 100.0 if pct > 0.05 else 0.005
                return f"((CurrentBar >= 2 && Close[1] > 1e-6 && ((Open[0] - Close[1]) / Close[1]) >= {thr:g}) ? 1.0 : 0.0)"
            if key == "GAPDOWN":
                if args and self._is_ident(args[0]):
                    v = args[0]
                    return f"((CurrentBar >= 2 && Close[1] > 1e-6 && ((Close[1] - Open[0]) / Close[1]) >= (({v} > 0.05) ? ({v} / 100.0) : 0.005)) ? 1.0 : 0.0)"
                pct = float(args[0]) if args else 0.5
                thr = pct / 100.0 if pct > 0.05 else 0.005
                return f"((CurrentBar >= 2 && Close[1] > 1e-6 && ((Close[1] - Open[0]) / Close[1]) >= {thr:g}) ? 1.0 : 0.0)"
            if key == "DAYGAPDOWN":
                if args and self._is_ident(args[0]):
                    return f"((CalcSessionGapPct() <= -Math.Abs({args[0]})) ? 1.0 : 0.0)"
                pct = abs(float(args[0])) if args else 0.25
                return f"((CalcSessionGapPct() <= -{pct:g}) ? 1.0 : 0.0)"
            if key == "DAYGAPUP":
                if args and self._is_ident(args[0]):
                    return f"((CalcSessionGapPct() >= Math.Abs({args[0]})) ? 1.0 : 0.0)"
                pct = abs(float(args[0])) if args else 0.25
                return f"((CalcSessionGapPct() >= {pct:g}) ? 1.0 : 0.0)"
            if key == "CONSECUTIVEHIGHERCLOSES":
                bars_k = max(1, int(args[0]) if args else 3)
                conds = " && ".join(f"(Close[{j}] > Close[{j + 1}])" for j in range(bars_k))
                return f"((CurrentBar >= {bars_k} && {conds}) ? 1.0 : 0.0)"
            if key == "CONSECUTIVELOWERCLOSES":
                bars_k = max(1, int(args[0]) if args else 3)
                conds = " && ".join(f"(Close[{j}] < Close[{j + 1}])" for j in range(bars_k))
                return f"((CurrentBar >= {bars_k} && {conds}) ? 1.0 : 0.0)"
            raise ValueError(f"Unsupported indicator for NinjaTrader 8: {name}")

        if self.target == "quantconnect":
            qc_args = list(args)
            if price_src:
                qc_args.append(price_src)
            args_str = ", ".join(repr(a) for a in qc_args)
            if args_str:
                return f'self._ind("{key}", {args_str})'
            return f'self._ind("{key}")'

        # TradeStation EasyLanguage & MultiCharts PowerLanguage
        p = int(args[0]) if len(args) >= 1 else 20
        el_src = price_src or "Close"
        if key == "CHOPPINESSINDEX":
            p_ci = int(args[0]) if len(args) >= 1 else 14
            return f"(100 * Log(Summation(TrueRange, {p_ci}) / MaxList(Highest(High, {p_ci}) - Lowest(Low, {p_ci}), 0.0001)) / Log({p_ci}))"
        if key == "VWAP":
            return "VWAP"
        if key == "VROC":
            p_vr = int(args[0]) if len(args) >= 1 else 14
            return f"Iff(Volume[{p_vr}] > 0, ((Volume - Volume[{p_vr}]) / Volume[{p_vr}]) * 100, 0)"
        if key == "LINEARREGRESSION":
            p_lr = int(args[0]) if len(args) >= 1 else 14
            return f"LinearRegValue({el_src}, {p_lr}, 0)"
        if key == "TIMESERIESFORECAST":
            p_tsf = int(args[0]) if len(args) >= 1 else 14
            f_tsf = int(args[1]) if len(args) >= 2 else 1
            return f"LinearRegValue({el_src}, {p_tsf}, -{f_tsf})"
        if key == "LINEARREGRESSIONSLOPE":
            p_lrs = int(args[0]) if len(args) >= 1 else 14
            return f"LinearRegSlope({el_src}, {p_lrs})"
        if key == "KELTNER_UPPER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"(Average((High + Low + Close) / 3, {p}) + {m:g} * Average(High - Low, {p}))"
        if key == "KELTNER_MID":
            return f"Average((High + Low + Close) / 3, {p})"
        if key == "KELTNER_LOWER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"(Average((High + Low + Close) / 3, {p}) - {m:g} * Average(High - Low, {p}))"
        if key == "SMA":
            return f"Average({el_src}, {p})"
        if key == "EMA":
            return f"XAverage({el_src}, {p})"
        if key == "WMA":
            return f"WAverage({el_src}, {p})"
        if key == "HMA":
            half = max(1, p // 2)
            sq = max(1, int(p ** 0.5))
            return f"WAverage(2 * WAverage({el_src}, {half}) - WAverage({el_src}, {p}), {sq})"
        if key == "ZLEMA":
            lag = max(1, (p - 1) // 2)
            return f"XAverage({el_src} + ({el_src} - {el_src}[{lag}]), {p})"
        if key == "KAMA":
            p_k = int(args[0]) if len(args) >= 1 else 10
            return f"AdaptiveMovAvg({el_src}, {p_k}, 2, 30)"
        if key == "PSAR":
            st = float(args[0]) if len(args) >= 1 else 0.02
            mx = float(args[1]) if len(args) >= 2 else 0.20
            return f"ParabolicSAR({st:g}, {mx:g})"
        if key == "SUPERTREND":
            p_st = int(args[0]) if len(args) >= 1 else 10
            m_st = float(args[1]) if len(args) >= 2 else 3.0
            return f"Iff(Close >= ((High + Low) / 2 - {m_st:g} * AvgTrueRange({p_st})), (High + Low) / 2 - {m_st:g} * AvgTrueRange({p_st}), (High + Low) / 2 + {m_st:g} * AvgTrueRange({p_st}))"
        if key == "CCI":
            return f"CCI({p})"
        if key == "MFI":
            p_m = int(args[0]) if len(args) >= 1 else 14
            return f"MoneyFlow({p_m})"
        if key == "ADX":
            p_a = int(args[0]) if len(args) >= 1 else 14
            return f"ADX({p_a})"
        if key == "HURST":
            return f"Iff(Highest(High, {p}) > Lowest(Low, {p}) and AvgTrueRange({p}) > 0.0001, (Log(Highest(High, {p}) - Lowest(Low, {p})) - Log(AvgTrueRange({p}))) / Log({p}), 0.5)"
        if key in ("VWAPUPPERSTDDEV", "VWAPUPPERSTDDEV1", "VWAPUPPERSTDDEV2", "VWAPUPPERSTDDEV3"):
            m_v = 3.0 if key.endswith("3") else (2.0 if key.endswith("2") else (1.0 if key.endswith("1") else (float(args[0]) if args else 1.0)))
            return f"(VWAP + {m_v:g} * StdDev(Close, 20, 1))"
        if key in ("VWAPLOWERSTDDEV", "VWAPLOWERSTDDEV1", "VWAPLOWERSTDDEV2", "VWAPLOWERSTDDEV3"):
            m_v = 3.0 if key.endswith("3") else (2.0 if key.endswith("2") else (1.0 if key.endswith("1") else (float(args[0]) if args else 1.0)))
            return f"(VWAP - {m_v:g} * StdDev(Close, 20, 1))"
        if key in ("PIVOTPOINT", "FIBPIVOTPOINT"):
            return "((High + Low + Close) / 3)"
        if key == "PIVOTPOINTR1":
            return "(2 * ((High + Low + Close) / 3) - Low)"
        if key == "PIVOTPOINTR2":
            return "(((High + Low + Close) / 3) + (High - Low))"
        if key == "PIVOTPOINTS1":
            return "(2 * ((High + Low + Close) / 3) - High)"
        if key == "PIVOTPOINTS2":
            return "(((High + Low + Close) / 3) - (High - Low))"
        if key == "FIBR1":
            return "(((High + Low + Close) / 3) + 0.382 * (High - Low))"
        if key == "FIBR2":
            return "(((High + Low + Close) / 3) + 0.618 * (High - Low))"
        if key == "FIBS1":
            return "(((High + Low + Close) / 3) - 0.382 * (High - Low))"
        if key == "FIBS2":
            return "(((High + Low + Close) / 3) - 0.618 * (High - Low))"
        if key == "RSI":
            p_r = int(args[0]) if len(args) >= 1 else 14
            return f"RSI({el_src}, {p_r})"
        if key == "MACD":
            f = int(args[0]) if len(args) > 0 else 12
            s = int(args[1]) if len(args) > 1 else 26
            return f"MACD({el_src}, {f}, {s})"
        if key == "MACDSIGNAL":
            f = int(args[0]) if len(args) > 0 else 12
            s = int(args[1]) if len(args) > 1 else 26
            sig = int(args[2]) if len(args) > 2 else 9
            return f"XAverage(MACD({el_src}, {f}, {s}), {sig})"
        if key == "MACDHIST":
            f = int(args[0]) if len(args) > 0 else 12
            s = int(args[1]) if len(args) > 1 else 26
            sig = int(args[2]) if len(args) > 2 else 9
            return f"MACDDiff({el_src}, {f}, {s}, {sig})"
        if key == "MOM":
            return f"Momentum({el_src}, {p})"
        if key == "ROC":
            return f"RateOfChange({el_src}, {p})"
        if key == "STOCH_K":
            p_s = int(args[0]) if len(args) >= 1 else 14
            return f"FastK({p_s})"
        if key == "STOCH_D":
            p_s = int(args[0]) if len(args) >= 1 else 14
            sm_s = int(args[1]) if len(args) >= 2 else 3
            return f"Average(FastK({p_s}), {sm_s})"
        if key == "ATR":
            return f"AvgTrueRange({p})"
        if key == "ZSCORE":
            return f"Iff(StdDev({el_src}, {p}, 1) > 0, ({el_src} - Average({el_src}, {p})) / StdDev({el_src}, {p}, 1), 0)"
        if key == "BB_UPPER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"BollingerBand({el_src}, {p}, {m})"
        if key == "BB_MID":
            return f"Average({el_src}, {p})"
        if key == "BB_LOWER":
            m = float(args[1]) if len(args) > 1 else 2.0
            return f"BollingerBand({el_src}, {p}, -{m})"
        if key == "DONCHIAN_HIGH":
            return f"Highest(High, {p})[1]"
        if key == "DONCHIAN_MID":
            return f"(0.5 * (Highest(High, {p})[1] + Lowest(Low, {p})[1]))"
        if key == "DONCHIAN_LOW":
            return f"Lowest(Low, {p})[1]"
        if key == "GAPUP":
            pct = float(args[0]) if args else 0.5
            thr = pct / 100.0 if pct > 0.05 else 0.005
            return f"Iff(Close[1] > 0 and ((Open - Close[1]) / Close[1]) >= {thr:g}, 1, 0)"
        if key == "GAPDOWN":
            pct = float(args[0]) if args else 0.5
            thr = pct / 100.0 if pct > 0.05 else 0.005
            return f"Iff(Close[1] > 0 and ((Close[1] - Open) / Close[1]) >= {thr:g}, 1, 0)"
        if key == "DAYGAPDOWN":
            pct = abs(float(args[0])) if args else 0.25
            return f"Iff(CloseD(1) > 0 and (((OpenD(0) - CloseD(1)) / CloseD(1)) * 100) <= -{pct:g}, 1, 0)"
        if key == "DAYGAPUP":
            pct = abs(float(args[0])) if args else 0.25
            return f"Iff(CloseD(1) > 0 and (((OpenD(0) - CloseD(1)) / CloseD(1)) * 100) >= {pct:g}, 1, 0)"
        if key == "CONSECUTIVEHIGHERCLOSES":
            bars_k = max(1, int(args[0]) if args else 3)
            conds = " and ".join(f"(Close[{j}] > Close[{j + 1}])" for j in range(bars_k))
            return f"Iff({conds}, 1, 0)"
        if key == "CONSECUTIVELOWERCLOSES":
            bars_k = max(1, int(args[0]) if args else 3)
            conds = " and ".join(f"(Close[{j}] < Close[{j + 1}])" for j in range(bars_k))
            return f"Iff({conds}, 1, 0)"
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
            if field in ("Open", "High", "Low", "Close", "Volume", "Typical", "Median", "Weighted"):
                if self.target == "ninjatrader":
                    return f"{field}[0]"
                if self.target == "quantconnect":
                    return f"bar.{field}" if field in ("Open", "High", "Low", "Close", "Volume") else "bar.Close"
                return field
            if field == "Hour":
                if self.target == "ninjatrader":
                    return "Time[0].Hour"
                if self.target == "quantconnect":
                    return "self.Time.hour"
                return "IntPortion(Time / 100)"
            if field == "Minute":
                if self.target == "ninjatrader":
                    return "Time[0].Minute"
                if self.target == "quantconnect":
                    return "self.Time.minute"
                return "Mod(Time, 100)"
            if field == "TimeHHMM":
                if self.target == "ninjatrader":
                    return "(Time[0].Hour * 100 + Time[0].Minute)"
                if self.target == "quantconnect":
                    return "(self.Time.hour * 100 + self.Time.minute)"
                return "Time"
            if field == "PrevDayClose":
                if self.target == "ninjatrader":
                    return "CalcPrevDayClose()"
                if self.target == "quantconnect":
                    return 'self._ind("PREVDAYCLOSE")'
                return "CloseD(1)"
            if field == "DayOpen":
                if self.target == "ninjatrader":
                    return "CalcDayOpen()"
                if self.target == "quantconnect":
                    return 'self._ind("DAYOPEN")'
                return "OpenD(0)"
            if field == "SessionGapPct":
                if self.target == "ninjatrader":
                    return "CalcSessionGapPct()"
                if self.target == "quantconnect":
                    return 'self._ind("SESSIONGAPPCT")'
                return "Iff(CloseD(1) > 0, ((OpenD(0) - CloseD(1)) / CloseD(1)) * 100, 0)"
            if field == "GapFromPrevDayPct":
                if self.target == "ninjatrader":
                    return "CalcGapFromPrevDayPct()"
                if self.target == "quantconnect":
                    return 'self._ind("GAPFROMPREVDAYPCT")'
                return "Iff(CloseD(1) > 0, ((Close - CloseD(1)) / CloseD(1)) * 100, 0)"
            m_prev = re.match(r"^Prev(Open|High|Low|Close|Volume)(\d+)$", field)
            if m_prev:
                col, shift_s = m_prev.group(1), int(m_prev.group(2))
                if self.target == "ninjatrader":
                    return f"{col}[{shift_s}]"
                if self.target == "quantconnect":
                    qc_attr = {"Open": "_opens", "High": "_highs", "Low": "_lows", "Close": "_closes", "Volume": "_volumes"}[col]
                    return f"self.{qc_attr}[-{shift_s + 1}]"
                return f"{col}[{shift_s}]"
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


_INT_PERIOD_INDICATORS = {
    "SMA", "EMA", "WMA", "HMA", "ZLEMA", "KAMA", "CCI", "MFI", "ADX", "HURST",
    "RSI", "MACD", "MACDSIGNAL", "MACDHIST", "MACDDIF", "MACDDIFF",
    "MOM", "ROC", "STOCH_K", "STOCH_D", "STOCHK", "STOCHD", "ATR", "ZSCORE",
    "BB_UPPER", "BB_MID", "BB_LOWER", "BOLLINGERBANDUPPER", "BOLLINGERBANDMIDDLE", "BOLLINGERBANDLOWER",
    "DONCHIAN_HIGH", "DONCHIAN_MID", "DONCHIAN_LOW", "DONCHIANHIGH", "DONCHIANMID", "DONCHIANLOW",
    "HIGHEST", "LOWEST", "KELTNER_UPPER", "KELTNER_MID", "KELTNER_LOWER",
    "KELTNERUPPER", "KELTNERMIDDLE", "KELTNERLOWER",
    "CHOPPINESSINDEX", "CHOP", "CI", "VROC", "VOLUME_ROC",
    "LINEARREGRESSION", "LINREG", "MLR", "TIMESERIESFORECAST", "TSF", "FORECAST",
    "LINEARREGRESSIONSLOPE", "LRS", "SUPERTREND",
    "CONSECUTIVEHIGHERCLOSES", "CONSECUTIVELOWERCLOSES",
}

_FLOAT_SECOND_ARG_INDICATORS = {
    "KELTNER_UPPER", "KELTNER_MID", "KELTNER_LOWER",
    "KELTNERUPPER", "KELTNERMIDDLE", "KELTNERLOWER",
    "BB_UPPER", "BB_LOWER", "BOLLINGERBANDUPPER", "BOLLINGERBANDLOWER",
    "SUPERTREND",
}

_FLOAT_FIRST_ARG_INDICATORS = {
    "PSAR", "GAPUP", "GAPDOWN", "DAYGAPDOWN", "DAYGAPUP",
    "VWAPUPPERSTDDEV", "VWAPLOWERSTDDEV",
}

_PRICE_SOURCE_NAMES = {"Open", "High", "Low", "Close", "Typical", "Median", "Weighted"}


def _infer_param_cs_type(placeholder: str, exprs: List[Optional[str]], values: List[Any]) -> str:
    """Infer whether an optimizable `{p1}`/`{p2}` NT8 property should be `int` or `double`."""
    non_null = [v for v in values if v is not None]
    for v in non_null:
        if isinstance(v, float) and not v.is_integer():
            return "double"

    sentinel = "_SG_PARAM_CHECK_"
    used_as_int_slot = False
    used_as_float_slot = False

    for expr in exprs:
        if not expr or placeholder not in expr:
            continue
        test_expr = expr.replace(placeholder, sentinel)
        chk = validate_rule_expression(test_expr)
        if not chk.get("valid"):
            continue
        try:
            tree = ast.parse(chk["normalized"], mode="eval")
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn = node.func.id.upper()
                call_args = list(node.args)
                if call_args and isinstance(call_args[0], ast.Name) and call_args[0].id in _PRICE_SOURCE_NAMES:
                    call_args = call_args[1:]
                elif call_args and isinstance(call_args[-1], ast.Name) and call_args[-1].id in _PRICE_SOURCE_NAMES:
                    call_args = call_args[:-1]
                for idx_a, arg_node in enumerate(call_args):
                    if isinstance(arg_node, ast.Name) and arg_node.id == sentinel:
                        if idx_a == 0 and fn in _FLOAT_FIRST_ARG_INDICATORS:
                            used_as_float_slot = True
                        elif idx_a == 1 and fn in _FLOAT_SECOND_ARG_INDICATORS:
                            used_as_float_slot = True
                        elif idx_a == 1 and fn == "PSAR":
                            used_as_float_slot = True
                        elif fn in _INT_PERIOD_INDICATORS:
                            used_as_int_slot = True

    if used_as_int_slot and not used_as_float_slot:
        return "int"
    if used_as_float_slot:
        return "double"
    if non_null and all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int"
    return "double"


def _build_param_range(cs_type: str, values: List[Any]) -> str:
    """Build a NinjaScript [Range(...), NinjaScriptProperty] attribute that never blocks wider WFO sweeps."""
    nums = [float(v) for v in values if v is not None]
    if cs_type == "int":
        if any(v <= 0 for v in nums):
            return "[Range(int.MinValue, int.MaxValue), NinjaScriptProperty]"
        return "[Range(1, int.MaxValue), NinjaScriptProperty]"
    if any(v < 0 for v in nums):
        return "[Range(double.MinValue, double.MaxValue), NinjaScriptProperty]"
    return "[Range(0, double.MaxValue), NinjaScriptProperty]"


def _format_cs_default(cs_type: str, val: Any) -> str:
    if cs_type == "int":
        return str(int(round(float(val)))) if val is not None else "14"
    if val is None:
        return "1.0"
    f = float(val)
    return f"{f:g}" if ("." in f"{f:g}" or "e" in f"{f:g}" or "E" in f"{f:g}") else f"{f:.1f}"


# ---------------------------------------------------------------------------
# 1. NinjaTrader 8 (C# NinjaScript) — StratGenV3 Desktop Exact Format
# ---------------------------------------------------------------------------

def generate_ninjatrader8_code(
    strategy_name: Optional[str],
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
    wfo_windows_long: Optional[List[Dict[str, Any]]] = None,
    wfo_windows_short: Optional[List[Dict[str, Any]]] = None,
    timeframe: str = "Daily",
    rule_templates: Optional[Dict[str, Optional[str]]] = None,
    p1_name: Optional[str] = None,
    p2_name: Optional[str] = None,
    p1_grid: Optional[List[Any]] = None,
    p2_grid: Optional[List[Any]] = None,
    p1_grid_long: Optional[List[Any]] = None,
    p2_grid_long: Optional[List[Any]] = None,
    p1_grid_short: Optional[List[Any]] = None,
    p2_grid_short: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Generate production-ready NinjaTrader 8 C# NinjaScript code for backtest or walk-forward deployment."""
    cls = build_canonical_strategy_name(symbol, timeframe, rules, custom_name=strategy_name)
    tf_tag = _timeframe_to_minutes_tag(timeframe)
    data_tag = f"{symbol.strip().lower()}{tf_tag}"
    side_tag = _side_tag(rules)
    side_label = "Both" if side_tag == "LS" else ("Short" if side_tag == "S" else "Long")
    date_created = datetime.now().strftime("%m/%d/%Y")

    sl_pct = float(settings.stop_loss_pct or 0.0)
    pt_pct = float(settings.profit_target_pct or 0.0)
    sl_usd = float(settings.stop_loss_dollars or 0.0)
    pt_usd = float(settings.profit_target_dollars or 0.0)
    mpt_usd = float(settings.monthly_profit_target_dollars or 0.0)
    msl_usd = float(settings.monthly_stop_loss_dollars or 0.0)
    dpt_usd = float(getattr(settings, "daily_profit_target_dollars", None) or 0.0)
    dsl_usd = float(getattr(settings, "daily_stop_loss_dollars", None) or 0.0)
    per_period = str(getattr(settings, "periodic_risk_period", "Monthly") or "Monthly").strip().lower()
    per_pt_pct = float(getattr(settings, "periodic_profit_target_pct", None) or 0.0)
    per_sl_pct = float(getattr(settings, "periodic_stop_loss_pct", None) or 0.0)
    if per_period == "daily":
        if dpt_usd <= 0.0 and per_pt_pct > 0.0:
            dpt_usd = float(settings.principal_account_size) * (abs(per_pt_pct) / 100.0)
        if dsl_usd <= 0.0 and per_sl_pct > 0.0:
            dsl_usd = float(settings.principal_account_size) * (abs(per_sl_pct) / 100.0)
    elif per_period == "monthly":
        if mpt_usd <= 0.0 and per_pt_pct > 0.0:
            mpt_usd = float(settings.principal_account_size) * (abs(per_pt_pct) / 100.0)
        if msl_usd <= 0.0 and per_sl_pct > 0.0:
            msl_usd = float(settings.principal_account_size) * (abs(per_sl_pct) / 100.0)
    trail_pct = float(settings.trailing_stop_pct or 0.0)
    trail_usd = float(settings.trailing_stop_dollars or 0.0)
    nbars = int(settings.max_hold_bars or 0)
    nbars_profit = int(settings.max_hold_bars_in_profit or 0)
    slip = float(settings.slippage_ticks)
    is_wf = mode.lower() == "walkforward" or bool(wfo_windows or wfo_windows_long or wfo_windows_short)
    share_periodic_risk = not bool(wfo_windows_long and wfo_windows_short)

    wins_l = list(wfo_windows_long or wfo_windows or []) if is_wf else []
    wins_s = list(wfo_windows_short or wfo_windows or []) if is_wf else []
    wins = wins_l or wins_s
    use_currency = (
        any(w.get("risk_mode") == "currency" for w in wins)
        or (
            trail_usd > 0.0
            and trail_pct <= 0.0
            and sl_pct <= 0.0
            and pt_pct <= 0.0
            and all(
                float(w.get("selected_stop_loss_pct", 0.0) or 0.0) == 0.0
                and float(w.get("selected_profit_target_pct", 0.0) or 0.0) == 0.0
                for w in wins
            )
        )
        if wins
        else (sl_usd > 0.0 or pt_usd > 0.0 or trail_usd > 0.0)
    )
    use_perc = not use_currency
    base_trail = trail_usd if use_currency else trail_pct

    nt = _RuleTranspiler("ninjatrader")

    # Resolve native NT8 optimizable entry parameters (p1 / p2) when rule templates contain {p1} or {p2}
    eff_templates: Dict[str, Optional[str]] = dict(rule_templates or {})
    if not any(eff_templates.values()):
        if any(isinstance(v, str) and ("{p1}" in v or "{p2}" in v) for v in rules.values()):
            eff_templates = dict(rules)

    l_ent_tpl = eff_templates.get("long_entry")
    l_ext_tpl = eff_templates.get("long_exit")
    s_ent_tpl = eff_templates.get("short_entry")
    s_ext_tpl = eff_templates.get("short_exit")

    long_tpls = [e for e in (l_ent_tpl, l_ext_tpl) if e]
    short_tpls = [e for e in (s_ent_tpl, s_ext_tpl) if e]
    long_has_p1 = any("{p1}" in e for e in long_tpls)
    long_has_p2 = any("{p2}" in e for e in long_tpls)
    short_has_p1 = any("{p1}" in e for e in short_tpls)
    short_has_p2 = any("{p2}" in e for e in short_tpls)
    has_optimizable_entry_params = long_has_p1 or long_has_p2 or short_has_p1 or short_has_p2

    has_distinct_ls_windows = bool(
        wfo_windows_long
        and wfo_windows_short
        and wfo_windows_long is not wfo_windows_short
        and wfo_windows_long != wfo_windows_short
    )
    use_separate_ls_params = has_distinct_ls_windows and (long_has_p1 or long_has_p2) and (short_has_p1 or short_has_p2)

    entry_param_specs: List[Dict[str, Any]] = []
    prop_l1 = prop_l2 = prop_s1 = prop_s2 = None
    default_l1 = default_l2 = default_s1 = default_s2 = None

    def _collect_vals(grid: Optional[List[Any]], win_list: List[Dict[str, Any]], key_name: str) -> List[Any]:
        vals: List[Any] = []
        if grid:
            vals.extend(grid)
        for w_item in win_list:
            if w_item.get(key_name) is not None:
                vals.append(w_item.get(key_name))
        return vals

    def _last_val(win_list: List[Dict[str, Any]], key_name: str, grid: Optional[List[Any]], fallback: Any) -> Any:
        for w_item in reversed(win_list):
            if w_item.get(key_name) is not None:
                return w_item.get(key_name)
        if grid:
            return grid[-1]
        return fallback

    if has_optimizable_entry_params:
        next_order = 5
        if use_separate_ls_params:
            base1 = _safe_identifier(p1_name) if p1_name else "Param1"
            base2 = _safe_identifier(p2_name) if p2_name else "Param2"
            if long_has_p1:
                vals = _collect_vals(p1_grid_long or p1_grid, wins_l, "selected_p1")
                cs_t = _infer_param_cs_type("{p1}", long_tpls, vals)
                d_val = _last_val(wins_l, "selected_p1", p1_grid_long or p1_grid, 14 if cs_t == "int" else 1.0)
                prop_l1 = f"Long{base1}"
                default_l1 = d_val
                entry_param_specs.append({
                    "name": prop_l1,
                    "display": f"Long {base1} (p1)" if p1_name else "Long Entry Param 1 (p1)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop_l1] = cs_t
                next_order += 1
            if long_has_p2:
                vals = _collect_vals(p2_grid_long or p2_grid, wins_l, "selected_p2")
                cs_t = _infer_param_cs_type("{p2}", long_tpls, vals)
                d_val = _last_val(wins_l, "selected_p2", p2_grid_long or p2_grid, 14 if cs_t == "int" else 1.0)
                prop_l2 = f"Long{base2}"
                default_l2 = d_val
                entry_param_specs.append({
                    "name": prop_l2,
                    "display": f"Long {base2} (p2)" if p2_name else "Long Entry Param 2 (p2)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop_l2] = cs_t
                next_order += 1
            if short_has_p1:
                vals = _collect_vals(p1_grid_short or p1_grid, wins_s, "selected_p1")
                cs_t = _infer_param_cs_type("{p1}", short_tpls, vals)
                d_val = _last_val(wins_s, "selected_p1", p1_grid_short or p1_grid, 14 if cs_t == "int" else 1.0)
                prop_s1 = f"Short{base1}"
                default_s1 = d_val
                entry_param_specs.append({
                    "name": prop_s1,
                    "display": f"Short {base1} (p1)" if p1_name else "Short Entry Param 1 (p1)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop_s1] = cs_t
                next_order += 1
            if short_has_p2:
                vals = _collect_vals(p2_grid_short or p2_grid, wins_s, "selected_p2")
                cs_t = _infer_param_cs_type("{p2}", short_tpls, vals)
                d_val = _last_val(wins_s, "selected_p2", p2_grid_short or p2_grid, 14 if cs_t == "int" else 1.0)
                prop_s2 = f"Short{base2}"
                default_s2 = d_val
                entry_param_specs.append({
                    "name": prop_s2,
                    "display": f"Short {base2} (p2)" if p2_name else "Short Entry Param 2 (p2)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop_s2] = cs_t
                next_order += 1
        else:
            all_tpls = long_tpls + short_tpls
            if long_has_p1 or short_has_p1:
                vals = _collect_vals(p1_grid or p1_grid_long or p1_grid_short, wins, "selected_p1")
                cs_t = _infer_param_cs_type("{p1}", all_tpls, vals)
                d_val = _last_val(wins, "selected_p1", p1_grid or p1_grid_long or p1_grid_short, 14 if cs_t == "int" else 1.0)
                prop1 = _safe_identifier(p1_name) if p1_name else "Param1"
                prop_l1 = prop_s1 = prop1
                default_l1 = default_s1 = d_val
                entry_param_specs.append({
                    "name": prop1,
                    "display": f"{prop1} (p1)" if p1_name else "Entry Param 1 (p1)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop1] = cs_t
                next_order += 1
            if long_has_p2 or short_has_p2:
                vals = _collect_vals(p2_grid or p2_grid_long or p2_grid_short, wins, "selected_p2")
                cs_t = _infer_param_cs_type("{p2}", all_tpls, vals)
                d_val = _last_val(wins, "selected_p2", p2_grid or p2_grid_long or p2_grid_short, 14 if cs_t == "int" else 1.0)
                prop2 = _safe_identifier(p2_name) if p2_name else "Param2"
                prop_l2 = prop_s2 = prop2
                default_l2 = default_s2 = d_val
                entry_param_specs.append({
                    "name": prop2,
                    "display": f"{prop2} (p2)" if p2_name else "Entry Param 2 (p2)",
                    "cs_type": cs_t,
                    "default": d_val,
                    "default_cs": _format_cs_default(cs_t, d_val),
                    "range_attr": _build_param_range(cs_t, vals),
                    "order": next_order,
                })
                nt.param_types[prop2] = cs_t
                next_order += 1

    def _subst_rule(expr: Optional[str], v1: Any, v2: Any) -> Optional[str]:
        if not expr:
            return expr
        out_s = expr
        if v1 is not None:
            out_s = out_s.replace("{p1}", str(v1))
        if v2 is not None:
            out_s = out_s.replace("{p2}", str(v2))
        return out_s

    long_entry_raw = _subst_rule(rules.get("long_entry"), default_l1, default_l2) or "false"
    short_entry_raw = _subst_rule(rules.get("short_entry"), default_s1, default_s2) or "false"
    long_exit_raw = _subst_rule(rules.get("long_exit"), default_l1, default_l2) or "false"
    short_exit_raw = _subst_rule(rules.get("short_exit"), default_s1, default_s2) or "false"

    long_entry_cs = nt.transpile(_subst_rule(rules.get("long_entry"), default_l1, default_l2))
    short_entry_cs = nt.transpile(_subst_rule(rules.get("short_entry"), default_s1, default_s2))
    long_exit_cs = nt.transpile(_subst_rule(rules.get("long_exit"), default_l1, default_l2))
    short_exit_cs = nt.transpile(_subst_rule(rules.get("short_exit"), default_s1, default_s2))

    live_long_entry_cs = (
        nt.transpile(_subst_rule(l_ent_tpl, prop_l1, prop_l2))
        if (has_optimizable_entry_params and l_ent_tpl)
        else long_entry_cs
    )
    live_long_exit_cs = (
        nt.transpile(_subst_rule(l_ext_tpl, prop_l1, prop_l2))
        if (has_optimizable_entry_params and l_ext_tpl)
        else long_exit_cs
    )
    live_short_entry_cs = (
        nt.transpile(_subst_rule(s_ent_tpl, prop_s1, prop_s2))
        if (has_optimizable_entry_params and s_ent_tpl)
        else short_entry_cs
    )
    live_short_exit_cs = (
        nt.transpile(_subst_rule(s_ext_tpl, prop_s1, prop_s2))
        if (has_optimizable_entry_params and s_ext_tpl)
        else short_exit_cs
    )

    n_win_l = max(1, len(wins_l))
    n_win_s = max(1, len(wins_s))
    last_idx_l = n_win_l - 1
    last_idx_s = n_win_s - 1

    def _win_pt_sl(w: Dict[str, Any]):
        if use_currency:
            return float(w.get("selected_profit_target_dollars", pt_usd)), float(w.get("selected_stop_loss_dollars", sl_usd))
        return float(w.get("selected_profit_target_pct", pt_pct)), float(w.get("selected_stop_loss_pct", sl_pct))

    def _win_mpt_msl(w: Dict[str, Any]):
        return (
            float(w.get("selected_monthly_profit_target_dollars", mpt_usd)),
            float(w.get("selected_monthly_stop_loss_dollars", msl_usd)),
        )

    def _win_tr(w: Dict[str, Any]) -> float:
        if use_currency:
            val = w.get("selected_trailing_stop_dollars")
            return float(val) if val is not None else trail_usd
        val = w.get("selected_trailing_stop_pct")
        return float(val) if val is not None else trail_pct

    def _win_nb(w: Dict[str, Any]) -> int:
        val = w.get("selected_max_hold_bars")
        return int(val) if val is not None else nbars

    def _win_nbp(w: Dict[str, Any]) -> int:
        val = w.get("selected_max_hold_bars_in_profit")
        return int(val) if val is not None else nbars_profit

    # Header comment block matching StratGenV3 Desktop format
    wf_comment_lines = [
        f"/* Strategy Name : {cls}",
        f"* Data : {data_tag}",
        f"* Side : {side_label} ({'WalkForward windows' if is_wf else 'Backtest'})",
        f"* Date Created : {date_created}",
        "*/",
    ]
    if is_wf and wins:
        wf_comment_lines.append("/* Walk-Forward Windows (Long):")
        wf_comment_lines.append("* Boundary Mode : HalfOpen")
        for idx, w in enumerate(wins_l):
            w_pt, w_sl = _win_pt_sl(w)
            w_mpt, w_msl = _win_mpt_msl(w)
            w_tr = _win_tr(w)
            w_nb = _win_nb(w)
            w_nbp = _win_nbp(w)
            w_l_ent = w.get("selected_long_entry") or long_entry_raw
            w_l_ext = w.get("selected_long_exit") or long_exit_raw
            wf_comment_lines.append(
                f"*  [L{idx}] ISStart: {w['is_start']}  ISEnd/OOSStart: {w['oos_start']}  OOSEnd: {w['oos_end']}  "
                f"entry: {w_l_ent}  exit: {w_l_ext}  "
                f"PT:{w_pt:g} SL:{w_sl:g} TR:{w_tr:g} "
                f"NBars:{w_nb} NBarsProfit:{w_nbp} MPT:{w_mpt:g} MSL:{w_msl:g}"
            )
        if side_tag in ("S", "LS"):
            wf_comment_lines.append("* Walk-Forward Windows (Short):")
            for idx, w in enumerate(wins_s):
                w_pt, w_sl = _win_pt_sl(w)
                w_mpt, w_msl = _win_mpt_msl(w)
                w_tr = _win_tr(w)
                w_nb = _win_nb(w)
                w_nbp = _win_nbp(w)
                w_s_ent = w.get("selected_short_entry") or short_entry_raw
                w_s_ext = w.get("selected_short_exit") or short_exit_raw
                wf_comment_lines.append(
                    f"*  [S{idx}] ISStart: {w['is_start']}  ISEnd/OOSStart: {w['oos_start']}  OOSEnd: {w['oos_end']}  "
                    f"entry: {w_s_ent}  exit: {w_s_ext}  "
                    f"PT:{w_pt:g} SL:{w_sl:g} TR:{w_tr:g} "
                    f"NBars:{w_nb} NBarsProfit:{w_nbp} MPT:{w_mpt:g} MSL:{w_msl:g}"
                )
        wf_comment_lines.append("*/")
    header_comments = "\n".join(wf_comment_lines)

    # Materialize HalfOpen Walk-Forward arrays in State.Configure + per-window switch cases
    cfg_lines: List[str] = []
    long_switch_cases: List[str] = []
    short_switch_cases: List[str] = []
    if is_wf and wins:
        if wins_l:
            cfg_lines.append(f"        _oosStartDateL = {_to_csharp_date(wins_l[0]['oos_start'])};")
            for idx, w in enumerate(wins_l):
                is_s = _to_csharp_date(w["is_start"])
                oos_s = _to_csharp_date(w["oos_start"])
                oos_e = "new DateTime(9999, 12, 31)" if idx == len(wins_l) - 1 else _to_csharp_date(w["oos_end"])
                w_pt, w_sl = _win_pt_sl(w)
                w_mpt, w_msl = _win_mpt_msl(w)
                w_tr = _win_tr(w)
                w_nb = _win_nb(w)
                w_nbp = _win_nbp(w)
                cfg_lines.extend(
                    [
                        f"        _warmupStartL[{idx}] = {is_s}; _startL[{idx}] = {oos_s}; _endL[{idx}] = {oos_e};",
                        f"        _ptL[{idx}] = {w_pt}; _slL[{idx}] = {w_sl}; _trL[{idx}] = {w_tr}; _nbL[{idx}] = {w_nb}; _nbpL[{idx}] = {w_nbp}; _mptL[{idx}] = {w_mpt}; _mslL[{idx}] = {w_msl};",
                    ]
                )
                w_l_ent_cs = nt.transpile(w.get("selected_long_entry") or rules.get("long_entry"))
                w_l_ext_cs = nt.transpile(w.get("selected_long_exit") or rules.get("long_exit"))
                long_switch_cases.append(
                    f"        case {idx}: longEntrySignal = {w_l_ent_cs}; longExitSignal = {w_l_ext_cs}; break;"
                )
            final_pt_l, final_sl_l = _win_pt_sl(wins_l[-1])
            final_mpt_l, final_msl_l = _win_mpt_msl(wins_l[-1])
            final_tr_l = _win_tr(wins_l[-1])
            final_nb_l = _win_nb(wins_l[-1])
            final_nbp_l = _win_nbp(wins_l[-1])
        else:
            final_pt_l, final_sl_l = (pt_usd if use_currency else pt_pct), (sl_usd if use_currency else sl_pct)
            final_mpt_l, final_msl_l = mpt_usd, msl_usd
            final_tr_l = base_trail
            final_nb_l = nbars
            final_nbp_l = nbars_profit
            long_switch_cases.append(f"        case 0: longEntrySignal = {long_entry_cs}; longExitSignal = {long_exit_cs}; break;")

        if wins_s:
            cfg_lines.append(f"        _oosStartDateS = {_to_csharp_date(wins_s[0]['oos_start'])};")
            for idx, w in enumerate(wins_s):
                is_s = _to_csharp_date(w["is_start"])
                oos_s = _to_csharp_date(w["oos_start"])
                oos_e = "new DateTime(9999, 12, 31)" if idx == len(wins_s) - 1 else _to_csharp_date(w["oos_end"])
                w_pt, w_sl = _win_pt_sl(w)
                w_mpt, w_msl = _win_mpt_msl(w)
                w_tr = _win_tr(w)
                w_nb = _win_nb(w)
                w_nbp = _win_nbp(w)
                cfg_lines.extend(
                    [
                        f"        _warmupStartS[{idx}] = {is_s}; _startS[{idx}] = {oos_s}; _endS[{idx}] = {oos_e};",
                        f"        _ptS[{idx}] = {w_pt}; _slS[{idx}] = {w_sl}; _trS[{idx}] = {w_tr}; _nbS[{idx}] = {w_nb}; _nbpS[{idx}] = {w_nbp}; _mptS[{idx}] = {w_mpt}; _mslS[{idx}] = {w_msl};",
                    ]
                )
                w_s_ent_cs = nt.transpile(w.get("selected_short_entry") or rules.get("short_entry"))
                w_s_ext_cs = nt.transpile(w.get("selected_short_exit") or rules.get("short_exit"))
                short_switch_cases.append(
                    f"        case {idx}: shortEntrySignal = {w_s_ent_cs}; shortExitSignal = {w_s_ext_cs}; break;"
                )
            final_pt_s, final_sl_s = _win_pt_sl(wins_s[-1])
            final_mpt_s, final_msl_s = _win_mpt_msl(wins_s[-1])
            final_tr_s = _win_tr(wins_s[-1])
            final_nb_s = _win_nb(wins_s[-1])
            final_nbp_s = _win_nbp(wins_s[-1])
        else:
            final_pt_s, final_sl_s = final_pt_l, final_sl_l
            final_mpt_s, final_msl_s = final_mpt_l, final_msl_l
            final_tr_s = final_tr_l
            final_nb_s = final_nb_l
            final_nbp_s = final_nbp_l
            short_switch_cases.append(f"        case 0: shortEntrySignal = {short_entry_cs}; shortExitSignal = {short_exit_cs}; break;")
    else:
        base_pt = pt_usd if use_currency else pt_pct
        base_sl = sl_usd if use_currency else sl_pct
        cfg_lines.extend(
            [
                "        _warmupStartL[0] = new DateTime(2010, 1, 1); _startL[0] = new DateTime(2010, 1, 1); _endL[0] = new DateTime(9999, 12, 31);",
                f"        _ptL[0] = {base_pt}; _slL[0] = {base_sl}; _trL[0] = {base_trail}; _nbL[0] = {nbars}; _nbpL[0] = {nbars_profit}; _mptL[0] = {mpt_usd}; _mslL[0] = {msl_usd};",
                "        _warmupStartS[0] = new DateTime(2010, 1, 1); _startS[0] = new DateTime(2010, 1, 1); _endS[0] = new DateTime(9999, 12, 31);",
                f"        _ptS[0] = {base_pt}; _slS[0] = {base_sl}; _trS[0] = {base_trail}; _nbS[0] = {nbars}; _nbpS[0] = {nbars_profit}; _mptS[0] = {mpt_usd}; _mslS[0] = {msl_usd};",
            ]
        )
        long_switch_cases.append(
            f"        case 0: longEntrySignal = {long_entry_cs}; longExitSignal = {long_exit_cs}; break;"
        )
        short_switch_cases.append(
            f"        case 0: shortEntrySignal = {short_entry_cs}; shortExitSignal = {short_exit_cs}; break;"
        )
        final_pt_l = final_pt_s = base_pt
        final_sl_l = final_sl_s = base_sl
        final_mpt_l = final_mpt_s = mpt_usd
        final_msl_l = final_msl_s = msl_usd
        final_tr_l = final_tr_s = base_trail
        final_nb_l = final_nb_s = nbars
        final_nbp_l = final_nbp_s = nbars_profit

    wf_config_block = "\n".join(cfg_lines)
    long_switch_block = "\n".join(long_switch_cases)
    short_switch_block = "\n".join(short_switch_cases)
    final_dpt = float((wins[-1].get("selected_daily_profit_target_dollars") if wins else None) or dpt_usd)
    final_dsl = float((wins[-1].get("selected_daily_stop_loss_dollars") if wins else None) or dsl_usd)

    # Exact bar-by-bar parity series for ZLEMA (floor lag), SuperTrend (recursive Wilder ATR), and PSAR
    has_parity_zlema = bool(nt.nt_zlema_series)
    has_parity_st = bool(nt.nt_supertrend_series)
    has_parity_psar = bool(nt.nt_psar_series)
    has_any_parity = has_parity_zlema or has_parity_st or has_parity_psar

    parity_field_lines: List[str] = []
    parity_init_lines: List[str] = []
    parity_update_lines: List[str] = []
    parity_class_blocks: List[str] = []

    for (zl_src, zl_p), fld in nt.nt_zlema_series.items():
        parity_field_lines.append(f"    private ParityZlemaState {fld};")
        parity_init_lines.append(f"        {fld} = new ParityZlemaState(this, {zl_p});")
        parity_update_lines.append(f"      if ({fld} != null) {fld}.Update(CurrentBar, {zl_src});")

    for (st_p, st_m), fld in nt.nt_supertrend_series.items():
        parity_field_lines.append(f"    private ParitySuperTrendState {fld};")
        parity_init_lines.append(f"        {fld} = new ParitySuperTrendState(this, {st_p}, {st_m});")
        parity_update_lines.append(
            f"      if ({fld} != null) {fld}.Update(CurrentBar, High[0], Low[0], Close[0], CurrentBar > 0 ? Close[1] : Close[0]);"
        )

    for (ps_st, ps_mx), fld in nt.nt_psar_series.items():
        parity_field_lines.append(f"    private ParityPsarState {fld};")
        parity_init_lines.append(f"        {fld} = new ParityPsarState(this, {ps_st}, {ps_mx});")
        parity_update_lines.append(f"      if ({fld} != null) {fld}.Update(CurrentBar, High, Low);")

    if has_parity_zlema:
        parity_class_blocks.append("""    private sealed class ParityZlemaState
    {
      public readonly int Period;
      public readonly int Lag;
      public readonly Series<double> Values;
      private double _ema;
      private bool _initialized;
      private int _lastBar = -1;

      public ParityZlemaState(NinjaScriptBase owner, int period)
      {
        Period = Math.Max(2, period);
        Lag = Math.Max(1, (Period - 1) / 2);
        Values = new Series<double>(owner, MaximumBarsLookBack.Infinite);
      }

      public void Update(int bar, ISeries<double> src)
      {
        if (bar <= _lastBar) return;
        _lastBar = bar;
        if (bar < Lag)
        {
          Values[0] = double.NaN;
          return;
        }
        double adjusted = src[0] + (src[0] - src[Lag]);
        double alpha = 2.0 / (Period + 1.0);
        if (!_initialized)
        {
          _ema = adjusted;
          _initialized = true;
        }
        else
        {
          _ema = alpha * adjusted + (1.0 - alpha) * _ema;
        }
        Values[0] = (bar >= Lag + Period - 1) ? _ema : double.NaN;
      }
    }""")

    if has_parity_st:
        parity_class_blocks.append("""    private sealed class ParitySuperTrendState
    {
      public readonly int Period;
      public readonly double Mult;
      public readonly Series<double> Values;
      private double _atr;
      private double _prevUpper;
      private double _prevLower;
      private bool _isUp = true;
      private int _lastBar = -1;

      public ParitySuperTrendState(NinjaScriptBase owner, int period, double mult)
      {
        Period = Math.Max(1, period);
        Mult = mult > 0.0 ? mult : 3.0;
        Values = new Series<double>(owner, MaximumBarsLookBack.Infinite);
      }

      public void Update(int bar, double h, double l, double c, double prevC)
      {
        if (bar <= _lastBar) return;
        _lastBar = bar;
        double tr = bar == 0
          ? (h - l)
          : Math.Max(h - l, Math.Max(Math.Abs(h - prevC), Math.Abs(l - prevC)));
        double alpha = 1.0 / Period;
        _atr = bar == 0 ? tr : (alpha * tr + (1.0 - alpha) * _atr);
        double atrVal = (bar >= Period - 1) ? _atr : 0.0;

        double mid = 0.5 * (h + l);
        double basicUpper = mid + Mult * atrVal;
        double basicLower = mid - Mult * atrVal;
        double finalUpper = (bar == 0 || basicUpper < _prevUpper || prevC > _prevUpper) ? basicUpper : _prevUpper;
        double finalLower = (bar == 0 || basicLower > _prevLower || prevC < _prevLower) ? basicLower : _prevLower;
        if (bar > 0)
        {
          if (_isUp && c < finalLower) _isUp = false;
          else if (!_isUp && c > finalUpper) _isUp = true;
        }
        Values[0] = _isUp ? finalLower : finalUpper;
        _prevUpper = finalUpper;
        _prevLower = finalLower;
      }
    }""")

    if has_parity_psar:
        parity_class_blocks.append("""    private sealed class ParityPsarState
    {
      public readonly double Step;
      public readonly double MaxAf;
      public readonly Series<double> Values;
      private bool _isUp = true;
      private double _af;
      private double _ep;
      private double _sar;
      private int _lastBar = -1;

      public ParityPsarState(NinjaScriptBase owner, double step, double maxAf)
      {
        Step = Math.Max(1e-4, step);
        MaxAf = Math.Max(Step, maxAf);
        Values = new Series<double>(owner, MaximumBarsLookBack.Infinite);
      }

      public void Update(int bar, ISeries<double> high, ISeries<double> low)
      {
        if (bar <= _lastBar) return;
        _lastBar = bar;
        if (bar == 0)
        {
          _isUp = true;
          _af = Step;
          _ep = high[0];
          _sar = low[0];
          Values[0] = _sar;
          return;
        }
        _sar = _sar + _af * (_ep - _sar);
        if (_isUp)
        {
          _sar = bar >= 2 ? Math.Min(_sar, Math.Min(low[1], low[2])) : Math.Min(_sar, low[1]);
          if (low[0] < _sar)
          {
            _isUp = false;
            _sar = _ep;
            _ep = low[0];
            _af = Step;
          }
          else if (high[0] > _ep)
          {
            _ep = high[0];
            _af = Math.Min(MaxAf, _af + Step);
          }
        }
        else
        {
          _sar = bar >= 2 ? Math.Max(_sar, Math.Max(high[1], high[2])) : Math.Max(_sar, high[1]);
          if (high[0] > _sar)
          {
            _isUp = true;
            _sar = _ep;
            _ep = high[0];
            _af = Step;
          }
          else if (low[0] < _ep)
          {
            _ep = low[0];
            _af = Math.Min(MaxAf, _af + Step);
          }
        }
        Values[0] = _sar;
      }
    }""")

    parity_fields_block = ("\n" + "\n".join(parity_field_lines) + "\n") if has_any_parity else ""
    parity_dataloaded_block = (
        "\n      else if (State == State.DataLoaded)\n      {\n"
        + "\n".join(parity_init_lines)
        + "\n      }"
        if has_any_parity
        else ""
    )
    parity_helpers_block = (
        "\n"
        + "\n\n".join(parity_class_blocks)
        + "\n\n    private void UpdateParityIndicators()\n    {\n"
        + "\n".join(parity_update_lines)
        + "\n    }\n"
        if has_any_parity
        else ""
    )
    parity_onbar_call = (
        "      // Update exact StratGen parity indicator series from CurrentBar == 0 (before BarsRequiredToTrade)\n"
        "      UpdateParityIndicators();\n\n"
        if has_any_parity
        else ""
    )

    exit_sess = bool(getattr(settings, "exit_on_session_close", False))
    sc_str = str(getattr(settings, "session_close_time", "15:30") or "15:30")
    sc_parts = sc_str.split(":")
    sc_h = int(sc_parts[0]) if len(sc_parts) >= 1 and sc_parts[0].isdigit() else 15
    sc_m = int(sc_parts[1]) if len(sc_parts) >= 2 and sc_parts[1].isdigit() else 30

    if entry_param_specs:
        prop_lines = [
            "",
            "    // Optimizable Entry Parameters (used when UseWalkForwardSchedule = false or Date >= OverrideAfterDate)",
        ]
        default_lines = []
        for spec_p in entry_param_specs:
            prop_lines.append(f"    {spec_p['range_attr']}")
            prop_lines.append(
                f"    [Display(Name = \"{spec_p['display']}\", GroupName = \"Entry (Optimizable)\", Order = {spec_p['order']})]"
            )
            prop_lines.append(f"    public {spec_p['cs_type']} {spec_p['name']} {{ get; set; }}")
            default_lines.append(f"        {spec_p['name']} = {spec_p['default_cs']};")
        entry_params_props_block = "\n".join(prop_lines) + "\n"
        entry_params_defaults_block = "\n".join(default_lines) + "\n"
        indented_long_cases = "\n".join("  " + ln for ln in long_switch_cases)
        indented_short_cases = "\n".join("  " + ln for ln in short_switch_cases)
        signal_eval_block = (
            "      if (useLiveOverride)\n"
            "      {\n"
            f"        longEntrySignal = {live_long_entry_cs};\n"
            f"        longExitSignal = {live_long_exit_cs};\n"
            f"        shortEntrySignal = {live_short_entry_cs};\n"
            f"        shortExitSignal = {live_short_exit_cs};\n"
            "      }\n"
            "      else\n"
            "      {\n"
            "        switch (_activeLong)\n"
            "        {\n"
            f"{indented_long_cases}\n"
            "        }\n\n"
            "        switch (_activeShort)\n"
            "        {\n"
            f"{indented_short_cases}\n"
            "        }\n"
            "      }"
        )
    else:
        entry_params_props_block = ""
        entry_params_defaults_block = ""
        signal_eval_block = (
            "      switch (_activeLong)\n"
            "      {\n"
            f"{long_switch_block}\n"
            "      }\n\n"
            "      switch (_activeShort)\n"
            "      {\n"
            f"{short_switch_block}\n"
            "      }"
        )

    code = f"""#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Strategies;
using NinjaTrader.Data;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript.Indicators;
#endregion

{header_comments}

namespace NinjaTrader.NinjaScript.Strategies
{{
  public class {cls} : Strategy
  {{
    private int _activeLong = -1, _activeShort = -1;
    private DateTime[] _warmupStartL, _startL, _endL, _warmupStartS, _startS, _endS;
    private double[] _ptL, _slL, _trL, _mptL, _mslL;
    private int[] _nbL, _nbpL;
    private double[] _ptS, _slS, _trS, _mptS, _mslS;
    private int[] _nbS, _nbpS;
    private TimeSpan _sessionCloseTime;
    private const string wfBoundaryMode = "HalfOpen";
    private const bool wfBoundaryHalfOpen = true;
    private const bool usePerc = {"true" if use_perc else "false"};
    private const bool useCurrency = {"true" if use_currency else "false"};
    private const bool exitOnSessionClose = {"true" if exit_sess else "false"};
    private const bool enableReversals = false;
    private const bool sharePeriodicRiskAcrossSides = {"true" if share_periodic_risk else "false"};
    private bool _periodLockedLong;
    private bool _periodLockedShort;
    private int lastMonthKey;
    private double _periodRealizedLong;
    private double _periodRealizedShort;
    private double _lastCumProfit;
    private bool _dailyLocked;
    private int _lastDayKey;
    private double _dailyRealized;
    private double _lastDailyCumProfit;
    private DateTime _sessionLastDate = DateTime.MinValue;
    private double _sessionPrevDayClose = double.NaN;
    private double _sessionDayOpen = double.NaN;
    private int _sessionLastBar = -1;
    private double _peakFavPrice;
    private int _entryBarIndex = -1;
    private DateTime _oosStartDateL = DateTime.MinValue;
    private DateTime _oosStartDateS = DateTime.MinValue;
    private const double startingEquity = {settings.principal_account_size};
    private const int fixedPositionSize = {settings.contracts};
{parity_fields_block}

    // Walk-Forward / Optimizable NinjaScript inputs (set UseWalkForwardSchedule = false for native NinjaTrader WFO)
    [NinjaScriptProperty]
    [Display(Name = "Use Walk-Forward Schedule", GroupName = "Walk-Forward", Order = 1)]
    public bool UseWalkForwardSchedule {{ get; set; }}
    [Range(0, 99991231), NinjaScriptProperty]
    [Display(Name = "Override After Date (YYYYMMDD, 0=Off)", GroupName = "Walk-Forward", Order = 2)]
    public int OverrideAfterDate {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Template Window Index", GroupName = "Walk-Forward", Order = 3)]
    public int LongTemplateWindowIndex {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Template Window Index", GroupName = "Walk-Forward", Order = 4)]
    public int ShortTemplateWindowIndex {{ get; set; }}
{entry_params_props_block}
    // Optimizable Long exit / risk inputs (used when UseWalkForwardSchedule = false or Date >= OverrideAfterDate)
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Profit Target", GroupName = "Exits (Long)", Order = 10)]
    public double LongProfitTarget {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Stop Loss", GroupName = "Exits (Long)", Order = 11)]
    public double LongStopLoss {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Trail Stop", GroupName = "Exits (Long)", Order = 12)]
    public double LongTrailStop {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Exit After N Bars", GroupName = "Exits (Long)", Order = 13)]
    public int LongNBars {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Exit After N Bars In Profit", GroupName = "Exits (Long)", Order = 14)]
    public int LongNBarsProfit {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Monthly Profit Target", GroupName = "Exits (Long)", Order = 15)]
    public double LongMonthProfitTarget {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Long Monthly Stop Loss", GroupName = "Exits (Long)", Order = 16)]
    public double LongMonthStopLoss {{ get; set; }}

    // Optimizable Short exit / risk inputs (used when UseWalkForwardSchedule = false or Date >= OverrideAfterDate)
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Profit Target", GroupName = "Exits (Short)", Order = 20)]
    public double ShortProfitTarget {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Stop Loss", GroupName = "Exits (Short)", Order = 21)]
    public double ShortStopLoss {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Trail Stop", GroupName = "Exits (Short)", Order = 22)]
    public double ShortTrailStop {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Exit After N Bars", GroupName = "Exits (Short)", Order = 23)]
    public int ShortNBars {{ get; set; }}
    [Range(0, int.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Exit After N Bars In Profit", GroupName = "Exits (Short)", Order = 24)]
    public int ShortNBarsProfit {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Monthly Profit Target", GroupName = "Exits (Short)", Order = 25)]
    public double ShortMonthProfitTarget {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Short Monthly Stop Loss", GroupName = "Exits (Short)", Order = 26)]
    public double ShortMonthStopLoss {{ get; set; }}

    // Optimizable Daily Risk inputs (exact StratGen bar-close Daily PT/SL & session lockout)
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Daily Profit Target ($)", GroupName = "Exits (Daily Risk)", Order = 30)]
    public double DailyProfitTarget {{ get; set; }}
    [Range(0, double.MaxValue), NinjaScriptProperty]
    [Display(Name = "Daily Stop Loss ($)", GroupName = "Exits (Daily Risk)", Order = 31)]
    public double DailyStopLoss {{ get; set; }}

    protected override void OnStateChange()
    {{
      if (State == State.SetDefaults)
      {{
        Name = "{cls}";
        Calculate = Calculate.OnBarClose;
        IsUnmanaged = false;
        EntriesPerDirection = 1;
        IncludeCommission = true;
        IncludeTradeHistoryInBacktest = true;
        BarsRequiredToTrade = 60;
        IsExitOnSessionCloseStrategy = exitOnSessionClose;
        MaximumBarsLookBack = MaximumBarsLookBack.Infinite;
        Slippage = {slip};
        UseWalkForwardSchedule = {"true" if is_wf else "false"};
        OverrideAfterDate = 0;
        LongTemplateWindowIndex = {last_idx_l};
        ShortTemplateWindowIndex = {last_idx_s};
{entry_params_defaults_block}        LongProfitTarget = {final_pt_l};
        LongStopLoss = {final_sl_l};
        LongTrailStop = {final_tr_l};
        LongNBars = {final_nb_l};
        LongNBarsProfit = {final_nbp_l};
        LongMonthProfitTarget = {final_mpt_l};
        LongMonthStopLoss = {final_msl_l};
        ShortProfitTarget = {final_pt_s};
        ShortStopLoss = {final_sl_s};
        ShortTrailStop = {final_tr_s};
        ShortNBars = {final_nb_s};
        ShortNBarsProfit = {final_nbp_s};
        ShortMonthProfitTarget = {final_mpt_s};
        ShortMonthStopLoss = {final_msl_s};
        DailyProfitTarget = {final_dpt};
        DailyStopLoss = {final_dsl};
        _periodLockedLong = false;
        _periodLockedShort = false;
        lastMonthKey = 0;
        _periodRealizedLong = 0.0;
        _periodRealizedShort = 0.0;
        _lastCumProfit = 0.0;
        _dailyLocked = false;
        _lastDayKey = 0;
        _dailyRealized = 0.0;
        _lastDailyCumProfit = 0.0;
        _sessionLastDate = DateTime.MinValue;
        _sessionPrevDayClose = double.NaN;
        _sessionDayOpen = double.NaN;
        _sessionLastBar = -1;
      }}
      else if (State == State.Configure)
      {{
        IsExitOnSessionCloseStrategy = exitOnSessionClose;
        _warmupStartL = new DateTime[{n_win_l}];
        _startL = new DateTime[{n_win_l}];
        _endL   = new DateTime[{n_win_l}];
        _ptL    = new double[{n_win_l}];
        _slL    = new double[{n_win_l}];
        _trL    = new double[{n_win_l}];
        _nbL    = new int[{n_win_l}];
        _nbpL   = new int[{n_win_l}];
        _mptL   = new double[{n_win_l}];
        _mslL   = new double[{n_win_l}];
        _warmupStartS = new DateTime[{n_win_s}];
        _startS = new DateTime[{n_win_s}];
        _endS   = new DateTime[{n_win_s}];
        _ptS    = new double[{n_win_s}];
        _slS    = new double[{n_win_s}];
        _trS    = new double[{n_win_s}];
        _nbS    = new int[{n_win_s}];
        _nbpS   = new int[{n_win_s}];
        _mptS   = new double[{n_win_s}];
        _mslS   = new double[{n_win_s}];
        _sessionCloseTime = new TimeSpan({sc_h}, {sc_m}, 0);
{wf_config_block}
      }}{parity_dataloaded_block}
    }}
{parity_helpers_block}

    private void UpdateSessionDayState()
    {{
      if (CurrentBar <= _sessionLastBar) return;
      _sessionLastBar = CurrentBar;
      DateTime barDate = Time[0].Date;
      if (CurrentBar == 0)
      {{
        _sessionLastDate = barDate;
        _sessionDayOpen = Open[0];
        _sessionPrevDayClose = double.NaN;
      }}
      else if (barDate != _sessionLastDate)
      {{
        _sessionPrevDayClose = Close[1];
        _sessionDayOpen = Open[0];
        _sessionLastDate = barDate;
      }}
    }}

    private double CalcPrevDayClose()
    {{
      return _sessionPrevDayClose;
    }}

    private double CalcDayOpen()
    {{
      return _sessionDayOpen;
    }}

    private double CalcSessionGapPct()
    {{
      if (double.IsNaN(_sessionPrevDayClose) || Math.Abs(_sessionPrevDayClose) <= 1e-12) return 0.0;
      return ((_sessionDayOpen - _sessionPrevDayClose) / _sessionPrevDayClose) * 100.0;
    }}

    private double CalcGapFromPrevDayPct()
    {{
      if (double.IsNaN(_sessionPrevDayClose) || Math.Abs(_sessionPrevDayClose) <= 1e-12) return 0.0;
      return ((Close[0] - _sessionPrevDayClose) / _sessionPrevDayClose) * 100.0;
    }}

    private double CalcChoppinessIndex(int period)
    {{
      int p = Math.Max(2, period);
      if (CurrentBar < p) return 50.0;
      double trSum = 0.0;
      double hh = double.MinValue;
      double ll = double.MaxValue;
      for (int k = 0; k < p; k++)
      {{
        double hi = High[k];
        double lo = Low[k];
        double prevC = Close[k + 1];
        double tr = Math.Max(hi - lo, Math.Max(Math.Abs(hi - prevC), Math.Abs(lo - prevC)));
        trSum += tr;
        if (hi > hh) hh = hi;
        if (lo < ll) ll = lo;
      }}
      double span = hh - ll;
      if (span <= 1e-9 || trSum <= 1e-9) return 50.0;
      double ci = 100.0 * Math.Log10(trSum / span) / Math.Log10(p);
      return Math.Max(0.0, Math.Min(100.0, ci));
    }}

    private double CalcSessionVWAP(ISeries<double> priceSeries, int offset = 0)
    {{
      if (CurrentBar < offset) return priceSeries[0];
      DateTime sessDate = Time[offset].Date;
      double cumPV = 0.0;
      double cumV = 0.0;
      for (int k = offset; k <= CurrentBar; k++)
      {{
        if (Time[k].Date != sessDate) break;
        double vol = Math.Max(0.0, Volume[k]);
        cumPV += priceSeries[k] * vol;
        cumV += vol;
      }}
      return cumV > 1e-9 ? (cumPV / cumV) : priceSeries[offset];
    }}

    private double CalcSessionVWAPPrev(ISeries<double> priceSeries)
    {{
      return CalcSessionVWAP(priceSeries, 1);
    }}

    private double CalcLinearRegressionSlope(ISeries<double> priceSeries, int period, int barsAgo = 0)
    {{
      int p = Math.Max(2, period);
      barsAgo = Math.Max(0, barsAgo);
      if (CurrentBar < barsAgo + p - 1) return 0.0;
      double meanX = (p + 1.0) / 2.0;
      double varX = p * (p * p - 1.0) / 12.0;
      if (varX <= 0.0) return 0.0;
      double covXY = 0.0;
      for (int i = 0; i < p; i++)
      {{
        double x = p - i;
        double y = priceSeries[i + barsAgo];
        covXY += (x - meanX) * y;
      }}
      return covXY / varX;
    }}

    private double CalcLinearRegression(ISeries<double> priceSeries, int period, int barsAgo = 0)
    {{
      barsAgo = Math.Max(0, barsAgo);
      int safeBarsAgo = Math.Min(barsAgo, Math.Max(0, CurrentBar));
      if (period <= 1 || CurrentBar < barsAgo + period - 1) return priceSeries[safeBarsAgo];
      double slope = CalcLinearRegressionSlope(priceSeries, period, barsAgo);
      double sumY = 0.0;
      for (int i = 0; i < period; i++) sumY += priceSeries[i + barsAgo];
      return (sumY / period) + (slope * ((period - 1.0) / 2.0));
    }}

    private double CalcTimeSeriesForecast(ISeries<double> priceSeries, int period, int forecast = 1, int barsAgo = 0)
    {{
      barsAgo = Math.Max(0, barsAgo);
      int safeBarsAgo = Math.Min(barsAgo, Math.Max(0, CurrentBar));
      if (period <= 1 || CurrentBar < barsAgo + period - 1) return priceSeries[safeBarsAgo];
      double slope = CalcLinearRegressionSlope(priceSeries, period, barsAgo);
      double sumY = 0.0;
      for (int i = 0; i < period; i++) sumY += priceSeries[i + barsAgo];
      return (sumY / period) + (slope * (((period - 1.0) / 2.0) + forecast));
    }}

    private int ResolveWindowIndex(DateTime barTime, DateTime[] starts, DateTime[] ends, int fallbackIdx)
    {{
      DateTime d = barTime.Date;
      int barYmd = d.Year * 10000 + d.Month * 100 + d.Day;
      if (!UseWalkForwardSchedule || (OverrideAfterDate > 0 && barYmd >= OverrideAfterDate))
        return Math.Max(0, Math.Min(fallbackIdx, starts.Length - 1));
      if (starts.Length == 0 || d < starts[0])
        return -1;
      for (int i = 0; i < starts.Length; i++)
      {{
        bool inRange = wfBoundaryHalfOpen
          ? (d >= starts[i] && d < ends[i])
          : (d >= starts[i] && d <= ends[i]);
        if (inRange) return i;
      }}
      return starts.Length - 1;
    }}

    protected override void OnBarUpdate()
    {{
      UpdateSessionDayState();
{parity_onbar_call}      if (CurrentBar < BarsRequiredToTrade) return;

      // Track entry bar index on the actual fill bar (exact StratGenV3 / NT8 OnBarClose parity)
      if (Position.MarketPosition == MarketPosition.Flat)
        _entryBarIndex = -1;
      else if (_entryBarIndex < 0)
        _entryBarIndex = CurrentBar;

      // Monthly PnL tracking & lockout reset
      int monthKey = Time[0].Year * 100 + Time[0].Month;
      if (monthKey != lastMonthKey)
      {{
        lastMonthKey = monthKey;
        _periodLockedLong = false;
        _periodLockedShort = false;
        _periodRealizedLong = 0.0;
        _periodRealizedShort = 0.0;
        _lastCumProfit = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
      }}
      double curCum = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
      double deltaRealized = curCum - _lastCumProfit;
      if (Math.Abs(deltaRealized) > 1e-9)
      {{
        _periodRealizedLong += deltaRealized;
        _periodRealizedShort += deltaRealized;
        _lastCumProfit = curCum;
      }}

      // Daily PnL tracking & lockout reset (exact StratGen bar-close Daily Risk parity)
      int dayKey = Time[0].Year * 10000 + Time[0].Month * 100 + Time[0].Day;
      if (dayKey != _lastDayKey)
      {{
        _lastDayKey = dayKey;
        _dailyLocked = false;
        _dailyRealized = 0.0;
        _lastDailyCumProfit = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
      }}
      double curDailyCum = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
      double deltaDailyRealized = curDailyCum - _lastDailyCumProfit;
      if (Math.Abs(deltaDailyRealized) > 1e-9)
      {{
        _dailyRealized += deltaDailyRealized;
        _lastDailyCumProfit = curDailyCum;
      }}

      DateTime d = Time[0].Date;
      int barYmd = d.Year * 10000 + d.Month * 100 + d.Day;
      bool useLiveOverride = !UseWalkForwardSchedule || (OverrideAfterDate > 0 && barYmd >= OverrideAfterDate);

      // Match StratGen walk-forward semantics by flattening at each window boundary.
      bool windowFlattened = false;
      if (!useLiveOverride && Position.MarketPosition == MarketPosition.Long && _activeLong >= 0 && (wfBoundaryHalfOpen ? d >= _endL[_activeLong] : d > _endL[_activeLong]))
      {{
        ExitLong("WF Window End", "SG_Long");
        windowFlattened = true;
      }}
      if (!useLiveOverride && Position.MarketPosition == MarketPosition.Short && _activeShort >= 0 && (wfBoundaryHalfOpen ? d >= _endS[_activeShort] : d > _endS[_activeShort]))
      {{
        ExitShort("WF Window End", "SG_Short");
        windowFlattened = true;
      }}

      _activeLong = ResolveWindowIndex(Time[0], _startL, _endL, LongTemplateWindowIndex);
      _activeShort = ResolveWindowIndex(Time[0], _startS, _endS, ShortTemplateWindowIndex);
      if (windowFlattened) return;

      double actPtL = useLiveOverride ? LongProfitTarget : (_activeLong >= 0 ? _ptL[_activeLong] : 0.0);
      double actSlL = useLiveOverride ? LongStopLoss : (_activeLong >= 0 ? _slL[_activeLong] : 0.0);
      double actTrL = useLiveOverride ? LongTrailStop : (_activeLong >= 0 ? _trL[_activeLong] : 0.0);
      int actNbL = useLiveOverride ? LongNBars : (_activeLong >= 0 ? _nbL[_activeLong] : 0);
      int actNbpL = useLiveOverride ? LongNBarsProfit : (_activeLong >= 0 ? _nbpL[_activeLong] : 0);
      double actMptL = !useLiveOverride && _activeLong >= 0 && _mptL[_activeLong] > 0 ? _mptL[_activeLong] : LongMonthProfitTarget;
      double actMslL = !useLiveOverride && _activeLong >= 0 && _mslL[_activeLong] > 0 ? _mslL[_activeLong] : LongMonthStopLoss;

      double actPtS = useLiveOverride ? ShortProfitTarget : (_activeShort >= 0 ? _ptS[_activeShort] : 0.0);
      double actSlS = useLiveOverride ? ShortStopLoss : (_activeShort >= 0 ? _slS[_activeShort] : 0.0);
      double actTrS = useLiveOverride ? ShortTrailStop : (_activeShort >= 0 ? _trS[_activeShort] : 0.0);
      int actNbS = useLiveOverride ? ShortNBars : (_activeShort >= 0 ? _nbS[_activeShort] : 0);
      int actNbpS = useLiveOverride ? ShortNBarsProfit : (_activeShort >= 0 ? _nbpS[_activeShort] : 0);
      double actMptS = !useLiveOverride && _activeShort >= 0 && _mptS[_activeShort] > 0 ? _mptS[_activeShort] : ShortMonthProfitTarget;
      double actMslS = !useLiveOverride && _activeShort >= 0 && _mslS[_activeShort] > 0 ? _mslS[_activeShort] : ShortMonthStopLoss;

      if (sharePeriodicRiskAcrossSides)
      {{
        double sharedRealized = _periodRealizedLong + _periodRealizedShort;
        double sharedMpt = _activeLong >= 0 ? actMptL : actMptS;
        double sharedMsl = _activeLong >= 0 ? actMslL : actMslS;
        if (sharedMpt > 0 && sharedRealized >= sharedMpt) {{ _periodLockedLong = true; _periodLockedShort = true; }}
        if (sharedMsl > 0 && sharedRealized <= -sharedMsl) {{ _periodLockedLong = true; _periodLockedShort = true; }}
      }}
      else
      {{
        if (actMptL > 0 && _periodRealizedLong >= actMptL) _periodLockedLong = true;
        if (actMslL > 0 && _periodRealizedLong <= -actMslL) _periodLockedLong = true;
        if (actMptS > 0 && _periodRealizedShort >= actMptS) _periodLockedShort = true;
        if (actMslS > 0 && _periodRealizedShort <= -actMslS) _periodLockedShort = true;
      }}

      double actDpt = DailyProfitTarget;
      double actDsl = DailyStopLoss;
      if (actDpt > 0 && _dailyRealized >= actDpt) _dailyLocked = true;
      if (actDsl > 0 && _dailyRealized <= -actDsl) _dailyLocked = true;

      bool longEntrySignal = false, longExitSignal = false;
      bool shortEntrySignal = false, shortExitSignal = false;

{signal_eval_block}

      // Intraday session close flatten (e.g. 15:30)
      bool atSessionClose = exitOnSessionClose && Time[0].TimeOfDay >= _sessionCloseTime;
      if (atSessionClose)
      {{
        if (Position.MarketPosition == MarketPosition.Long) {{ ExitLong("SessionClose_BarClose", "SG_Long"); return; }}
        if (Position.MarketPosition == MarketPosition.Short) {{ ExitShort("SessionClose_BarClose", "SG_Short"); return; }}
        return;
      }}

      // Global Rule: Evaluate PT, SL, Trail, NBars, and Signal Exits strictly ON BAR CLOSE
      if (Position.MarketPosition == MarketPosition.Long)
      {{
        if (Close[0] > _peakFavPrice) _peakFavPrice = Close[0];
        double pct = (Close[0] - Position.AveragePrice) / Position.AveragePrice * 100.0;
        double curPnl = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
        double totalDayPnlL = _dailyRealized + curPnl;
        double totalMonthPnlL = (sharePeriodicRiskAcrossSides ? (_periodRealizedLong + _periodRealizedShort) : _periodRealizedLong) + curPnl;
        double trailDd = useCurrency
          ? (_peakFavPrice > 0 ? (_peakFavPrice - Close[0]) * Instrument.MasterInstrument.PointValue * Math.Abs(Position.Quantity) : 0.0)
          : (_peakFavPrice > 0 ? (_peakFavPrice - Close[0]) / _peakFavPrice * 100.0 : 0.0);
        int barsHeld = _entryBarIndex >= 0 ? (CurrentBar - _entryBarIndex) : 0;
        if (actDpt > 0 && totalDayPnlL >= actDpt) {{ _dailyLocked = true; ExitLong("DailyPT_BarClose", "SG_Long"); return; }}
        if (actDsl > 0 && totalDayPnlL <= -actDsl) {{ _dailyLocked = true; ExitLong("DailySL_BarClose", "SG_Long"); return; }}
        if (actMptL > 0 && totalMonthPnlL >= actMptL) {{ _periodLockedLong = true; if (sharePeriodicRiskAcrossSides) _periodLockedShort = true; ExitLong("MonthlyPT_BarClose", "SG_Long"); return; }}
        if (actMslL > 0 && totalMonthPnlL <= -actMslL) {{ _periodLockedLong = true; if (sharePeriodicRiskAcrossSides) _periodLockedShort = true; ExitLong("MonthlySL_BarClose", "SG_Long"); return; }}
        if (actSlL > 0 && (useCurrency ? curPnl <= -actSlL : pct <= -actSlL)) {{ ExitLong("SL_BarClose", "SG_Long"); return; }}
        if (actPtL > 0 && (useCurrency ? curPnl >= actPtL : pct >= actPtL)) {{ ExitLong("PT_BarClose", "SG_Long"); return; }}
        if (actTrL > 0 && trailDd >= actTrL) {{ ExitLong("Trail_BarClose", "SG_Long"); return; }}
        if (actNbL > 0 && barsHeld >= actNbL - 1) {{ ExitLong("NBars_BarClose", "SG_Long"); return; }}
        if (actNbpL > 0 && curPnl > 0 && barsHeld >= actNbpL - 1) {{ ExitLong("NBarsProfit_BarClose", "SG_Long"); return; }}
        if (longExitSignal) {{ ExitLong("SignalExit_BarClose", "SG_Long"); return; }}
        return;
      }}
      else if (Position.MarketPosition == MarketPosition.Short)
      {{
        if (Close[0] < _peakFavPrice) _peakFavPrice = Close[0];
        double pct = (Position.AveragePrice - Close[0]) / Position.AveragePrice * 100.0;
        double curPnl = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
        double totalDayPnlS = _dailyRealized + curPnl;
        double totalMonthPnlS = (sharePeriodicRiskAcrossSides ? (_periodRealizedLong + _periodRealizedShort) : _periodRealizedShort) + curPnl;
        double trailDd = useCurrency
          ? (_peakFavPrice > 0 ? (Close[0] - _peakFavPrice) * Instrument.MasterInstrument.PointValue * Math.Abs(Position.Quantity) : 0.0)
          : (_peakFavPrice > 0 ? (Close[0] - _peakFavPrice) / _peakFavPrice * 100.0 : 0.0);
        int barsHeld = _entryBarIndex >= 0 ? (CurrentBar - _entryBarIndex) : 0;
        if (actDpt > 0 && totalDayPnlS >= actDpt) {{ _dailyLocked = true; ExitShort("DailyPT_BarClose", "SG_Short"); return; }}
        if (actDsl > 0 && totalDayPnlS <= -actDsl) {{ _dailyLocked = true; ExitShort("DailySL_BarClose", "SG_Short"); return; }}
        if (actMptS > 0 && totalMonthPnlS >= actMptS) {{ _periodLockedShort = true; if (sharePeriodicRiskAcrossSides) _periodLockedLong = true; ExitShort("MonthlyPT_BarClose", "SG_Short"); return; }}
        if (actMslS > 0 && totalMonthPnlS <= -actMslS) {{ _periodLockedShort = true; if (sharePeriodicRiskAcrossSides) _periodLockedLong = true; ExitShort("MonthlySL_BarClose", "SG_Short"); return; }}
        if (actSlS > 0 && (useCurrency ? curPnl <= -actSlS : pct <= -actSlS)) {{ ExitShort("SL_BarClose", "SG_Short"); return; }}
        if (actPtS > 0 && (useCurrency ? curPnl >= actPtS : pct >= actPtS)) {{ ExitShort("PT_BarClose", "SG_Short"); return; }}
        if (actTrS > 0 && trailDd >= actTrS) {{ ExitShort("Trail_BarClose", "SG_Short"); return; }}
        if (actNbS > 0 && barsHeld >= actNbS - 1) {{ ExitShort("NBars_BarClose", "SG_Short"); return; }}
        if (actNbpS > 0 && curPnl > 0 && barsHeld >= actNbpS - 1) {{ ExitShort("NBarsProfit_BarClose", "SG_Short"); return; }}
        if (shortExitSignal) {{ ExitShort("SignalExit_BarClose", "SG_Short"); return; }}
        return;
      }}

      bool canEnterLong = (useLiveOverride || (_activeLong >= 0 && d >= _oosStartDateL)) && !_periodLockedLong && !_dailyLocked;
      bool canEnterShort = (useLiveOverride || (_activeShort >= 0 && d >= _oosStartDateS)) && !_periodLockedShort && !_dailyLocked;

      if (Position.MarketPosition == MarketPosition.Flat)
      {{
        if (canEnterLong && longEntrySignal)
        {{
          _peakFavPrice = Close[0];
          EnterLong(fixedPositionSize, "SG_Long");
        }}
        else if (canEnterShort && shortEntrySignal)
        {{
          _peakFavPrice = Close[0];
          EnterShort(fixedPositionSize, "SG_Short");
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
        "walkforward_windows_embedded": len(wins) if is_wf else 0,
        "optimizable_entry_params": [
            {"name": s["name"], "type": s["cs_type"], "default": s["default"]}
            for s in entry_param_specs
        ],
        "global_rules_embedded": {
            "calculate": "Calculate.OnBarClose",
            "slippage_ticks": slip,
            "round_trip_commission": settings.round_trip_commission,
            "boundary_mode": "HalfOpen",
            "exit_on_session_close": exit_sess,
            "session_close_time": sc_str if exit_sess else None,
            "daily_profit_target_dollars": final_dpt,
            "daily_stop_loss_dollars": final_dsl,
        },
        "code": code,
    }


# ---------------------------------------------------------------------------
# 2. QuantConnect LEAN (Python QCAlgorithm) — Backtest & Walk-Forward
# ---------------------------------------------------------------------------

def generate_python_code(
    strategy_name: Optional[str],
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
    timeframe: str = "Daily",
) -> Dict[str, Any]:
    """Generate a QuantConnect LEAN Python `QCAlgorithm` strategy for backtest or walk-forward execution."""
    cls = build_canonical_strategy_name(symbol, timeframe, rules, custom_name=strategy_name)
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
        if kind == "KELTNER_UPPER":
            m = float(args[1]) if len(args) > 1 else 2.0
            typical = (h[-p:] + l[-p:] + c[-p:]) / 3.0
            return float(np.mean(typical) + m * np.mean(h[-p:] - l[-p:]))
        if kind == "KELTNER_LOWER":
            m = float(args[1]) if len(args) > 1 else 2.0
            typical = (h[-p:] + l[-p:] + c[-p:]) / 3.0
            return float(np.mean(typical) - m * np.mean(h[-p:] - l[-p:]))
        if kind == "DONCHIAN_HIGH":
            return float(np.max(h[-p - 1:-1]))
        if kind == "DONCHIAN_LOW":
            return float(np.min(l[-p - 1:-1]))
        if kind == "RSI":
            n_c = len(c)
            if n_c <= p:
                return 50.0
            d = np.diff(c)
            up = np.zeros(n_c, dtype=float)
            dn = np.zeros(n_c, dtype=float)
            up[1:] = np.where(d > 0.0, d, 0.0)
            dn[1:] = np.where(d < 0.0, -d, 0.0)
            avg_u = float(np.mean(up[:p]))
            avg_d = float(np.mean(dn[:p]))
            pm1 = float(p - 1)
            inv_p = 1.0 / float(p)
            for idx_r in range(p, n_c):
                avg_u = (avg_u * pm1 + up[idx_r]) * inv_p
                avg_d = (avg_d * pm1 + dn[idx_r]) * inv_p
            if avg_d == 0.0:
                return 100.0 if avg_u > 0.0 else 50.0
            return float(100.0 - 100.0 / (1.0 + avg_u / avg_d))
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
        if kind == "SUPERTREND":
            p_st = max(1, int(args[0])) if len(args) >= 1 else 10
            m_st = float(args[1]) if len(args) >= 2 and float(args[1]) > 0 else 3.0
            n_b = len(c)
            alpha = 1.0 / p_st
            atr_v = h[0] - l[0]
            prev_u = 0.0
            prev_l = 0.0
            is_up = True
            st_val = c[-1]
            for i in range(n_b):
                tr_i = (h[i] - l[i]) if i == 0 else max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
                atr_v = tr_i if i == 0 else (alpha * tr_i + (1.0 - alpha) * atr_v)
                av = atr_v if i >= p_st - 1 else 0.0
                mid = 0.5 * (h[i] + l[i])
                bu = mid + m_st * av
                bl = mid - m_st * av
                fu = bu if (i == 0 or bu < prev_u or c[i - 1] > prev_u) else prev_u
                fl = bl if (i == 0 or bl > prev_l or c[i - 1] < prev_l) else prev_l
                if i > 0:
                    if is_up and c[i] < fl:
                        is_up = False
                    elif not is_up and c[i] > fu:
                        is_up = True
                st_val = fl if is_up else fu
                prev_u, prev_l = fu, fl
            return float(st_val)
        if kind == "PSAR":
            af_step = max(1e-4, float(args[0])) if len(args) >= 1 else 0.02
            af_max = max(af_step, float(args[1])) if len(args) >= 2 else 0.20
            is_up = True
            af = af_step
            ep = h[0]
            sar = l[0]
            for i in range(1, len(h)):
                sar = sar + af * (ep - sar)
                if is_up:
                    sar = min(sar, l[i - 1], l[i - 2]) if i >= 2 else min(sar, l[i - 1])
                    if l[i] < sar:
                        is_up, sar, ep, af = False, ep, l[i], af_step
                    elif h[i] > ep:
                        ep, af = h[i], min(af_max, af + af_step)
                else:
                    sar = max(sar, h[i - 1], h[i - 2]) if i >= 2 else max(sar, h[i - 1])
                    if h[i] > sar:
                        is_up, sar, ep, af = True, ep, h[i], af_step
                    elif l[i] < ep:
                        ep, af = l[i], min(af_max, af + af_step)
            return float(sar)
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
    strategy_name: Optional[str],
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
    timeframe: str = "Daily",
) -> Dict[str, Any]:
    cls = build_canonical_strategy_name(symbol, timeframe, rules, custom_name=strategy_name)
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
    strategy_name: Optional[str],
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
    timeframe: str = "Daily",
) -> Dict[str, Any]:
    """Generate TradeStation EasyLanguage (`.els`) strategy code for backtest or walk-forward deployment."""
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
        timeframe=timeframe,
    )


def generate_multicharts_code(
    strategy_name: Optional[str],
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    mode: str = "backtest",
    wfo_windows: Optional[List[Dict[str, Any]]] = None,
    timeframe: str = "Daily",
) -> Dict[str, Any]:
    """Generate MultiCharts PowerLanguage (`.pla`) strategy code for backtest or walk-forward deployment."""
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
        timeframe=timeframe,
    )
