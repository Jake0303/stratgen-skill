"""StratGenV3 Desktop AI Copilot Parity: Multi-Rule Strategy Discovery & Top-N Continuous Walk-Forward."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import (
    TradeRecord,
    compute_performance_metrics,
    extract_goal_metric_value,
    is_lower_better_goal_metric,
    prepare_backtest_context,
    run_bar_close_backtest,
)
from stratgen_skill.engine.indicators import evaluate_rule, mirror_rule_to_short
from stratgen_skill.engine.walkforward import replay_single_position_long_short, run_walkforward

__all__ = [
    "build_atomic_signal_rules",
    "build_dollar_grid",
    "generate_candidate_rule_sets",
    "discover_strategies",
    "run_top_n_walkforward",
]


_VALID_PRICE_SOURCES = {"Open", "High", "Low", "Close", "Typical", "Median", "Weighted"}


def _canonical_signal_key(name: str) -> str:
    k = name.strip().upper().replace("_", "").replace("-", "").replace(" ", "")
    alias = {
        "CHOP": "CHOPPINESSINDEX",
        "CI": "CHOPPINESSINDEX",
        "CHOPPINESSINDEX": "CHOPPINESSINDEX",
        "SESSIONVWAP": "VWAP",
        "VWAP": "VWAP",
        "VOLUMEROC": "VROC",
        "VROC": "VROC",
        "RSI": "RSI",
        "SMA": "SMA",
        "EMA": "EMA",
        "WMA": "WMA",
        "HMA": "HMA",
        "ZLEMA": "ZLEMA",
        "KAMA": "KAMA",
        "PSAR": "PSAR",
        "PARABOLICSAR": "PSAR",
        "SUPERTREND": "SUPERTREND",
        "CCI": "CCI",
        "MFI": "MFI",
        "MONEYFLOWINDEX": "MFI",
        "ADX": "ADX",
        "HURST": "HURST",
        "ZSCORE": "ZSCORE",
        "KELTNER": "KELTNER",
        "KELTNERUPPER": "KELTNER",
        "KELTNERLOWER": "KELTNER",
        "KELTNERMIDDLE": "KELTNER",
        "BOLLINGER": "BB",
        "BB": "BB",
        "BBUPPER": "BB",
        "BBLOWER": "BB",
        "DONCHIAN": "DONCHIAN",
        "DONCHIANHIGH": "DONCHIAN",
        "DONCHIANMID": "DONCHIAN",
        "DONCHIANLOW": "DONCHIAN",
        "VWAPSTDDEV": "VWAPSTDDEV",
        "VWAPUPPERSTDDEV": "VWAPSTDDEV",
        "VWAPLOWERSTDDEV": "VWAPSTDDEV",
        "PIVOT": "PIVOT",
        "PIVOTPOINT": "PIVOT",
        "PIVOTS": "PIVOT",
        "MACD": "MACD",
        "MACDSIGNAL": "MACDSIGNAL",
        "MACDHIST": "MACDHIST",
        "MACDDIFF": "MACDHIST",
        "MOM": "MOM",
        "ROC": "ROC",
        "STOCHK": "STOCHK",
        "STOCHD": "STOCHD",
        "ATR": "ATR",
        "GAP": "GAP",
        "GAPUP": "GAP",
        "GAPDOWN": "GAP",
        "CONSECUTIVE": "CONSECUTIVE",
        "CONSECUTIVEHIGHERCLOSES": "CONSECUTIVE",
        "CONSECUTIVELOWERCLOSES": "CONSECUTIVE",
        "LINEARREGRESSION": "LINEARREGRESSION",
        "LINREG": "LINEARREGRESSION",
        "MLR": "LINEARREGRESSION",
        "TIMESERIESFORECAST": "TIMESERIESFORECAST",
        "TSF": "TIMESERIESFORECAST",
        "FORECAST": "TIMESERIESFORECAST",
        "LINEARREGRESSIONSLOPE": "LINEARREGRESSIONSLOPE",
        "LRS": "LINEARREGRESSIONSLOPE",
        # Bar geometry & OHLC4 & Price Action
        "BARRANGE": "BARRANGE",
        "BARRANGEPERCENT": "BARRANGE",
        "BODYPERCENT": "CANDLEBODY",
        "CANDLEBODY": "CANDLEBODY",
        "BULLISHBODYPERCENT": "CANDLEBODY",
        "BEARISHBODYPERCENT": "CANDLEBODY",
        "WICK": "WICK",
        "WICKPERCENT": "WICK",
        "UPPERWICK": "WICK",
        "LOWERWICK": "WICK",
        "UPPERWICKPERCENT": "WICK",
        "LOWERWICKPERCENT": "WICK",
        "OHLC": "OHLC",
        "OHLC4": "OHLC",
        "PREVCLOSE": "PRICEACTION",
        "PREVOHLC": "PRICEACTION",
        "PRICEACTION": "PRICEACTION",
        "VOLUME": "VOLUME",
        "VOLUMESURGE": "VOLUME",
        # Elliott Wave & Support/Resistance
        "ELLIOTTWAVE": "ELLIOTTWAVE",
        "EW": "ELLIOTTWAVE",
        "ELLIOTTWAVERETRACE": "ELLIOTTWAVE",
        "ELLIOTTWAVEIMPULSE": "ELLIOTTWAVE",
        "ELLIOTTWAVEIMPULSEEXPANSION": "ELLIOTTWAVE",
        "ELLIOTTWAVECOMPRESSION": "ELLIOTTWAVE",
        "ELLIOTTWAVECORRECTIVECOMPRESSION": "ELLIOTTWAVE",
        "SUPPORT": "SUPPORTRESISTANCE",
        "RESISTANCE": "SUPPORTRESISTANCE",
        "SUPPORTRESISTANCE": "SUPPORTRESISTANCE",
        "SR": "SUPPORTRESISTANCE",
        "FIBPIVOT": "FIBPIVOT",
        "FIBPIVOTPOINT": "FIBPIVOT",
        # Candlestick patterns (group + individual)
        "CANDLESTICK": "CANDLESTICK",
        "CANDLESTICKS": "CANDLESTICK",
        "DOJI": "DOJI",
        "HAMMER": "HAMMER",
        "INVERTEDHAMMER": "INVERTEDHAMMER",
        "HANGINGMAN": "HANGINGMAN",
        "SHOOTINGSTAR": "SHOOTINGSTAR",
        "MORNINGSTAR": "MORNINGSTAR",
        "EVENINGSTAR": "EVENINGSTAR",
        "DARKCLOUDCOVER": "DARKCLOUDCOVER",
        "PIERCINGLINE": "PIERCINGLINE",
        "THREEWHITESOLDIERS": "THREEWHITESOLDIERS",
        "THREEBLACKCROWS": "THREEBLACKCROWS",
        "STICKSANDWICH": "STICKSANDWICH",
        "UPSIDEGAPTWOCROWS": "UPSIDEGAPTWOCROWS",
        # Structural chart patterns (group + individual)
        "CHARTPATTERN": "CHARTPATTERN",
        "CHARTPATTERNS": "CHARTPATTERN",
        "BREAKAWAYGAP": "BREAKAWAYGAP",
        "CONSOLIDATION": "CONSOLIDATION",
        "FLATBASE": "FLATBASE",
        "DOUBLEBOTTOM": "DOUBLEBOTTOM",
        "CUPANDHANDLE": "CUPANDHANDLE",
        "HEADANDSHOULDERS": "HEADANDSHOULDERS",
        # Periodic returns, Calendar & Macro
        "YTD": "YTD",
        "QTD": "QTD",
        "MTD": "MTD",
        "PERIODRETURN": "YTD",
        "DAYOFWEEK": "DAYOFWEEK",
        "MONTH": "MONTH",
        "QUARTER": "QUARTER",
        "HOUR": "HOUR",
        "CALENDAR": "DAYOFWEEK",
        "MACRO": "MACRO",
        "ISOPEXREPORT": "ISOPEXREPORT",
        "ISJOBS": "ISJOBS",
        "ISOILEIACRUDEREPORT": "ISOILEIACRUDEREPORT",
        "ISNATGASEIASTORAGEREPORT": "ISNATGASEIASTORAGEREPORT",
        "ISCPI": "ISCPI",
        "ISPPI": "ISPPI",
        "ISISM": "ISISM",
        "ISHOUSING": "ISHOUSING",
        "ISHOLIDAY": "ISHOLIDAY",
    }
    return alias.get(k, k)


def build_atomic_signal_rules(signal_name: str, price_source: str = "Close") -> List[Dict[str, Any]]:
    """
    Build paired Desktop-parity atomic conditions for a given signal family respecting `price_source`,
    including optional `{p}` WFO templates and parameter grids for per-window WFO re-optimization.
    """
    px = price_source if price_source in _VALID_PRICE_SOURCES else "Close"
    prev_px = f"Prev{px}" if px in ("Open", "High", "Low", "Close") else "PrevClose"
    key = _canonical_signal_key(signal_name)

    def _item(
        tag: str,
        l_expr: str,
        s_expr: str,
        l_tpl: Optional[str] = None,
        s_tpl: Optional[str] = None,
        l_grid: Optional[List[Any]] = None,
        s_grid: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "tag": tag,
            "long": l_expr,
            "short": s_expr,
            "long_tpl": l_tpl or l_expr,
            "short_tpl": s_tpl or s_expr,
            "long_grid": l_grid,
            "short_grid": s_grid,
        }

    if key == "CHOPPINESSINDEX":
        return [
            _item("CHOP14_Trend38", "ChoppinessIndex(14) < 38.2", "ChoppinessIndex(14) < 38.2",
                  "ChoppinessIndex(14) < {p}", "ChoppinessIndex(14) < {p}", [38.2, 45.0], [38.2, 45.0]),
            _item("CHOP14_CrossTrend38", "CrossBelow(ChoppinessIndex(14), 38.2)", "CrossBelow(ChoppinessIndex(14), 38.2)",
                  "CrossBelow(ChoppinessIndex(14), {p})", "CrossBelow(ChoppinessIndex(14), {p})", [38.2, 50.0], [38.2, 50.0]),
            _item("CHOP14_Chop62", "ChoppinessIndex(14) > 61.8", "ChoppinessIndex(14) > 61.8",
                  "ChoppinessIndex(14) > {p}", "ChoppinessIndex(14) > {p}", [55.0, 61.8], [55.0, 61.8]),
            _item("CHOP14_CrossChop62", "CrossAbove(ChoppinessIndex(14), 61.8)", "CrossAbove(ChoppinessIndex(14), 61.8)",
                  "CrossAbove(ChoppinessIndex(14), {p})", "CrossAbove(ChoppinessIndex(14), {p})", [55.0, 61.8], [55.0, 61.8]),
        ]
    if key == "VWAP":
        return [
            _item(
                f"VWAP_CrossUp_{px}",
                f"{px} > VWAP() && {prev_px}1 < VWAP()",
                f"{px} < VWAP() && {prev_px}1 > VWAP()",
                f"{px} > VWAP() && {prev_px}{{p}} < VWAP()",
                f"{px} < VWAP() && {prev_px}{{p}} > VWAP()",
                [1, 3],
                [1, 3],
            ),
            _item(
                f"VWAP_CrossRev_{px}",
                f"{px} < VWAP() && {prev_px}1 > VWAP()",
                f"{px} > VWAP() && {prev_px}1 < VWAP()",
                f"{px} < VWAP() && {prev_px}{{p}} > VWAP()",
                f"{px} > VWAP() && {prev_px}{{p}} < VWAP()",
                [1, 3],
                [1, 3],
            ),
            _item(f"VWAP_Above_{px}", f"{px} > VWAP()", f"{px} < VWAP()"),
            _item(f"VWAP_Below_{px}", f"{px} < VWAP()", f"{px} > VWAP()"),
        ]
    if key == "RSI":
        return [
            _item("RSI14_Mom75", "RSI(14) > 75", "RSI(14) < 25",
                  "RSI(14) > {p}", "RSI(14) < {p}", [70, 75], [25, 30]),
            _item("RSI14_Ext25", "RSI(14) < 25", "RSI(14) > 75",
                  "RSI(14) < {p}", "RSI(14) > {p}", [20, 25], [75, 80]),
            _item("RSI14_CrossUp25", "CrossAbove(RSI(14), 25)", "CrossAbove(RSI(14), 25)",
                  "CrossAbove(RSI(14), {p})", "CrossAbove(RSI(14), {p})", [25, 75], [25, 75]),
            _item("RSI14_CrossDn75", "CrossBelow(RSI(14), 75)", "CrossBelow(RSI(14), 75)",
                  "CrossBelow(RSI(14), {p})", "CrossBelow(RSI(14), {p})", [25, 75], [25, 75]),
        ]
    if key == "VROC":
        return [
            _item("VROC14_CrossDn", "CrossBelow(VROC(14), -50)", "CrossBelow(VROC(14), -50)",
                  "CrossBelow(VROC(14), {p})", "CrossBelow(VROC(14), {p})", [-50, 0, 50], [-50, 0, 50]),
            _item("VROC14_CrossUp", "CrossAbove(VROC(14), 50)", "CrossAbove(VROC(14), 50)",
                  "CrossAbove(VROC(14), {p})", "CrossAbove(VROC(14), {p})", [-50, 0, 50], [-50, 0, 50]),
            _item("VROC14_Surge50", "VROC(14) > 50", "VROC(14) > 50",
                  "VROC(14) > {p}", "VROC(14) > {p}", [50, 100], [50, 100]),
            _item("VROC14_DryUp", "VROC(14) < -50", "VROC(14) < -50",
                  "VROC(14) < {p}", "VROC(14) < {p}", [-50, 0], [-50, 0]),
        ]
    if key in ("SMA", "EMA", "WMA", "HMA", "ZLEMA"):
        fn = key
        ind = f"{fn}({px}, 20)" if px != "Close" else f"{fn}(20)"
        return [
            _item(f"{fn}20_Above", f"{px} > {ind}", f"{px} < {ind}"),
            _item(f"{fn}20_Cross", f"CrossAbove({px}, {ind})", f"CrossBelow({px}, {ind})"),
        ]
    if key == "KAMA":
        ind = f"KAMA({px}, 10)" if px != "Close" else "KAMA(10)"
        ind_tpl = f"KAMA({px}, {{p}})" if px != "Close" else "KAMA({p})"
        return [
            _item("KAMA_Above", f"{px} > {ind}", f"{px} < {ind}",
                  f"{px} > {ind_tpl}", f"{px} < {ind_tpl}", [10, 20, 30], [10, 20, 30]),
            _item("KAMA_Cross", f"CrossAbove({px}, {ind})", f"CrossBelow({px}, {ind})",
                  f"CrossAbove({px}, {ind_tpl})", f"CrossBelow({px}, {ind_tpl})", [10, 20, 30], [10, 20, 30]),
        ]
    if key == "PSAR":
        return [
            _item("PSAR_Cross", f"CrossAbove({px}, PSAR())", f"CrossBelow({px}, PSAR())"),
            _item("PSAR_Trend", f"{px} > PSAR()", f"{px} < PSAR()"),
        ]
    if key == "SUPERTREND":
        return [
            _item("SuperTrend_Bull", f"{px} > SuperTrend(10, 3.0)", f"{px} < SuperTrend(10, 3.0)",
                  f"{px} > SuperTrend({{p}}, 3.0)", f"{px} < SuperTrend({{p}}, 3.0)", [7, 10, 14, 20], [7, 10, 14, 20]),
            _item("SuperTrend_Cross", f"CrossAbove({px}, SuperTrend(10, 3.0))", f"CrossBelow({px}, SuperTrend(10, 3.0))",
                  f"CrossAbove({px}, SuperTrend({{p}}, 3.0))", f"CrossBelow({px}, SuperTrend({{p}}, 3.0))", [7, 10, 14, 20], [7, 10, 14, 20]),
        ]
    if key == "CCI":
        return [
            _item("CCI_MR", "CCI(20) < -100", "CCI(20) > 100",
                  "CCI(20) < {p}", "CCI(20) > {p}", [-150, -100], [100, 150]),
            _item("CCI_Break", "CrossAbove(CCI(20), 100)", "CrossBelow(CCI(20), -100)",
                  "CrossAbove(CCI(20), {p})", "CrossBelow(CCI(20), {p})", [50, 100], [-100, -50]),
        ]
    if key == "MFI":
        return [
            _item("MFI_MR", "MFI(14) < 20", "MFI(14) > 80",
                  "MFI(14) < {p}", "MFI(14) > {p}", [20, 30], [70, 80]),
            _item("MFI_Cross", "CrossAbove(MFI(14), 20)", "CrossBelow(MFI(14), 80)",
                  "CrossAbove(MFI(14), {p})", "CrossBelow(MFI(14), {p})", [20, 30], [70, 80]),
        ]
    if key == "ADX":
        return [
            _item("ADX_Trend", "ADX(14) > 25", "ADX(14) > 25",
                  "ADX(14) > {p}", "ADX(14) > {p}", [20, 25, 30], [20, 25, 30]),
            _item("ADX_Quiet", "ADX(14) < 20", "ADX(14) < 20",
                  "ADX(14) < {p}", "ADX(14) < {p}", [15, 20, 25], [15, 20, 25]),
        ]
    if key == "HURST":
        return [
            _item("Hurst_Trend", "Hurst(20) > 0.55", "Hurst(20) > 0.55",
                  "Hurst(20) > {p}", "Hurst(20) > {p}", [0.5, 0.55, 0.6], [0.5, 0.55, 0.6]),
            _item("Hurst_MR", "Hurst(20) < 0.45", "Hurst(20) < 0.45",
                  "Hurst(20) < {p}", "Hurst(20) < {p}", [0.4, 0.45, 0.5], [0.4, 0.45, 0.5]),
        ]
    if key == "VWAPSTDDEV":
        return [
            _item("VWAPStdDev_Break", f"CrossAbove({px}, VWAPUpperStdDev(2.0))", f"CrossBelow({px}, VWAPLowerStdDev(2.0))",
                  f"CrossAbove({px}, VWAPUpperStdDev({{p}}))", f"CrossBelow({px}, VWAPLowerStdDev({{p}}))", [1.0, 2.0], [1.0, 2.0]),
            _item("VWAPStdDev_MR", f"{px} < VWAPLowerStdDev(2.0)", f"{px} > VWAPUpperStdDev(2.0)",
                  f"{px} < VWAPLowerStdDev({{p}})", f"{px} > VWAPUpperStdDev({{p}})", [1.0, 2.0], [1.0, 2.0]),
        ]
    if key == "PIVOT":
        return [
            _item("Pivot_Above", f"{px} > PivotPoint()", f"{px} < PivotPoint()"),
            _item("Pivot_R1S1_Break", f"{px} > PivotPointR1()", f"{px} < PivotPointS1()"),
            _item("Pivot_R1S1_MR", f"{px} < PivotPointS1()", f"{px} > PivotPointR1()"),
        ]
    if key == "MACDSIGNAL":
        m = f"MACD({px}, 12, 26, 9)" if px != "Close" else "MACD(12, 26, 9)"
        ms = f"MACDSignal({px}, 12, 26, 9)" if px != "Close" else "MACDSignal(12, 26, 9)"
        return [
            _item("MACD_CrossSig", f"CrossAbove({m}, {ms})", f"CrossBelow({m}, {ms})"),
            _item("MACD_AboveSig", f"{m} > {ms}", f"{m} < {ms}"),
        ]
    if key == "MACDHIST":
        mh = f"MACDHist({px}, 12, 26, 9)" if px != "Close" else "MACDHist(12, 26, 9)"
        return [
            _item("MACDHist_Pos", f"{mh} > 0", f"{mh} < 0"),
            _item("MACDHist_Cross0", f"CrossAbove({mh}, 0)", f"CrossBelow({mh}, 0)"),
        ]
    if key == "STOCHD":
        return [
            _item("StochD_OS", "STOCH_D(14, 3) < 25", "STOCH_D(14, 3) > 75",
                  "STOCH_D(14, 3) < {p}", "STOCH_D(14, 3) > {p}", [20, 25], [75, 80]),
            _item("StochKD_Cross", "CrossAbove(STOCH_K(14), STOCH_D(14, 3))", "CrossBelow(STOCH_K(14), STOCH_D(14, 3))"),
        ]
    if key == "GAP":
        return [
            _item("Gap_Mom", "GapUp(0.5) > 0", "GapDown(0.5) > 0",
                  "GapUp({p}) > 0", "GapDown({p}) > 0", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
            _item("Gap_Fade", "GapDown(0.5) > 0", "GapUp(0.5) > 0",
                  "GapDown({p}) > 0", "GapUp({p}) > 0", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
        ]
    if key == "CONSECUTIVE":
        return [
            _item("Consec_Mom", "ConsecutiveHigherCloses(3) > 0", "ConsecutiveLowerCloses(3) > 0",
                  "ConsecutiveHigherCloses({p}) > 0", "ConsecutiveLowerCloses({p}) > 0", [2, 3, 4], [2, 3, 4]),
            _item("Consec_MR", "ConsecutiveLowerCloses(3) > 0", "ConsecutiveHigherCloses(3) > 0",
                  "ConsecutiveLowerCloses({p}) > 0", "ConsecutiveHigherCloses({p}) > 0", [2, 3, 4], [2, 3, 4]),
        ]
    if key == "ZSCORE":
        z = f"ZSCORE({px}, 20)" if px != "Close" else "ZSCORE(20)"
        return [
            _item("ZSCORE_MR", f"{z} < -1.5", f"{z} > 1.5"),
            _item("ZSCORE_Mom", f"{z} > 1.0", f"{z} < -1.0"),
        ]
    if key == "KELTNER":
        return [
            _item("Keltner_Break", f"CrossAbove({px}, KeltnerUpper(20, 2.0))", f"CrossBelow({px}, KeltnerLower(20, 2.0))"),
            _item("Keltner_MR", f"{px} < KeltnerLower(20, 2.0)", f"{px} > KeltnerUpper(20, 2.0)"),
        ]
    if key == "BB":
        up = f"BB_UPPER({px}, 20, 2.0)" if px != "Close" else "BB_UPPER(20, 2.0)"
        mid = f"BB_MID({px}, 20)" if px != "Close" else "BB_MID(20)"
        lo = f"BB_LOWER({px}, 20, 2.0)" if px != "Close" else "BB_LOWER(20, 2.0)"
        return [
            _item("BB_MR", f"{px} < {lo}", f"{px} > {up}"),
            _item("BB_Break", f"{px} > {up}", f"{px} < {lo}"),
            _item("BB_MidCross", f"CrossAbove({px}, {mid})", f"CrossBelow({px}, {mid})"),
        ]
    if key == "DONCHIAN":
        return [
            _item("Donchian_Break", f"{px} > DONCHIAN_HIGH(20)", f"{px} < DONCHIAN_LOW(20)",
                  f"{px} > DONCHIAN_HIGH({{p}})", f"{px} < DONCHIAN_LOW({{p}})", [10, 20, 30], [10, 20, 30]),
            _item("Donchian_MidCross", f"CrossAbove({px}, DONCHIAN_MID(20))", f"CrossBelow({px}, DONCHIAN_MID(20))",
                  f"CrossAbove({px}, DONCHIAN_MID({{p}}))", f"CrossBelow({px}, DONCHIAN_MID({{p}}))", [10, 20, 30], [10, 20, 30]),
        ]
    if key == "MACD":
        m = f"MACD({px}, 12, 26, 9)" if px != "Close" else "MACD(12, 26, 9)"
        return [_item("MACD_Pos", f"{m} > 0", f"{m} < 0")]
    if key == "MOM":
        m = f"MOM({px}, 10)" if px != "Close" else "MOM(10)"
        return [_item("MOM_Pos", f"{m} > 0", f"{m} < 0")]
    if key == "ROC":
        r = f"ROC({px}, 10)" if px != "Close" else "ROC(10)"
        return [_item("ROC_Pos", f"{r} > 0", f"{r} < 0")]
    if key == "STOCHK":
        return [_item("StochK_OS", "STOCH_K(14) < 25", "STOCH_K(14) > 75")]
    if key == "ATR":
        return [_item("ATR_Exp", "ATR(14) > ATR(28)", "ATR(14) > ATR(28)")]
    if key == "LINEARREGRESSION":
        lr = f"LinearRegression({px}, 14)" if px != "Close" else "LinearRegression(14)"
        lr_tpl = f"LinearRegression({px}, {{p}})" if px != "Close" else "LinearRegression({p})"
        return [
            _item("LinReg_CrossUp", f"CrossAbove({px}, {lr})", f"CrossBelow({px}, {lr})",
                  f"CrossAbove({px}, {lr_tpl})", f"CrossBelow({px}, {lr_tpl})", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("LinReg_CrossMR", f"CrossBelow({px}, {lr})", f"CrossAbove({px}, {lr})",
                  f"CrossBelow({px}, {lr_tpl})", f"CrossAbove({px}, {lr_tpl})", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("LinReg_Above", f"{px} > {lr}", f"{px} < {lr}",
                  f"{px} > {lr_tpl}", f"{px} < {lr_tpl}", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("LinReg_Below", f"{px} < {lr}", f"{px} > {lr}",
                  f"{px} < {lr_tpl}", f"{px} > {lr_tpl}", [10, 14, 20, 30], [10, 14, 20, 30]),
        ]
    if key == "TIMESERIESFORECAST":
        tsf = f"TimeSeriesForecast({px}, 14)" if px != "Close" else "TimeSeriesForecast(14)"
        tsf_tpl = f"TimeSeriesForecast({px}, {{p}})" if px != "Close" else "TimeSeriesForecast({p})"
        return [
            _item("TSF_CrossUp", f"CrossAbove({px}, {tsf})", f"CrossBelow({px}, {tsf})",
                  f"CrossAbove({px}, {tsf_tpl})", f"CrossBelow({px}, {tsf_tpl})", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("TSF_CrossMR", f"CrossBelow({px}, {tsf})", f"CrossAbove({px}, {tsf})",
                  f"CrossBelow({px}, {tsf_tpl})", f"CrossAbove({px}, {tsf_tpl})", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("TSF_Above", f"{px} > {tsf}", f"{px} < {tsf}",
                  f"{px} > {tsf_tpl}", f"{px} < {tsf_tpl}", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("TSF_Below", f"{px} < {tsf}", f"{px} > {tsf}",
                  f"{px} < {tsf_tpl}", f"{px} > {tsf_tpl}", [10, 14, 20, 30], [10, 14, 20, 30]),
        ]
    if key == "LINEARREGRESSIONSLOPE":
        lrs = f"LinearRegressionSlope({px}, 14)" if px != "Close" else "LinearRegressionSlope(14)"
        lrs_tpl = f"LinearRegressionSlope({px}, {{p}})" if px != "Close" else "LinearRegressionSlope({p})"
        return [
            _item("LRS_Pos", f"{lrs} > 0", f"{lrs} < 0",
                  f"{lrs_tpl} > 0", f"{lrs_tpl} < 0", [10, 14, 20, 30], [10, 14, 20, 30]),
            _item("LRS_CrossPos", f"CrossAbove({lrs}, 0)", f"CrossBelow({lrs}, 0)",
                  f"CrossAbove({lrs_tpl}, 0)", f"CrossBelow({lrs_tpl}, 0)", [10, 14, 20, 30], [10, 14, 20, 30]),
        ]
    if key == "FIBPIVOT":
        return [
            _item("FibPivot_Break", f"{px} > FibR1()", f"{px} < FibS1()"),
            _item("FibPivot_MR", f"{px} < FibS1()", f"{px} > FibR1()"),
        ]
    if key == "ELLIOTTWAVE":
        return [
            _item("EW_Retrace382", f"{px} > ElliottWaveBullishRetrace382(20)", f"{px} < ElliottWaveBearishRetrace382(20)",
                  f"{px} > ElliottWaveBullishRetrace382({{p}})", f"{px} < ElliottWaveBearishRetrace382({{p}})", [14, 20, 30], [14, 20, 30]),
            _item("EW_Retrace618", f"{px} > ElliottWaveBullishRetrace618(20)", f"{px} < ElliottWaveBearishRetrace618(20)",
                  f"{px} > ElliottWaveBullishRetrace618({{p}})", f"{px} < ElliottWaveBearishRetrace618({{p}})", [14, 20, 30], [14, 20, 30]),
            _item("EW_Impulse", "ElliottWaveImpulseExpansion(20) > 0", "ElliottWaveImpulseExpansion(20) > 0",
                  "ElliottWaveImpulseExpansion({p}) > 0", "ElliottWaveImpulseExpansion({p}) > 0", [10, 20, 30], [10, 20, 30]),
            _item("EW_Compression", "ElliottWaveCorrectiveCompression(20) > 0", "ElliottWaveCorrectiveCompression(20) > 0",
                  "ElliottWaveCorrectiveCompression({p}) > 0", "ElliottWaveCorrectiveCompression({p}) > 0", [10, 20, 30], [10, 20, 30]),
        ]
    if key == "SUPPORTRESISTANCE":
        return [
            _item("SR_Break", f"CrossAbove({px}, Resistance(20))", f"CrossBelow({px}, Support(20))",
                  f"CrossAbove({px}, Resistance({{p}}))", f"CrossBelow({px}, Support({{p}}))", [10, 20, 30], [10, 20, 30]),
            _item("SR_Bounce", f"CrossAbove({px}, Support(20))", f"CrossBelow({px}, Resistance(20))",
                  f"CrossAbove({px}, Support({{p}}))", f"CrossBelow({px}, Resistance({{p}}))", [10, 20, 30], [10, 20, 30]),
        ]
    if key == "BARRANGE":
        return [
            _item("BarRange_Exp", "BarRangePercent() > 1.0", "BarRangePercent() > 1.0",
                  "BarRangePercent() > {p}", "BarRangePercent() > {p}", [0.5, 1.0, 1.5, 2.0], [0.5, 1.0, 1.5, 2.0]),
            _item("BarRange_Quiet", "BarRangePercent() < 0.75", "BarRangePercent() < 0.75",
                  "BarRangePercent() < {p}", "BarRangePercent() < {p}", [0.5, 0.75, 1.0], [0.5, 0.75, 1.0]),
        ]
    if key == "CANDLEBODY":
        return [
            _item("Body_Mom", "BullishBodyPercent() > 0.5", "BearishBodyPercent() > 0.5",
                  "BullishBodyPercent() > {p}", "BearishBodyPercent() > {p}", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
            _item("Body_Rev", "BearishBodyPercent() > 0.5", "BullishBodyPercent() > 0.5",
                  "BearishBodyPercent() > {p}", "BullishBodyPercent() > {p}", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
        ]
    if key == "WICK":
        return [
            _item("Wick_Reversal", "LowerWickPercent() > 0.5", "UpperWickPercent() > 0.5",
                  "LowerWickPercent() > {p}", "UpperWickPercent() > {p}", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
            _item("Wick_Exhaustion", "UpperWickPercent() > 0.5", "LowerWickPercent() > 0.5",
                  "UpperWickPercent() > {p}", "LowerWickPercent() > {p}", [0.25, 0.5, 1.0], [0.25, 0.5, 1.0]),
        ]
    if key == "OHLC":
        return [
            _item("OHLC_Above", f"{px} > OHLC", f"{px} < OHLC"),
            _item("OHLC_Cross", f"CrossAbove({px}, OHLC)", f"CrossBelow({px}, OHLC)"),
        ]
    if key == "PRICEACTION":
        return [
            _item("PrevClose_Mom", f"{px} > PrevClose1", f"{px} < PrevClose1"),
            _item("PrevRange_Break", f"{px} > PrevHigh1", f"{px} < PrevLow1"),
        ]
    if key == "VOLUME":
        return [
            _item("Vol_Up", "Volume > PrevVolume1", "Volume > PrevVolume1"),
            _item("Vol_AboveAvg", "Volume > SMA(Volume, 20)", "Volume > SMA(Volume, 20)"),
        ]
    if key == "CANDLESTICK":
        return [
            _item("Candle_HammerStar", "Hammer() > 0", "ShootingStar() > 0"),
            _item("Candle_MorningEvening", "MorningStar() > 0", "EveningStar() > 0"),
            _item("Candle_PiercingCloud", "PiercingLine() > 0", "DarkCloudCover() > 0"),
            _item("Candle_SoldiersCrows", "ThreeWhiteSoldiers() > 0", "ThreeBlackCrows() > 0"),
        ]
    if key in (
        "DOJI", "HAMMER", "INVERTEDHAMMER", "HANGINGMAN", "SHOOTINGSTAR",
        "MORNINGSTAR", "EVENINGSTAR", "DARKCLOUDCOVER", "PIERCINGLINE",
        "THREEWHITESOLDIERS", "THREEBLACKCROWS", "STICKSANDWICH", "UPSIDEGAPTWOCROWS",
    ):
        paired = {
            "DOJI": ("Doji()", "Doji()"),
            "HAMMER": ("Hammer()", "ShootingStar()"),
            "INVERTEDHAMMER": ("InvertedHammer()", "HangingMan()"),
            "HANGINGMAN": ("Hammer()", "HangingMan()"),
            "SHOOTINGSTAR": ("Hammer()", "ShootingStar()"),
            "MORNINGSTAR": ("MorningStar()", "EveningStar()"),
            "EVENINGSTAR": ("MorningStar()", "EveningStar()"),
            "DARKCLOUDCOVER": ("PiercingLine()", "DarkCloudCover()"),
            "PIERCINGLINE": ("PiercingLine()", "DarkCloudCover()"),
            "THREEWHITESOLDIERS": ("ThreeWhiteSoldiers()", "ThreeBlackCrows()"),
            "THREEBLACKCROWS": ("ThreeWhiteSoldiers()", "ThreeBlackCrows()"),
            "STICKSANDWICH": ("StickSandwich()", "UpsideGapTwoCrows()"),
            "UPSIDEGAPTWOCROWS": ("StickSandwich()", "UpsideGapTwoCrows()"),
        }
        lf, sf = paired[key]
        return [_item(f"Candle_{key}", f"{lf} > 0", f"{sf} > 0")]
    if key == "CHARTPATTERN":
        return [
            _item("Pattern_BreakawayGap", "BreakawayGap() > 0", "BreakawayGap() > 0"),
            _item("Pattern_Consolidation", "Consolidation(10) > 0", "Consolidation(10) > 0"),
            _item("Pattern_FlatBase", "FlatBase(15) > 0", "FlatBase(15) > 0"),
            _item("Pattern_DoubleBottomHS", "DoubleBottom(20) > 0", "HeadAndShoulders(20) > 0"),
        ]
    if key in ("BREAKAWAYGAP", "CONSOLIDATION", "FLATBASE", "DOUBLEBOTTOM", "CUPANDHANDLE", "HEADANDSHOULDERS"):
        pat_map = {
            "BREAKAWAYGAP": ("BreakawayGap()", "BreakawayGap()"),
            "CONSOLIDATION": ("Consolidation(10)", "Consolidation(10)"),
            "FLATBASE": ("FlatBase(15)", "FlatBase(15)"),
            "DOUBLEBOTTOM": ("DoubleBottom(20)", "HeadAndShoulders(20)"),
            "CUPANDHANDLE": ("CupAndHandle(30)", "HeadAndShoulders(20)"),
            "HEADANDSHOULDERS": ("DoubleBottom(20)", "HeadAndShoulders(20)"),
        }
        lf, sf = pat_map[key]
        return [_item(f"Pattern_{key}", f"{lf} > 0", f"{sf} > 0")]
    if key in ("YTD", "QTD", "MTD"):
        return [
            _item(f"{key}_Pos", f"{key}() > 0", f"{key}() < 0",
                  f"{key}() > {{p}}", f"{key}() < {{p}}", [0.0, 2.0, 5.0], [0.0, -2.0, -5.0]),
            _item(f"{key}_MR", f"{key}() < -2.0", f"{key}() > 2.0",
                  f"{key}() < {{p}}", f"{key}() > {{p}}", [-5.0, -2.0], [2.0, 5.0]),
        ]
    if key == "DAYOFWEEK":
        return [
            _item("DayOfWeek_Mon", "DayOfWeek == Monday", "DayOfWeek == Monday"),
            _item("DayOfWeek_Fri", "DayOfWeek == Friday", "DayOfWeek == Friday"),
        ]
    if key == "MONTH":
        return [
            _item("Month_Q4", "Month >= October", "Month >= October"),
            _item("Month_Jan", "Month == January", "Month == January"),
        ]
    if key == "QUARTER":
        return [
            _item("Quarter_Q4", "Quarter == 4", "Quarter == 4"),
            _item("Quarter_Q1", "Quarter == 1", "Quarter == 1"),
        ]
    if key == "HOUR":
        return [
            _item("Hour_Morning", "Hour >= 9 && Hour < 12", "Hour >= 9 && Hour < 12"),
            _item("Hour_Afternoon", "Hour >= 13 && Hour < 16", "Hour >= 13 && Hour < 16"),
        ]
    if key == "MACRO":
        return [
            _item("Macro_OPEX", "IsOPEXReport() > 0", "IsOPEXReport() > 0"),
            _item("Macro_Jobs", "IsJobs() > 0", "IsJobs() > 0"),
            _item("Macro_EIAOil", "IsOilEIACrudeReport() > 0", "IsOilEIACrudeReport() > 0"),
            _item("Macro_EIANatGas", "IsNatGasEIAStorageReport() > 0", "IsNatGasEIAStorageReport() > 0"),
        ]
    if key in (
        "ISOPEXREPORT", "ISJOBS", "ISOILEIACRUDEREPORT", "ISNATGASEIASTORAGEREPORT",
        "ISCPI", "ISPPI", "ISISM", "ISHOUSING", "ISHOLIDAY",
    ):
        fn_map = {
            "ISOPEXREPORT": "IsOPEXReport",
            "ISJOBS": "IsJobs",
            "ISOILEIACRUDEREPORT": "IsOilEIACrudeReport",
            "ISNATGASEIASTORAGEREPORT": "IsNatGasEIAStorageReport",
            "ISCPI": "IsCPI",
            "ISPPI": "IsPPI",
            "ISISM": "IsISM",
            "ISHOUSING": "IsHousing",
            "ISHOLIDAY": "IsHoliday",
        }
        fn = fn_map[key]
        return [_item(f"Macro_{fn}", f"{fn}() > 0", f"{fn}() > 0")]
    return []


def build_dollar_grid(
    explicit_grid: Optional[List[float]] = None,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    step_val: Optional[float] = None,
    default: Optional[List[float]] = None,
) -> List[float]:
    """Build a dollar SL/PT sweep grid from either an explicit list or min/max/step."""
    if explicit_grid:
        return [float(x) for x in explicit_grid if float(x) > 0]
    if min_val is not None and max_val is not None:
        step = float(step_val) if (step_val is not None and float(step_val) > 0) else 500.0
        vals: List[float] = []
        cur = float(min_val)
        hi = float(max_val) + 1e-9
        while cur <= hi and len(vals) < 100:
            vals.append(round(cur, 4))
            cur += step
        if vals:
            return vals
    return list(default or [500.0, 1000.0, 1500.0, 2000.0])


def generate_candidate_rule_sets(
    entry_signals: List[str],
    price_source: str = "Close",
    entry_rule_count: int = 2,
    direction: str = "Both",
    exit_signals: Optional[List[str]] = None,
    exit_rule_count: int = 1,
    max_rule_combinations: int = 120,
) -> List[Dict[str, Any]]:
    """
    Generate multi-rule candidate strategy definitions combining `entry_rule_count` distinct signal families.
    Interleaves candidates round-robin across all signal-family pairs so every signal pair is evenly covered.
    When `exit_signals` is empty, indicator exits are disabled (None). When multiple `exit_signals` are
    provided, builds multi-exit combinations across all exit signal families (Desktop NumExitRules parity).
    """
    rule_count = max(1, min(3, int(entry_rule_count)))
    ex_rule_count = max(1, min(3, int(exit_rule_count)))
    dir_norm = (direction or "Both").strip().lower()

    # Collect atomic rule lists per unique signal family
    seen_keys: List[str] = []
    family_atoms: Dict[str, List[Dict[str, Any]]] = {}
    for sig in entry_signals:
        k = _canonical_signal_key(sig)
        if k not in family_atoms:
            atoms = build_atomic_signal_rules(sig, price_source=price_source)
            if atoms:
                seen_keys.append(k)
                family_atoms[k] = atoms

    if not seen_keys:
        raise ValueError(f"No supported entry signals found in: {entry_signals}")

    eff_count = min(rule_count, len(seen_keys))

    # Multi-signal / multi-rule indicator exits (Desktop NumExitRules parity)
    exit_variants: List[Tuple[str, Optional[str], Optional[str]]] = [("", None, None)]
    if exit_signals:
        ex_seen: List[str] = []
        ex_fam_atoms: Dict[str, List[Dict[str, Any]]] = {}
        for esig in exit_signals:
            ek = _canonical_signal_key(esig)
            if ek not in ex_fam_atoms:
                eatoms = build_atomic_signal_rules(esig, price_source=price_source)
                if eatoms:
                    ex_seen.append(ek)
                    ex_fam_atoms[ek] = eatoms
        if ex_seen:
            eff_ex_count = min(ex_rule_count, len(ex_seen))
            built_exits: List[Tuple[str, Optional[str], Optional[str]]] = []
            for efam_combo in combinations(ex_seen, eff_ex_count):
                e_combos: List[List[Dict[str, Any]]] = [[]]
                for efam in efam_combo:
                    nxt: List[List[Dict[str, Any]]] = []
                    # Take up to 2 representative atoms per exit family to keep combinatorial explosion bounded
                    for pref in e_combos:
                        for ea in ex_fam_atoms[efam][:2]:
                            nxt.append(pref + [ea])
                    e_combos = nxt
                for echosen in e_combos:
                    etag = "__".join(c["tag"] for c in echosen)
                    # Exit long on short-side reversal condition, exit short on long-side reversal condition
                    lex = " && ".join(f"({c['short']})" for c in echosen) if len(echosen) > 1 else echosen[0]["short"]
                    sex = " && ".join(f"({c['long']})" for c in echosen) if len(echosen) > 1 else echosen[0]["long"]
                    built_exits.append((etag, lex, sex))
            if built_exits:
                exit_variants = built_exits[:8]

    # Build per-family-pair buckets, then interleave round-robin so every pair is covered
    buckets: List[List[Dict[str, Any]]] = []
    for fam_combo in combinations(seen_keys, eff_count):
        combos: List[List[Dict[str, Any]]] = [[]]
        for fam in fam_combo:
            next_combos: List[List[Dict[str, Any]]] = []
            for prefix in combos:
                for atom in family_atoms[fam]:
                    next_combos.append(prefix + [atom])
            combos = next_combos

        bucket: List[Dict[str, Any]] = []
        for chosen in combos:
            tags = [c["tag"] for c in chosen]
            long_expr = " && ".join(f"({c['long']})" for c in chosen) if len(chosen) > 1 else chosen[0]["long"]
            short_expr = " && ".join(f"({c['short']})" for c in chosen) if len(chosen) > 1 else chosen[0]["short"]

            # Build parameterized {p1}/{p2} WFO templates for per-window re-optimization (Desktop parity)
            l_tpl_parts: List[str] = []
            s_tpl_parts: List[str] = []
            l_grids: List[Optional[List[Any]]] = [None, None]
            s_grids: List[Optional[List[Any]]] = [None, None]
            for slot_idx, c in enumerate(chosen):
                p_tok = "{p1}" if slot_idx == 0 else ("{p2}" if slot_idx == 1 else "")
                lt = c["long_tpl"].replace("{p}", p_tok) if (p_tok and "{p}" in c["long_tpl"]) else c["long"]
                st = c["short_tpl"].replace("{p}", p_tok) if (p_tok and "{p}" in c["short_tpl"]) else c["short"]
                l_tpl_parts.append(f"({lt})" if len(chosen) > 1 else lt)
                s_tpl_parts.append(f"({st})" if len(chosen) > 1 else st)
                if slot_idx < 2:
                    l_grids[slot_idx] = c["long_grid"]
                    s_grids[slot_idx] = c["short_grid"]

            long_tpl = " && ".join(l_tpl_parts)
            short_tpl = " && ".join(s_tpl_parts)

            for ex_tag, ex_l, ex_s in exit_variants:
                if dir_norm == "long":
                    short_expr_final = None
                    long_expr_final = long_expr
                    long_tpl_final, short_tpl_final = long_tpl, None
                    l_exit, s_exit = ex_l, None
                elif dir_norm == "short":
                    long_expr_final = None
                    short_expr_final = short_expr
                    long_tpl_final, short_tpl_final = None, short_tpl
                    l_exit, s_exit = None, ex_s
                else:
                    long_expr_final = long_expr
                    short_expr_final = short_expr
                    long_tpl_final, short_tpl_final = long_tpl, short_tpl
                    l_exit, s_exit = ex_l, ex_s

                cand_id = "__".join(tags) + (f"__EXIT_{ex_tag}" if ex_tag else "")
                bucket.append(
                    {
                        "candidate_id": cand_id,
                        "signals_used": list(fam_combo),
                        "price_source": price_source,
                        "long_entry_expression": long_expr_final,
                        "short_entry_expression": short_expr_final,
                        "long_exit_expression": l_exit,
                        "short_exit_expression": s_exit,
                        "wfo_long_template": long_tpl_final,
                        "wfo_short_template": short_tpl_final,
                        "wfo_long_p1_grid": l_grids[0],
                        "wfo_long_p2_grid": l_grids[1],
                        "wfo_short_p1_grid": s_grids[0],
                        "wfo_short_p2_grid": s_grids[1],
                    }
                )
        if bucket:
            buckets.append(bucket)

    candidates: List[Dict[str, Any]] = []
    max_b = max((len(b) for b in buckets), default=0)
    for idx in range(max_b):
        for b in buckets:
            if idx < len(b):
                candidates.append(b[idx])
                if len(candidates) >= max_rule_combinations:
                    return candidates
    return candidates


def discover_strategies(
    df: pd.DataFrame,
    symbol: str,
    entry_signals: List[str],
    settings: Optional[StratGenSettings] = None,
    custom_signals: Optional[Dict[str, str]] = None,
    price_source: str = "Close",
    entry_rule_count: int = 2,
    exit_signals: Optional[List[str]] = None,
    exit_rule_count: int = 1,
    direction: str = "Both",
    sl_dollars_grid: Optional[List[float]] = None,
    pt_dollars_grid: Optional[List[float]] = None,
    sl_grid: Optional[List[float]] = None,
    pt_grid: Optional[List[float]] = None,
    trailing_stop_dollars_grid: Optional[List[float]] = None,
    trailing_stop_pct_grid: Optional[List[float]] = None,
    max_hold_bars_grid: Optional[List[int]] = None,
    max_hold_bars_in_profit_grid: Optional[List[int]] = None,
    monthly_sl_dollars_grid: Optional[List[float]] = None,
    monthly_pt_dollars_grid: Optional[List[float]] = None,
    periodic_risk_period: Optional[str] = None,
    disable_regular_sl: bool = False,
    disable_regular_pt: bool = False,
    min_ret_dd: float = 2.0,
    goal_metric: Optional[str] = None,
    goal_value: Optional[float] = None,
    max_dd_dollars: Optional[float] = None,
    max_dd_pct: Optional[float] = None,
    top_n: int = 10,
    max_rule_combinations: int = 120,
    min_trades: int = 5,
    time_budget_seconds: float = 120.0,
) -> Dict[str, Any]:
    """
    StratGenV3 Desktop Strategy Discovery Engine:
    Generates multi-rule candidates from `entry_signals` using `price_source`, caches atomic
    clause arrays once per DataFrame slice, sweeps SL/PT grids using the compiled Numba
    fast path under strict Global Execution Rules (plus optional intraday session close),
    and returns the top-N strategies ranked by pass gate, Ret/DD, and PnL.
    """
    t_start = time.perf_counter()
    cfg = deepcopy(settings or StratGenSettings())
    if periodic_risk_period:
        cfg.periodic_risk_period = periodic_risk_period
    eff_goal_metric = str(goal_metric or getattr(cfg, "goal_metric", "RetDD") or "RetDD")
    eff_goal_value = goal_value if goal_value is not None else getattr(cfg, "goal_value", None)
    lower_is_better = is_lower_better_goal_metric(eff_goal_metric)
    candidates = generate_candidate_rule_sets(
        entry_signals=entry_signals,
        price_source=price_source,
        entry_rule_count=entry_rule_count,
        direction=direction,
        exit_signals=exit_signals,
        exit_rule_count=exit_rule_count,
        max_rule_combinations=max_rule_combinations,
    )

    use_monthly_grid = bool(monthly_sl_dollars_grid or monthly_pt_dollars_grid)
    has_explicit_regular = bool(sl_dollars_grid or pt_dollars_grid or sl_grid or pt_grid)
    eff_disable_sl = bool(disable_regular_sl or (use_monthly_grid and not has_explicit_regular))
    eff_disable_pt = bool(disable_regular_pt or (use_monthly_grid and not has_explicit_regular))

    use_currency = bool(sl_dollars_grid or pt_dollars_grid or (use_monthly_grid and eff_disable_sl and eff_disable_pt))
    if eff_disable_sl:
        sl_vals: List[Optional[float]] = [None]
    elif use_currency:
        sl_vals = [float(x) for x in (sl_dollars_grid or [500.0, 1000.0, 1500.0, 2000.0])]
    else:
        sl_vals = [float(x) for x in (sl_grid or [1.0, 1.5, 2.0])]

    if eff_disable_pt:
        pt_vals: List[Optional[float]] = [None]
    elif use_currency:
        pt_vals = [float(x) for x in (pt_dollars_grid or [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0])]
    else:
        pt_vals = [float(x) for x in (pt_grid or [2.0, 3.0, 4.0])]

    msl_vals: List[Optional[float]] = (
        [float(x) for x in monthly_sl_dollars_grid]
        if monthly_sl_dollars_grid
        else [getattr(cfg, "monthly_stop_loss_dollars", None)]
    )
    mpt_vals: List[Optional[float]] = (
        [float(x) for x in monthly_pt_dollars_grid]
        if monthly_pt_dollars_grid
        else [getattr(cfg, "monthly_profit_target_dollars", None)]
    )
    tr_usd_vals: List[Optional[float]] = (
        [float(x) for x in trailing_stop_dollars_grid]
        if trailing_stop_dollars_grid
        else [getattr(cfg, "trailing_stop_dollars", None)]
    )
    tr_pct_vals: List[Optional[float]] = (
        [float(x) for x in trailing_stop_pct_grid]
        if trailing_stop_pct_grid
        else [getattr(cfg, "trailing_stop_pct", None)]
    )
    mh_vals: List[Optional[int]] = (
        [int(x) for x in max_hold_bars_grid]
        if max_hold_bars_grid
        else [getattr(cfg, "max_hold_bars", None)]
    )
    mhp_vals: List[Optional[int]] = (
        [int(x) for x in max_hold_bars_in_profit_grid]
        if max_hold_bars_in_profit_grid
        else [getattr(cfg, "max_hold_bars_in_profit", None)]
    )

    n_bars = len(df)
    bt_ctx = prepare_backtest_context(df)
    clause_cache: Dict[str, np.ndarray] = {}
    zeros_bool = np.zeros(n_bars, dtype=bool)

    def _split_top_level_and(expr_str: str) -> List[str]:
        parts: List[str] = []
        depth = 0
        start = 0
        i = 0
        L = len(expr_str)
        while i < L:
            ch = expr_str[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and ch == "&" and i + 1 < L and expr_str[i + 1] == "&":
                parts.append(expr_str[start:i].strip())
                i += 2
                start = i
                continue
            i += 1
        parts.append(expr_str[start:].strip())
        return [p for p in parts if p]

    def _strip_outer_parens(s: str) -> str:
        s = s.strip()
        while s.startswith("(") and s.endswith(")"):
            depth = 0
            balanced = True
            for idx_c, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx_c < len(s) - 1:
                        balanced = False
                        break
            if balanced and depth == 0:
                s = s[1:-1].strip()
            else:
                break
        return s

    def _eval_cached(expr: Optional[str]) -> np.ndarray:
        if not expr:
            return zeros_bool
        if expr in clause_cache:
            return clause_cache[expr]
        parts = _split_top_level_and(expr)
        if len(parts) > 1:
            acc = None
            for part in parts:
                clean = _strip_outer_parens(part)
                if clean not in clause_cache:
                    clause_cache[clean] = evaluate_rule(df, clean, custom_signals)
                acc = clause_cache[clean] if acc is None else np.logical_and(acc, clause_cache[clean])
            clause_cache[expr] = acc if acc is not None else zeros_bool
            return clause_cache[expr]
        clause_cache[expr] = evaluate_rule(df, expr, custom_signals)
        return clause_cache[expr]

    all_ranked: List[Dict[str, Any]] = []
    all_long_ranked: List[Dict[str, Any]] = []
    all_short_ranked: List[Dict[str, Any]] = []
    total_backtests = 0
    budget_reached = False
    track_separate_ls = (direction or "Both").strip().lower() == "both"

    def _sweep_variant(
        cand_id: str,
        sigs_used: List[str],
        l_ent: Optional[str],
        s_ent: Optional[str],
        l_ext: Optional[str],
        s_ext: Optional[str],
        precomp_map: Dict[str, np.ndarray],
        wfo_meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        nonlocal total_backtests
        best_item: Optional[Dict[str, Any]] = None
        best_key = (-1, -1e9, -1e9)
        for sl in sl_vals:
            for pt in pt_vals:
                for msl in msl_vals:
                    for mpt in mpt_vals:
                      for tr_u in tr_usd_vals:
                        for tr_p in tr_pct_vals:
                          for mh in mh_vals:
                            for mhp in mhp_vals:
                                trial_cfg = deepcopy(cfg)
                                if use_currency:
                                    trial_cfg.stop_loss_pct = None
                                    trial_cfg.profit_target_pct = None
                                    trial_cfg.stop_loss_dollars = sl
                                    trial_cfg.profit_target_dollars = pt
                                else:
                                    trial_cfg.stop_loss_dollars = None
                                    trial_cfg.profit_target_dollars = None
                                    trial_cfg.stop_loss_pct = sl
                                    trial_cfg.profit_target_pct = pt
                                trial_cfg.monthly_stop_loss_dollars = msl
                                trial_cfg.monthly_profit_target_dollars = mpt
                                trial_cfg.trailing_stop_dollars = tr_u
                                trial_cfg.trailing_stop_pct = tr_p
                                trial_cfg.max_hold_bars = mh
                                trial_cfg.max_hold_bars_in_profit = mhp

                                res = run_bar_close_backtest(
                                    df=df,
                                    symbol=symbol,
                                    long_entry_expr=l_ent,
                                    short_entry_expr=s_ent,
                                    long_exit_expr=l_ext,
                                    short_exit_expr=s_ext,
                                    settings=trial_cfg,
                                    custom_signals=custom_signals,
                                    is_oos=False,
                                    min_ret_dd_override=min_ret_dd,
                                    max_dd_pct_override=max_dd_pct,
                                    max_dd_dollars_override=max_dd_dollars,
                                    precomputed_signals=precomp_map,
                                    precomputed_context=bt_ctx,
                                    metrics_only=True,
                                )
                                total_backtests += 1
                                m = res["metrics"]
                                enough_trades = m["trades_count"] >= min_trades
                                gm_val = extract_goal_metric_value(m, eff_goal_metric)
                                if eff_goal_metric.strip().lower() == "retdd" and eff_goal_value is None:
                                    passed = bool(m["passed_gate"] and enough_trades)
                                else:
                                    thresh = float(eff_goal_value) if eff_goal_value is not None else float(min_ret_dd)
                                    goal_ok = (gm_val <= thresh) if lower_is_better else (gm_val >= thresh)
                                    dd_ok = True
                                    if max_dd_dollars is not None and float(max_dd_dollars) > 0:
                                        dd_ok = float(m["max_drawdown"]) < float(max_dd_dollars)
                                    elif max_dd_pct is not None and float(max_dd_pct) > 0:
                                        dd_ok = float(m["max_drawdown_pct"]) <= float(max_dd_pct)
                                    passed = bool(goal_ok and dd_ok and enough_trades)
                                score = (-gm_val if lower_is_better else gm_val) if enough_trades else -1e9
                                rank_key = (
                                    1 if passed else 0,
                                    float(score),
                                    float(m["net_profit"]) if enough_trades else -1e9,
                                )
                                if rank_key > best_key:
                                    best_key = rank_key
                                    best_item = {
                                        "symbol": symbol.upper(),
                                        "candidate_id": cand_id,
                                        "signals_used": sigs_used,
                                        "price_source": price_source,
                                        "rules": {
                                            "long_entry": l_ent,
                                            "short_entry": s_ent,
                                            "long_exit": l_ext,
                                            "short_exit": s_ext,
                                        },
                                        "risk_mode": "currency" if use_currency else "percent",
                                        "stop_loss_dollars": sl if use_currency else None,
                                        "profit_target_dollars": pt if use_currency else None,
                                        "stop_loss_pct": None if use_currency else sl,
                                        "profit_target_pct": None if use_currency else pt,
                                        "trailing_stop_dollars": tr_u,
                                        "trailing_stop_pct": tr_p,
                                        "max_hold_bars": mh,
                                        "max_hold_bars_in_profit": mhp,
                                        "periodic_risk_period": trial_cfg.periodic_risk_period,
                                        "monthly_stop_loss_dollars": msl,
                                        "monthly_profit_target_dollars": mpt,
                                        "passed_gate": passed,
                                        "metrics": {k: v for k, v in m.items() if k not in ("equity_curve", "daily_pnl")},
                                        "wfo_template": wfo_meta or {},
                                        "_best_cfg": trial_cfg,
                                        "_precomp": precomp_map,
                                    }
        return best_item

    for cand in candidates:
        if time_budget_seconds > 0 and (time.perf_counter() - t_start) >= time_budget_seconds and all_ranked:
            budget_reached = True
            break

        l_ent = cand["long_entry_expression"]
        s_ent = cand["short_entry_expression"]
        l_ext = cand["long_exit_expression"]
        s_ext = cand["short_exit_expression"]

        precomp = {
            "long_entries": _eval_cached(l_ent),
            "short_entries": _eval_cached(s_ent),
            "long_exits": _eval_cached(l_ext),
            "short_exits": _eval_cached(s_ext),
        }

        wfo_meta_both = {
            "long_entry": cand.get("wfo_long_template"),
            "short_entry": cand.get("wfo_short_template"),
            "p1_grid": cand.get("wfo_long_p1_grid") if cand.get("wfo_long_p1_grid") == cand.get("wfo_short_p1_grid") else None,
            "p2_grid": cand.get("wfo_long_p2_grid") if cand.get("wfo_long_p2_grid") == cand.get("wfo_short_p2_grid") else None,
        }
        wfo_meta_long = {
            "long_entry": cand.get("wfo_long_template"),
            "short_entry": None,
            "p1_grid": cand.get("wfo_long_p1_grid"),
            "p2_grid": cand.get("wfo_long_p2_grid"),
        }
        wfo_meta_short = {
            "long_entry": None,
            "short_entry": cand.get("wfo_short_template"),
            "p1_grid": cand.get("wfo_short_p1_grid"),
            "p2_grid": cand.get("wfo_short_p2_grid"),
        }

        best_for_cand = _sweep_variant(
            cand["candidate_id"], cand["signals_used"], l_ent, s_ent, l_ext, s_ext, precomp, wfo_meta=wfo_meta_both
        )
        if best_for_cand is not None:
            all_ranked.append(best_for_cand)

        if track_separate_ls:
            if l_ent:
                precomp_l = {
                    "long_entries": precomp["long_entries"],
                    "short_entries": zeros_bool,
                    "long_exits": precomp["long_exits"],
                    "short_exits": zeros_bool,
                }
                best_l = _sweep_variant(
                    cand["candidate_id"], cand["signals_used"], l_ent, None, l_ext, None, precomp_l, wfo_meta=wfo_meta_long
                )
                if best_l is not None:
                    best_l.pop("_best_cfg", None)
                    best_l.pop("_precomp", None)
                    all_long_ranked.append(best_l)
            if s_ent:
                precomp_s = {
                    "long_entries": zeros_bool,
                    "short_entries": precomp["short_entries"],
                    "long_exits": zeros_bool,
                    "short_exits": precomp["short_exits"],
                }
                best_s = _sweep_variant(
                    cand["candidate_id"], cand["signals_used"], None, s_ent, None, s_ext, precomp_s, wfo_meta=wfo_meta_short
                )
                if best_s is not None:
                    best_s.pop("_best_cfg", None)
                    best_s.pop("_precomp", None)
                    all_short_ranked.append(best_s)

    def _sort_key(x: Dict[str, Any]):
        return (1 if x["passed_gate"] else 0, float(x["metrics"]["ret_dd"]), float(x["metrics"]["net_profit"]))

    all_ranked.sort(key=_sort_key, reverse=True)
    all_long_ranked.sort(key=_sort_key, reverse=True)
    all_short_ranked.sort(key=_sort_key, reverse=True)

    k_top = max(1, int(top_n))
    top_k = all_ranked[:k_top]
    top_long_k = all_long_ranked[:k_top]
    top_short_k = all_short_ranked[:k_top]
    # Materialize full TradeRecord backtest only for the #1 ranked winner
    if top_k:
        winner = top_k[0]
        w_rules = winner["rules"]
        full_bt = run_bar_close_backtest(
            df=df,
            symbol=symbol,
            long_entry_expr=w_rules["long_entry"],
            short_entry_expr=w_rules["short_entry"],
            long_exit_expr=w_rules["long_exit"],
            short_exit_expr=w_rules["short_exit"],
            settings=winner["_best_cfg"],
            custom_signals=custom_signals,
            is_oos=False,
            min_ret_dd_override=min_ret_dd,
            max_dd_pct_override=max_dd_pct,
            max_dd_dollars_override=max_dd_dollars,
            precomputed_signals=winner["_precomp"],
            precomputed_context=bt_ctx,
            metrics_only=False,
        )
        winner["_full_backtest"] = full_bt
        winner["metrics"] = {k: v for k, v in full_bt["metrics"].items() if k not in ("equity_curve", "daily_pnl")}
    for item in top_k:
        item.pop("_best_cfg", None)
        item.pop("_precomp", None)

    passing_count = sum(1 for x in all_ranked if x["passed_gate"])

    return {
        "symbol": symbol.upper(),
        "start_date": str(df["Date"].iloc[0])[:10],
        "end_date": str(df["Date"].iloc[-1])[:10],
        "bars": n_bars,
        "entry_signals": entry_signals,
        "exit_signals": exit_signals or [],
        "price_source": price_source,
        "entry_rule_count": entry_rule_count,
        "direction": direction,
        "risk_mode": "currency" if use_currency else "percent",
        "sl_grid_tested": sl_vals,
        "pt_grid_tested": pt_vals,
        "monthly_sl_grid_tested": msl_vals if use_monthly_grid else [],
        "monthly_pt_grid_tested": mpt_vals if use_monthly_grid else [],
        "rule_combinations_tested": len(all_ranked),
        "total_backtests_evaluated": total_backtests,
        "passing_candidates_count": passing_count,
        "passing_long_candidates_count": sum(1 for x in all_long_ranked if x["passed_gate"]),
        "passing_short_candidates_count": sum(1 for x in all_short_ranked if x["passed_gate"]),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "time_budget_reached": budget_reached,
        "top_strategies": top_k,
        "top_long_strategies": top_long_k,
        "top_short_strategies": top_short_k,
    }


def run_top_n_walkforward(
    df: pd.DataFrame,
    symbol: str,
    candidates: List[Dict[str, Any]],
    settings: Optional[StratGenSettings] = None,
    custom_signals: Optional[Dict[str, str]] = None,
    start_date: Optional[str] = None,
    is_days: Optional[int] = 1095,
    oos_days: Optional[int] = 365,
    windows: int = 6,
    in_sample_ratio: float = 0.70,
    reserve_blind_holdout_months: int = 0,
    sl_dollars_grid: Optional[List[float]] = None,
    pt_dollars_grid: Optional[List[float]] = None,
    sl_grid: Optional[List[float]] = None,
    pt_grid: Optional[List[float]] = None,
    monthly_sl_dollars_grid: Optional[List[float]] = None,
    monthly_pt_dollars_grid: Optional[List[float]] = None,
    disable_regular_sl: bool = False,
    disable_regular_pt: bool = False,
    min_ret_dd: Optional[float] = None,
    max_dd_pct: Optional[float] = None,
    max_dd_dollars: Optional[float] = None,
    top_n: int = 10,
    auto_retry_separate_long_short: bool = True,
    long_candidates: Optional[List[Dict[str, Any]]] = None,
    short_candidates: Optional[List[Dict[str, Any]]] = None,
    dfs_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """
    Run continuous rolling Walk-Forward Analysis across the top-N discovered strategies
    and rank them by stitched OOS pass gate, Ret/DD, and Net Profit.

    StratGenV3 Desktop Parity: When `auto_retry_separate_long_short=True` and the initial
    Both-side Walk-Forward returns 0 passing strategies, automatically runs independent
    Long-Only and Short-Only Walk-Forward across the top-N candidates, picks the best
    Long-Only + best Short-Only OOS strategies, and combines them into a unified L+S WFO
    with independent `[L0..Ln]` and `[S0..Sn]` window schedules.
    """
    cfg = deepcopy(settings or StratGenSettings())
    selected = list(candidates)[: max(1, int(top_n))]
    if not selected:
        raise ValueError("No candidate strategies provided for Top-N Walk-Forward Analysis.")

    eff_min_ret_dd = min_ret_dd if min_ret_dd is not None else cfg.min_ret_dd
    eff_max_dd_pct = max_dd_pct if max_dd_pct is not None else cfg.max_dd_pct_of_principal
    eff_max_dd_dollars = max_dd_dollars if max_dd_dollars is not None else cfg.max_dd_dollars

    def _df_for(cand_obj: Dict[str, Any]) -> Tuple[str, pd.DataFrame]:
        c_sym = str(cand_obj.get("symbol") or symbol).upper()
        if dfs_by_symbol and c_sym in dfs_by_symbol:
            return c_sym, dfs_by_symbol[c_sym]
        return c_sym, df

    results: List[Dict[str, Any]] = []
    for idx, cand in enumerate(selected, start=1):
        c_sym, c_df = _df_for(cand)
        rules = cand.get("rules") or {
            "long_entry": cand.get("long_entry_expression"),
            "short_entry": cand.get("short_entry_expression"),
            "long_exit": cand.get("long_exit_expression"),
            "short_exit": cand.get("short_exit_expression"),
        }
        wt = cand.get("wfo_template") or {}
        wt_l = wt.get("long_entry")
        wt_s = wt.get("short_entry")
        wt_p1 = wt.get("p1_grid")
        wt_p2 = wt.get("p2_grid")
        needs_p1 = bool((wt_l and "{p1}" in wt_l) or (wt_s and "{p1}" in wt_s))
        needs_p2 = bool((wt_l and "{p2}" in wt_l) or (wt_s and "{p2}" in wt_s))
        can_use_tpl = bool((needs_p1 or needs_p2) and (not needs_p1 or wt_p1) and (not needs_p2 or wt_p2))
        l_ent = wt_l if (can_use_tpl and wt_l) else rules.get("long_entry")
        s_ent = wt_s if (can_use_tpl and wt_s) else rules.get("short_entry")
        b_p1 = wt_p1 if (can_use_tpl and needs_p1) else None
        b_p2 = wt_p2 if (can_use_tpl and needs_p2) else None

        wfo = run_walkforward(
            df=c_df,
            symbol=c_sym,
            long_entry_expr=l_ent,
            short_entry_expr=s_ent,
            long_exit_expr=rules.get("long_exit"),
            short_exit_expr=rules.get("short_exit"),
            settings=cfg,
            custom_signals=custom_signals,
            windows=windows,
            in_sample_ratio=in_sample_ratio,
            is_days=is_days,
            oos_days=oos_days,
            start_date=start_date,
            reserve_blind_holdout_months=reserve_blind_holdout_months,
            sl_grid=sl_grid,
            pt_grid=pt_grid,
            sl_dollars_grid=sl_dollars_grid,
            pt_dollars_grid=pt_dollars_grid,
            monthly_sl_dollars_grid=monthly_sl_dollars_grid,
            monthly_pt_dollars_grid=monthly_pt_dollars_grid,
            disable_regular_sl=disable_regular_sl,
            disable_regular_pt=disable_regular_pt,
            p1_grid=b_p1,
            p2_grid=b_p2,
            min_ret_dd_override=eff_min_ret_dd,
            max_dd_pct_override=eff_max_dd_pct,
            max_dd_dollars_override=eff_max_dd_dollars,
        )
        oos = wfo["oos_metrics"]
        results.append(
            {
                "discovery_rank": idx,
                "symbol": c_sym,
                "candidate_id": cand.get("candidate_id", f"Candidate_{idx}"),
                "rules": wfo["rules"],
                "passed_wfo_gate": bool(oos["passed_gate"]),
                "windows_completed": wfo["windows_completed"],
                "oos_metrics": {k: v for k, v in oos.items() if k not in ("equity_curve", "daily_pnl")},
                "_full_wfo": wfo,
            }
        )

    results.sort(
        key=lambda x: (
            1 if x["passed_wfo_gate"] else 0,
            float(x["oos_metrics"]["ret_dd"]),
            float(x["oos_metrics"]["net_profit"]),
        ),
        reverse=True,
    )

    passing = [r for r in results if r["passed_wfo_gate"]]
    fallback_info: Optional[Dict[str, Any]] = None
    best_entry = results[0]

    # Automatic Separate Long/Short Fallback (StratGenV3 Desktop retry_separate_long_short_walkforward parity)
    has_both_sides = any(
        (c.get("rules") or {}).get("long_entry") and (c.get("rules") or {}).get("short_entry")
        for c in selected
    )
    if auto_retry_separate_long_short and len(passing) == 0 and has_both_sides:
        t_fb_start = time.perf_counter()
        long_pool = list(long_candidates)[: max(1, int(top_n))] if long_candidates else selected
        short_pool = list(short_candidates)[: max(1, int(top_n))] if short_candidates else selected
        long_runs: List[Dict[str, Any]] = []
        short_runs: List[Dict[str, Any]] = []
        for idx, cand in enumerate(long_pool, start=1):
            if (time.perf_counter() - t_fb_start) > 65.0 and long_runs:
                break
            c_sym, c_df = _df_for(cand)
            rules = cand.get("rules") or {
                "long_entry": cand.get("long_entry_expression"),
                "long_exit": cand.get("long_exit_expression"),
            }
            wt = cand.get("wfo_template") or {}
            l_tpl = wt.get("long_entry") if (wt.get("p1_grid") or wt.get("p2_grid")) else rules.get("long_entry")
            l_p1 = wt.get("p1_grid") if (l_tpl and "{p1}" in l_tpl) else None
            l_p2 = wt.get("p2_grid") if (l_tpl and "{p2}" in l_tpl) else None
            if l_tpl:
                wf_l = run_walkforward(
                    df=c_df,
                    symbol=c_sym,
                    long_entry_expr=l_tpl,
                    short_entry_expr=None,
                    long_exit_expr=rules.get("long_exit"),
                    short_exit_expr=None,
                    settings=cfg,
                    custom_signals=custom_signals,
                    windows=windows,
                    in_sample_ratio=in_sample_ratio,
                    is_days=is_days,
                    oos_days=oos_days,
                    start_date=start_date,
                    reserve_blind_holdout_months=reserve_blind_holdout_months,
                    sl_grid=sl_grid,
                    pt_grid=pt_grid,
                    sl_dollars_grid=sl_dollars_grid,
                    pt_dollars_grid=pt_dollars_grid,
                    monthly_sl_dollars_grid=monthly_sl_dollars_grid,
                    monthly_pt_dollars_grid=monthly_pt_dollars_grid,
                    disable_regular_sl=disable_regular_sl,
                    disable_regular_pt=disable_regular_pt,
                    p1_grid=l_p1,
                    p2_grid=l_p2,
                    min_ret_dd_override=eff_min_ret_dd,
                    max_dd_pct_override=eff_max_dd_pct,
                    max_dd_dollars_override=eff_max_dd_dollars,
                )
                long_runs.append({"symbol": c_sym, "candidate_id": cand.get("candidate_id", f"L_{idx}"), "wfo": wf_l})
        for idx, cand in enumerate(short_pool, start=1):
            if (time.perf_counter() - t_fb_start) > 130.0 and short_runs:
                break
            c_sym, c_df = _df_for(cand)
            rules = cand.get("rules") or {
                "short_entry": cand.get("short_entry_expression"),
                "short_exit": cand.get("short_exit_expression"),
            }
            wt = cand.get("wfo_template") or {}
            s_tpl = wt.get("short_entry") if (wt.get("p1_grid") or wt.get("p2_grid")) else rules.get("short_entry")
            s_p1 = wt.get("p1_grid") if (s_tpl and "{p1}" in s_tpl) else None
            s_p2 = wt.get("p2_grid") if (s_tpl and "{p2}" in s_tpl) else None
            if s_tpl:
                wf_s = run_walkforward(
                    df=c_df,
                    symbol=c_sym,
                    long_entry_expr=None,
                    short_entry_expr=s_tpl,
                    long_exit_expr=None,
                    short_exit_expr=rules.get("short_exit"),
                    settings=cfg,
                    custom_signals=custom_signals,
                    windows=windows,
                    in_sample_ratio=in_sample_ratio,
                    is_days=is_days,
                    oos_days=oos_days,
                    start_date=start_date,
                    reserve_blind_holdout_months=reserve_blind_holdout_months,
                    sl_grid=sl_grid,
                    pt_grid=pt_grid,
                    sl_dollars_grid=sl_dollars_grid,
                    pt_dollars_grid=pt_dollars_grid,
                    monthly_sl_dollars_grid=monthly_sl_dollars_grid,
                    monthly_pt_dollars_grid=monthly_pt_dollars_grid,
                    disable_regular_sl=disable_regular_sl,
                    disable_regular_pt=disable_regular_pt,
                    p1_grid=s_p1,
                    p2_grid=s_p2,
                    min_ret_dd_override=eff_min_ret_dd,
                    max_dd_pct_override=eff_max_dd_pct,
                    max_dd_dollars_override=eff_max_dd_dollars,
                )
                short_runs.append({"symbol": c_sym, "candidate_id": cand.get("candidate_id", f"S_{idx}"), "wfo": wf_s})

        if long_runs and short_runs:
            long_runs.sort(
                key=lambda x: (
                    1 if x["wfo"]["oos_metrics"]["passed_gate"] else 0,
                    float(x["wfo"]["oos_metrics"]["ret_dd"]),
                    float(x["wfo"]["oos_metrics"]["net_profit"]),
                ),
                reverse=True,
            )
            short_runs.sort(
                key=lambda x: (
                    1 if x["wfo"]["oos_metrics"]["passed_gate"] else 0,
                    float(x["wfo"]["oos_metrics"]["ret_dd"]),
                    float(x["wfo"]["oos_metrics"]["net_profit"]),
                ),
                reverse=True,
            )
            # If the top Long symbol has no Short run yet (common in multi-symbol sector scans),
            # run a same-symbol mirrored Short WFO so we never mix trades from different symbols.
            top_l_sym = long_runs[0]["symbol"]
            if not any(sr["symbol"] == top_l_sym for sr in short_runs):
                top_l_rules = long_runs[0]["wfo"].get("rules") or {}
                mirrored_se = mirror_rule_to_short(top_l_rules.get("long_entry") or "")
                mirrored_sx = mirror_rule_to_short(top_l_rules.get("long_exit") or "") if top_l_rules.get("long_exit") else None
                if mirrored_se:
                    _, sym_df = _df_for({"symbol": top_l_sym})
                    wf_s_mirror = run_walkforward(
                        df=sym_df,
                        symbol=top_l_sym,
                        long_entry_expr=None,
                        short_entry_expr=mirrored_se,
                        long_exit_expr=None,
                        short_exit_expr=mirrored_sx,
                        settings=cfg,
                        custom_signals=custom_signals,
                        windows=windows,
                        in_sample_ratio=in_sample_ratio,
                        is_days=is_days,
                        oos_days=oos_days,
                        start_date=start_date,
                        reserve_blind_holdout_months=reserve_blind_holdout_months,
                        sl_grid=sl_grid,
                        pt_grid=pt_grid,
                        sl_dollars_grid=sl_dollars_grid,
                        pt_dollars_grid=pt_dollars_grid,
                        monthly_sl_dollars_grid=monthly_sl_dollars_grid,
                        monthly_pt_dollars_grid=monthly_pt_dollars_grid,
                        disable_regular_sl=disable_regular_sl,
                        disable_regular_pt=disable_regular_pt,
                        min_ret_dd_override=eff_min_ret_dd,
                        max_dd_pct_override=eff_max_dd_pct,
                        max_dd_dollars_override=eff_max_dd_dollars,
                    )
                    short_runs.append({
                        "symbol": top_l_sym,
                        "candidate_id": f"{long_runs[0]['candidate_id']}_MirrorShort",
                        "wfo": wf_s_mirror,
                    })

            # Strictly pair Long + Short runs on the SAME symbol only (never stitch cross-symbol trades).
            best_by_sym_l: Dict[str, Dict[str, Any]] = {}
            for lr in long_runs:
                best_by_sym_l.setdefault(lr["symbol"], lr)
            best_by_sym_s: Dict[str, Dict[str, Any]] = {}
            for sr in short_runs:
                best_by_sym_s.setdefault(sr["symbol"], sr)

            same_sym_pairs: List[Tuple[Tuple[int, float, float], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]] = []
            for sym_key in best_by_sym_l:
                if sym_key not in best_by_sym_s:
                    continue
                lr = best_by_sym_l[sym_key]
                sr = best_by_sym_s[sym_key]
                c_sym_df = (dfs_by_symbol or {}).get(sym_key, df)
                # Exclude reserved blind holdout bars from OOS replay to prevent leakage
                bh_info = lr["wfo"].get("blind_holdout") or {}
                if bh_info.get("reserved") and bh_info.get("holdout_start_date"):
                    replay_df = c_sym_df[c_sym_df["Date"] < pd.Timestamp(bh_info["holdout_start_date"])].reset_index(drop=True)
                else:
                    replay_df = c_sym_df

                # Mandatory unified single-position OOS replay (exact NT8 parity)
                replay_res = replay_single_position_long_short(
                    df=replay_df,
                    symbol=sym_key,
                    long_windows=lr["wfo"]["windows"],
                    short_windows=sr["wfo"]["windows"],
                    settings=cfg,
                    custom_signals=custom_signals,
                    wf_mode=True,
                    share_periodic_risk_across_sides=False,
                    min_ret_dd_override=eff_min_ret_dd,
                    max_dd_pct_override=eff_max_dd_pct,
                    max_dd_dollars_override=eff_max_dd_dollars,
                    is_oos=True,
                )
                c_trades = replay_res["trades"]
                c_metrics = replay_res["metrics"]

                # Diagnostic-only overlapping sum (independent 2-book stitch)
                overlap_trades = sorted(
                    list(lr["wfo"]["oos_trades"]) + list(sr["wfo"]["oos_trades"]),
                    key=lambda t: t["exit_time"],
                )
                overlap_metrics = compute_performance_metrics(
                    trades=[TradeRecord(**t) for t in overlap_trades],
                    principal_account_size=cfg.principal_account_size,
                    min_ret_dd=eff_min_ret_dd,
                    max_dd_pct_of_principal=eff_max_dd_pct,
                    max_dd_dollars=eff_max_dd_dollars,
                    df=replay_df,
                    symbol=sym_key,
                )

                score = (
                    1 if c_metrics["passed_gate"] else 0,
                    float(c_metrics["ret_dd"]),
                    float(c_metrics["net_profit"]),
                )
                same_sym_pairs.append((score, lr, sr, c_trades, c_metrics, overlap_metrics))

            if same_sym_pairs:
                same_sym_pairs.sort(key=lambda item: item[0], reverse=True)
                _, chosen_l, chosen_s, combined_trades, combined_metrics, overlap_metrics = same_sym_pairs[0]
                best_sym = chosen_l["symbol"]
                best_l = chosen_l["wfo"]
                best_s = chosen_s["wfo"]

                combined_rules = {
                    "long_entry": best_l["rules"]["long_entry"],
                    "short_entry": best_s["rules"]["short_entry"],
                    "long_exit": best_l["rules"]["long_exit"],
                    "short_exit": best_s["rules"]["short_exit"],
                }
                combined_wfo = {
                    "symbol": best_sym,
                    "pillar": 3,
                    "mode": "separate_long_short_combined",
                    "wfo_start_date": best_l["wfo_start_date"],
                    "wfo_end_date": best_l["wfo_end_date"],
                    "windows_completed": max(best_l["windows_completed"], best_s["windows_completed"]),
                    "risk_mode": best_l["risk_mode"],
                    "blind_holdout": best_l["blind_holdout"],
                    "locked_final_params": {
                        "long": best_l["locked_final_params"],
                        "short": best_s["locked_final_params"],
                    },
                    "locked_final_params_long": best_l["locked_final_params"],
                    "locked_final_params_short": best_s["locked_final_params"],
                    "global_rules_applied": best_l["global_rules_applied"],
                    "rules": combined_rules,
                    "rule_templates": {
                        "long_entry": (best_l.get("rule_templates") or {}).get("long_entry"),
                        "long_exit": (best_l.get("rule_templates") or {}).get("long_exit"),
                        "short_entry": (best_s.get("rule_templates") or {}).get("short_entry"),
                        "short_exit": (best_s.get("rule_templates") or {}).get("short_exit"),
                    },
                    "p1_grid_long": best_l.get("p1_grid"),
                    "p2_grid_long": best_l.get("p2_grid"),
                    "p1_grid_short": best_s.get("p1_grid"),
                    "p2_grid_short": best_s.get("p2_grid"),
                    "oos_metrics": combined_metrics,
                    "overlapping_sum_metrics": {
                        k: v for k, v in overlap_metrics.items() if k not in ("equity_curve", "daily_pnl")
                    },
                    "windows": best_l["windows"],
                    "long_windows": best_l["windows"],
                    "short_windows": best_s["windows"],
                    "oos_trades": combined_trades,
                }

                fallback_info = {
                    "triggered": True,
                    "reason": "Initial Both-side walk-forward returned 0 passing strategies; automatically retried Long and Short separately.",
                    "symbol": best_sym,
                    "long_candidate_id": chosen_l["candidate_id"],
                    "short_candidate_id": chosen_s["candidate_id"],
                    "long_only": {
                        "windows": best_l["windows_completed"],
                        "oos_trades": best_l["oos_metrics"]["trades_count"],
                        "oos_net_profit": best_l["oos_metrics"]["net_profit"],
                        "oos_max_dd": best_l["oos_metrics"]["max_drawdown"],
                        "oos_ret_dd": best_l["oos_metrics"]["ret_dd"],
                    },
                    "short_only": {
                        "windows": best_s["windows_completed"],
                        "oos_trades": best_s["oos_metrics"]["trades_count"],
                        "oos_net_profit": best_s["oos_metrics"]["net_profit"],
                        "oos_max_dd": best_s["oos_metrics"]["max_drawdown"],
                        "oos_ret_dd": best_s["oos_metrics"]["ret_dd"],
                    },
                    "combined": {
                        "oos_trades": combined_metrics["trades_count"],
                        "oos_net_profit": combined_metrics["net_profit"],
                        "oos_max_dd": combined_metrics["max_drawdown"],
                        "oos_ret_dd": combined_metrics["ret_dd"],
                        "passed_wfo_gate": bool(combined_metrics["passed_gate"]),
                    },
                    "_long_wfo": best_l,
                    "_short_wfo": best_s,
                    "_combined_wfo": combined_wfo,
                }

                if combined_metrics["passed_gate"] or combined_metrics["ret_dd"] > float(best_entry["oos_metrics"]["ret_dd"]):
                    best_entry = {
                        "discovery_rank": 0,
                        "symbol": best_sym,
                        "candidate_id": f"SeparateLS__{chosen_l['candidate_id']}__{chosen_s['candidate_id']}",
                        "mode": "separate_long_short_combined",
                        "rules": combined_rules,
                        "passed_wfo_gate": bool(combined_metrics["passed_gate"]),
                        "windows_completed": combined_wfo["windows_completed"],
                        "oos_metrics": {k: v for k, v in combined_metrics.items() if k not in ("equity_curve", "daily_pnl")},
                        "_full_wfo": combined_wfo,
                    }
                    if combined_metrics["passed_gate"]:
                        passing = [best_entry]

    return {
        "symbol": symbol.upper(),
        "strategies_evaluated": len(results),
        "passing_strategies_count": len(passing),
        "best_strategy": best_entry,
        "ranked_results": results,
        "separate_long_short_fallback": fallback_info,
    }
