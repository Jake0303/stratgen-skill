"""Vectorized NumPy technical indicators and safe AST rule expression compiler."""

from __future__ import annotations

import ast
import re
from typing import Dict, Any, Callable, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__

__all__ = [
    "SIGNAL_CATALOG",
    "sma",
    "ema",
    "wma",
    "hma",
    "zlema",
    "rsi",
    "macd",
    "mom",
    "roc",
    "stoch_k",
    "atr",
    "zscore",
    "bb_upper",
    "bb_lower",
    "donchian_high",
    "donchian_low",
    "keltner_upper",
    "keltner_lower",
    "choppiness_index",
    "vwap",
    "vroc",
    "linear_regression_slope",
    "linear_regression",
    "time_series_forecast",
    "kama",
    "psar",
    "supertrend",
    "cci",
    "mfi",
    "adx",
    "macd_signal",
    "macd_hist",
    "stoch_d",
    "vwap_stddev_band",
    "pivot_level",
    "hurst_exponent",
    "gap_up",
    "gap_down",
    "prev_day_close",
    "day_open",
    "session_gap_pct",
    "gap_from_prev_day_pct",
    "day_gap_down",
    "day_gap_up",
    "consecutive_higher_closes",
    "consecutive_lower_closes",
    "bar_range_percent",
    "bullish_body_percent",
    "bearish_body_percent",
    "upper_wick_percent",
    "lower_wick_percent",
    "elliott_wave_retrace",
    "elliott_wave_impulse_expansion",
    "elliott_wave_corrective_compression",
    "support_level",
    "resistance_level",
    "pattern_doji",
    "pattern_hammer",
    "pattern_inverted_hammer",
    "pattern_hanging_man",
    "pattern_shooting_star",
    "pattern_morning_star",
    "pattern_evening_star",
    "pattern_dark_cloud_cover",
    "pattern_piercing_line",
    "pattern_three_white_soldiers",
    "pattern_three_black_crows",
    "pattern_stick_sandwich",
    "pattern_upside_gap_two_crows",
    "pattern_breakaway_gap",
    "pattern_consolidation",
    "pattern_flat_base",
    "pattern_double_bottom",
    "pattern_cup_and_handle",
    "pattern_head_and_shoulders",
    "period_return_pct",
    "macro_event_flag",
    "cross_above",
    "cross_below",
    "mirror_rule_to_short",
    "normalize_rule_expression",
    "validate_rule_expression",
    "evaluate_rule",
]


SIGNAL_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "MovingAverage": [
        {"name": "SMA", "params": ["period"], "default": [20], "description": "Simple Moving Average"},
        {"name": "EMA", "params": ["period"], "default": [20], "description": "Exponential Moving Average"},
        {"name": "WMA", "params": ["period"], "default": [20], "description": "Weighted Moving Average"},
        {"name": "HMA", "params": ["period"], "default": [20], "description": "Hull Moving Average"},
        {"name": "ZLEMA", "params": ["period"], "default": [20], "description": "Zero-Lag EMA (NT8 parity)"},
        {"name": "KAMA", "params": ["period"], "default": [10], "description": "Kaufman Adaptive Moving Average (fast=2, slow=30, NT8/Desktop parity)"},
    ],
    "BandsAndChannels": [
        {"name": "BB_UPPER", "params": ["period", "mult"], "default": [20, 2.0], "description": "Bollinger Upper Band"},
        {"name": "BB_MID", "params": ["period"], "default": [20], "description": "Bollinger Middle Band"},
        {"name": "BB_LOWER", "params": ["period", "mult"], "default": [20, 2.0], "description": "Bollinger Lower Band"},
        {"name": "KeltnerUpper", "params": ["period", "mult"], "default": [20, 2.0], "description": "Keltner Channel Upper (SMA(Typical) + mult * SMA(High - Low), NT8/Desktop parity)"},
        {"name": "KeltnerMiddle", "params": ["period"], "default": [20], "description": "Keltner Channel Middle (SMA(Typical))"},
        {"name": "KeltnerLower", "params": ["period", "mult"], "default": [20, 2.0], "description": "Keltner Channel Lower (SMA(Typical) - mult * SMA(High - Low), NT8/Desktop parity)"},
        {"name": "DONCHIAN_HIGH", "params": ["period"], "default": [20], "description": "Donchian Channel High (prior N bars)"},
        {"name": "DONCHIAN_MID", "params": ["period"], "default": [20], "description": "Donchian Channel Midline"},
        {"name": "DONCHIAN_LOW", "params": ["period"], "default": [20], "description": "Donchian Channel Low (prior N bars)"},
        {"name": "VWAPUpperStdDev", "params": ["mult"], "default": [1.0], "description": "Session VWAP + mult * StdDev(Close, 20) (Desktop parity)"},
        {"name": "VWAPLowerStdDev", "params": ["mult"], "default": [1.0], "description": "Session VWAP - mult * StdDev(Close, 20) (Desktop parity)"},
        {"name": "PivotPoint", "params": [], "default": [], "description": "Floor Pivot Point (H+L+C)/3 plus R1/R2/S1/S2 and FibR1/FibR2/FibS1/FibS2"},
    ],
    "Oscillators": [
        {"name": "RSI", "params": ["period"], "default": [14], "description": "Relative Strength Index"},
        {"name": "MACD", "params": ["fast", "slow", "signal"], "default": [12, 26, 9], "description": "MACD Line"},
        {"name": "MACDSignal", "params": ["fast", "slow", "signal"], "default": [12, 26, 9], "description": "MACD Signal Line (EMA of MACD)"},
        {"name": "MACDHist", "params": ["fast", "slow", "signal"], "default": [12, 26, 9], "description": "MACD Histogram (MACD - MACDSignal)"},
        {"name": "MOM", "params": ["period"], "default": [10], "description": "Momentum (Close - Close[N])"},
        {"name": "ROC", "params": ["period"], "default": [10], "description": "Rate of Change (%)"},
        {"name": "STOCH_K", "params": ["period"], "default": [14], "description": "Fast Stochastic %K"},
        {"name": "STOCH_D", "params": ["period", "smooth"], "default": [14, 3], "description": "Stochastic %D (SMA of %K)"},
        {"name": "CCI", "params": ["period"], "default": [20], "description": "Commodity Channel Index (Lambert/NT8 parity)"},
        {"name": "MFI", "params": ["period"], "default": [14], "description": "Money Flow Index (0-100 volume-weighted RSI)"},
    ],
    "MeanReversionAndVolatility": [
        {"name": "ZSCORE", "params": ["period"], "default": [20], "description": "Rolling Z-Score (Price - Mean) / StdDev"},
        {"name": "ATR", "params": ["period"], "default": [14], "description": "Average True Range"},
        {"name": "ChoppinessIndex", "params": ["period"], "default": [14], "description": "Choppiness Index (0-100: low = trending, high = choppy/sideways)"},
        {"name": "ADX", "params": ["period"], "default": [14], "description": "Average Directional Index (trend strength 0-100)"},
        {"name": "PSAR", "params": ["step", "max_af"], "default": [0.02, 0.20], "description": "Parabolic SAR stop-and-reverse trend level (Desktop parity)"},
        {"name": "SuperTrend", "params": ["period", "mult"], "default": [10, 3.0], "description": "ATR-based SuperTrend trailing trend level (Desktop parity)"},
        {"name": "Hurst", "params": ["period"], "default": [20], "description": "Hurst Exponent (>0.5 trending, <0.5 mean-reverting, Desktop parity)"},
    ],
    "VolumeAndFlow": [
        {"name": "VWAP", "params": [], "default": [], "description": "Intraday Session Volume-Weighted Average Price (resets daily; optional price source or rolling period)"},
        {"name": "VROC", "params": ["period", "smooth"], "default": [14, 1], "description": "Volume Rate of Change (%) with optional smoothing"},
    ],
    "RegressionAndForecast": [
        {"name": "LinearRegression", "params": ["period"], "default": [14], "description": "Ordinary Least Squares Linear Regression endpoint (StratGenV3/NT8 LinReg parity)"},
        {"name": "TimeSeriesForecast", "params": ["period", "forecast"], "default": [14, 1], "description": "Time Series Forecast (OLS Linear Regression projected N bars forward; StratGenV3/NT8 TSF parity)"},
        {"name": "LinearRegressionSlope", "params": ["period"], "default": [14], "description": "Ordinary Least Squares Linear Regression Slope (StratGenV3 LRS parity)"},
    ],
    "PriceActionAndPatterns": [
        {"name": "GapUp", "params": ["pct"], "default": [0.5], "description": "Opening gap up >= pct% vs prior Close (returns 1.0/0.0)"},
        {"name": "GapDown", "params": ["pct"], "default": [0.5], "description": "Opening gap down >= pct% vs prior Close (returns 1.0/0.0)"},
        {"name": "PrevDayClose", "params": [], "default": [], "description": "Previous trading day's final bar Close (strictly causal on date change)"},
        {"name": "DayOpen", "params": [], "default": [], "description": "Current trading day's first bar Open (strictly causal on date change)"},
        {"name": "SessionGapPct", "params": [], "default": [], "description": "Session opening gap %: ((DayOpen - PrevDayClose) / PrevDayClose) * 100.0"},
        {"name": "GapFromPrevDayPct", "params": [], "default": [], "description": "Current bar % change vs prior day's Close: ((Close - PrevDayClose) / PrevDayClose) * 100.0"},
        {"name": "DayGapDown", "params": ["pct"], "default": [0.25], "description": "Session gap down <= -abs(pct)% vs prior day's final Close (returns 1.0/0.0)"},
        {"name": "DayGapUp", "params": ["pct"], "default": [0.25], "description": "Session gap up >= abs(pct)% vs prior day's final Close (returns 1.0/0.0)"},
        {"name": "ConsecutiveHigherCloses", "params": ["bars"], "default": [3], "description": "N consecutive higher closes (returns 1.0/0.0)"},
        {"name": "ConsecutiveLowerCloses", "params": ["bars"], "default": [3], "description": "N consecutive lower closes (returns 1.0/0.0)"},
        {"name": "BarRangePercent", "params": [], "default": [], "description": "Bar range as % of Open: ((High - Low) / Open) * 100"},
        {"name": "BullishBodyPercent", "params": [], "default": [], "description": "Bullish candle body as % of Open (0 if Close <= Open)"},
        {"name": "BearishBodyPercent", "params": [], "default": [], "description": "Bearish candle body as % of Open (0 if Open <= Close)"},
        {"name": "UpperWickPercent", "params": [], "default": [], "description": "Upper wick size as % of body top (Desktop parity)"},
        {"name": "LowerWickPercent", "params": [], "default": [], "description": "Lower wick size as % of body bottom (Desktop parity)"},
        {"name": "OHLC", "params": [], "default": [], "description": "Bar average price (Open + High + Low + Close) / 4"},
    ],
    "CandlestickAndChartPatterns": [
        {"name": "Doji", "params": [], "default": [], "description": "Doji indecision candlestick pattern (1.0/0.0)"},
        {"name": "Hammer", "params": [], "default": [], "description": "Bullish Hammer reversal candlestick (1.0/0.0)"},
        {"name": "InvertedHammer", "params": [], "default": [], "description": "Bullish Inverted Hammer candlestick (1.0/0.0)"},
        {"name": "HangingMan", "params": [], "default": [], "description": "Bearish Hanging Man candlestick (1.0/0.0)"},
        {"name": "ShootingStar", "params": [], "default": [], "description": "Bearish Shooting Star reversal candlestick (1.0/0.0)"},
        {"name": "MorningStar", "params": [], "default": [], "description": "3-bar bullish Morning Star reversal (1.0/0.0)"},
        {"name": "EveningStar", "params": [], "default": [], "description": "3-bar bearish Evening Star reversal (1.0/0.0)"},
        {"name": "DarkCloudCover", "params": [], "default": [], "description": "2-bar bearish Dark Cloud Cover (1.0/0.0)"},
        {"name": "PiercingLine", "params": [], "default": [], "description": "2-bar bullish Piercing Line reversal (1.0/0.0)"},
        {"name": "ThreeWhiteSoldiers", "params": [], "default": [], "description": "3 consecutive strong bullish bars (1.0/0.0)"},
        {"name": "ThreeBlackCrows", "params": [], "default": [], "description": "3 consecutive strong bearish bars (1.0/0.0)"},
        {"name": "StickSandwich", "params": [], "default": [], "description": "3-bar Stick Sandwich bullish reversal (1.0/0.0)"},
        {"name": "UpsideGapTwoCrows", "params": [], "default": [], "description": "3-bar bearish Upside Gap Two Crows (1.0/0.0)"},
        {"name": "BreakawayGap", "params": [], "default": [], "description": "Breakaway gap with range/volume expansion (1.0/0.0)"},
        {"name": "Consolidation", "params": ["period"], "default": [10], "description": "Tight price range consolidation zone (1.0/0.0)"},
        {"name": "FlatBase", "params": ["period"], "default": [15], "description": "Horizontal flat base formation (1.0/0.0)"},
        {"name": "DoubleBottom", "params": ["period"], "default": [20], "description": "W-shaped Double Bottom reversal pattern (1.0/0.0)"},
        {"name": "CupAndHandle", "params": ["period"], "default": [30], "description": "Cup and Handle bullish continuation pattern (1.0/0.0)"},
        {"name": "HeadAndShoulders", "params": ["period"], "default": [20], "description": "Head and Shoulders bearish reversal pattern (1.0/0.0)"},
    ],
    "ElliottWaveAndStructure": [
        {"name": "ElliottWaveBullishRetrace382", "params": ["period"], "default": [20], "description": "Elliott Wave 38.2% bullish retracement level"},
        {"name": "ElliottWaveBullishRetrace500", "params": ["period"], "default": [20], "description": "Elliott Wave 50.0% bullish retracement level"},
        {"name": "ElliottWaveBullishRetrace618", "params": ["period"], "default": [20], "description": "Elliott Wave 61.8% bullish retracement level"},
        {"name": "ElliottWaveBearishRetrace382", "params": ["period"], "default": [20], "description": "Elliott Wave 38.2% bearish retracement level"},
        {"name": "ElliottWaveBearishRetrace500", "params": ["period"], "default": [20], "description": "Elliott Wave 50.0% bearish retracement level"},
        {"name": "ElliottWaveBearishRetrace618", "params": ["period"], "default": [20], "description": "Elliott Wave 61.8% bearish retracement level"},
        {"name": "ElliottWaveImpulseExpansion", "params": ["period"], "default": [20], "description": "Elliott Wave 1.618 impulse range expansion (1.0/0.0)"},
        {"name": "ElliottWaveCorrectiveCompression", "params": ["period"], "default": [20], "description": "Elliott Wave 0.618 corrective range compression (1.0/0.0)"},
        {"name": "Support", "params": ["period"], "default": [20], "description": "Rolling swing Support level"},
        {"name": "Resistance", "params": ["period"], "default": [20], "description": "Rolling swing Resistance level"},
    ],
    "CalendarAndMacro": [
        {"name": "YTD", "params": [], "default": [], "description": "Year-to-date % return from start of calendar year"},
        {"name": "QTD", "params": [], "default": [], "description": "Quarter-to-date % return from start of calendar quarter"},
        {"name": "MTD", "params": [], "default": [], "description": "Month-to-date % return from start of calendar month"},
        {"name": "DayOfWeek", "params": [], "default": [], "description": "Day of week (Monday=0 .. Sunday=6)"},
        {"name": "Month", "params": [], "default": [], "description": "Calendar month (January=1 .. December=12)"},
        {"name": "Quarter", "params": [], "default": [], "description": "Calendar quarter (1..4)"},
        {"name": "Hour", "params": [], "default": [], "description": "Bar hour of day (0..23)"},
        {"name": "Minute", "params": [], "default": [], "description": "Bar minute of hour (0..59)"},
        {"name": "TimeHHMM", "params": [], "default": [], "description": "Bar time encoded as HHMM integer (e.g. 945 for 09:45)"},
        {"name": "IsOPEXReport", "params": [], "default": [], "description": "Monthly options expiration Friday flag (1.0/0.0)"},
        {"name": "IsJobs", "params": [], "default": [], "description": "US Non-Farm Payrolls Friday flag (1.0/0.0)"},
        {"name": "IsOilEIACrudeReport", "params": [], "default": [], "description": "EIA Crude Oil Inventory report day flag (1.0/0.0)"},
        {"name": "IsNatGasEIAStorageReport", "params": [], "default": [], "description": "EIA Natural Gas Storage report day flag (1.0/0.0)"},
        {"name": "IsCPI", "params": [], "default": [], "description": "US CPI release window flag (1.0/0.0)"},
        {"name": "IsPPI", "params": [], "default": [], "description": "US PPI release window flag (1.0/0.0)"},
        {"name": "IsISM", "params": [], "default": [], "description": "ISM Manufacturing release window flag (1.0/0.0)"},
        {"name": "IsHousing", "params": [], "default": [], "description": "US Housing Starts release window flag (1.0/0.0)"},
        {"name": "IsHoliday", "params": [], "default": [], "description": "US market holiday-adjacent day flag (1.0/0.0)"},
    ],
}


def sma(series: np.ndarray, period: int) -> np.ndarray:
    """Compute the Simple Moving Average over a rolling window of `period` bars."""
    p = max(1, int(period))
    return pd.Series(series).rolling(p, min_periods=p).mean().to_numpy(dtype=np.float64)


def ema(series: np.ndarray, period: int) -> np.ndarray:
    """Compute the Exponential Moving Average with span `period`."""
    p = max(1, int(period))
    return pd.Series(series).ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)


def wma(series: np.ndarray, period: int) -> np.ndarray:
    """Compute the Linearly Weighted Moving Average over `period` bars."""
    p = max(1, int(period))
    weights = np.arange(1, p + 1, dtype=np.float64)
    w_sum = weights.sum()
    return (
        pd.Series(series)
        .rolling(p, min_periods=p)
        .apply(lambda x: float(np.dot(x, weights) / w_sum), raw=True)
        .to_numpy(dtype=np.float64)
    )


def hma(series: np.ndarray, period: int) -> np.ndarray:
    """Compute the Hull Moving Average (`WMA(2*WMA(n/2) - WMA(n), sqrt(n))`)."""
    p = max(2, int(period))
    half = max(1, p // 2)
    sqrt_p = max(1, int(np.sqrt(p)))
    raw = 2.0 * wma(series, half) - wma(series, p)
    return wma(raw, sqrt_p)


def zlema(series: np.ndarray, period: int) -> np.ndarray:
    """Compute the Zero-Lag Exponential Moving Average (NinjaTrader 8 parity)."""
    p = max(2, int(period))
    lag = max(1, (p - 1) // 2)
    s = pd.Series(series)
    adjusted = s + (s - s.shift(lag))
    return adjusted.ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)


def rsi(series: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute Wilder's Relative Strength Index (0-100 scale, exact NinjaTrader 8 RSI(period, 1) parity)."""
    p = max(2, int(period))
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    out = np.full(n, 50.0, dtype=np.float64)
    if n <= p:
        return out

    up = np.zeros(n, dtype=np.float64)
    down = np.zeros(n, dtype=np.float64)
    diffs = np.diff(arr)
    up[1:] = np.where(diffs > 0.0, diffs, 0.0)
    down[1:] = np.where(diffs < 0.0, -diffs, 0.0)

    # Exact NinjaTrader 8 @RSI.cs seeding: SMA of first `p` up/down values at bar `p - 1`,
    # followed by Wilder's recursive smoothing (alpha = 1 / p).
    avg_up = float(np.mean(up[:p]))
    avg_down = float(np.mean(down[:p]))
    if avg_down == 0.0:
        out[p - 1] = 100.0 if avg_up > 0.0 else 50.0
    else:
        out[p - 1] = 100.0 - (100.0 / (1.0 + avg_up / avg_down))

    pm1 = float(p - 1)
    inv_p = 1.0 / float(p)
    for i in range(p, n):
        avg_up = (avg_up * pm1 + up[i]) * inv_p
        avg_down = (avg_down * pm1 + down[i]) * inv_p
        if avg_down == 0.0:
            out[i] = 100.0 if avg_up > 0.0 else 50.0
        else:
            out[i] = 100.0 - (100.0 / (1.0 + avg_up / avg_down))
    return out


def macd(series: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    """Compute the MACD line (`EMA(fast) - EMA(slow)`)."""
    return ema(series, fast) - ema(series, slow)


def mom(series: np.ndarray, period: int = 10) -> np.ndarray:
    """Compute absolute price momentum (`series[t] - series[t - period]`)."""
    p = max(1, int(period))
    return pd.Series(series).diff(p).to_numpy(dtype=np.float64)


def roc(series: np.ndarray, period: int = 10) -> np.ndarray:
    """Compute percentage Rate of Change over `period` bars."""
    p = max(1, int(period))
    return (pd.Series(series).pct_change(p) * 100.0).to_numpy(dtype=np.float64)


def stoch_k(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute Fast Stochastic %K (0-100 scale) over the rolling `period` high-low range."""
    p = max(2, int(period))
    hh = pd.Series(high).rolling(p, min_periods=p).max()
    ll = pd.Series(low).rolling(p, min_periods=p).min()
    denom = (hh - ll).replace(0.0, np.nan)
    return (((pd.Series(close) - ll) / denom) * 100.0).fillna(50.0).to_numpy(dtype=np.float64)


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute Wilder's Average True Range over `period` bars."""
    p = max(1, int(period))
    prev_close = pd.Series(close).shift(1)
    tr = pd.concat(
        [
            pd.Series(high) - pd.Series(low),
            (pd.Series(high) - prev_close).abs(),
            (pd.Series(low) - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)


def zscore(series: np.ndarray, period: int = 20) -> np.ndarray:
    """Compute the rolling population Z-Score `(series - mean) / std`."""
    p = max(2, int(period))
    s = pd.Series(series)
    mean = s.rolling(p, min_periods=p).mean()
    std = s.rolling(p, min_periods=p).std(ddof=0).replace(0.0, np.nan)
    return ((s - mean) / std).to_numpy(dtype=np.float64)


def bb_upper(series: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    """Compute the Bollinger Upper Band (`SMA + mult * StdDev`)."""
    p = max(2, int(period))
    s = pd.Series(series)
    return (s.rolling(p, min_periods=p).mean() + float(mult) * s.rolling(p, min_periods=p).std(ddof=0)).to_numpy(dtype=np.float64)


def bb_lower(series: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    """Compute the Bollinger Lower Band (`SMA - mult * StdDev`)."""
    p = max(2, int(period))
    s = pd.Series(series)
    return (s.rolling(p, min_periods=p).mean() - float(mult) * s.rolling(p, min_periods=p).std(ddof=0)).to_numpy(dtype=np.float64)


def donchian_high(high: np.ndarray, period: int = 20) -> np.ndarray:
    """Compute the prior-bar-shifted Donchian Channel upper high over `period` bars."""
    p = max(1, int(period))
    return pd.Series(high).shift(1).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)


def donchian_low(low: np.ndarray, period: int = 20) -> np.ndarray:
    """Compute the prior-bar-shifted Donchian Channel lower low over `period` bars."""
    p = max(1, int(period))
    return pd.Series(low).shift(1).rolling(p, min_periods=p).min().to_numpy(dtype=np.float64)


def keltner_upper(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    """StratGenV3 Desktop / NinjaTrader 8 KeltnerChannel(mult, period).Upper parity: SMA(Typical) + mult * SMA(High - Low)."""
    p = max(1, int(period))
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    typical = (h + l + c) / 3.0
    bar_range = h - l
    return sma(typical, p) + float(mult) * sma(bar_range, p)


def keltner_lower(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    """StratGenV3 Desktop / NinjaTrader 8 KeltnerChannel(mult, period).Lower parity: SMA(Typical) - mult * SMA(High - Low)."""
    p = max(1, int(period))
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    typical = (h + l + c) / 3.0
    bar_range = h - l
    return sma(typical, p) - float(mult) * sma(bar_range, p)


def choppiness_index(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Choppiness Index: 100 * log10(sum(TR, p) / (HH(p) - LL(p))) / log10(p)."""
    p = max(2, int(period))
    h = pd.Series(high, dtype=np.float64)
    l = pd.Series(low, dtype=np.float64)
    c = pd.Series(close, dtype=np.float64)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    tr_sum = tr.rolling(p, min_periods=p).sum()
    hh = h.rolling(p, min_periods=p).max()
    ll = l.rolling(p, min_periods=p).min()
    span = (hh - ll).replace(0.0, np.nan)
    ratio = (tr_sum / span).clip(lower=1e-12)
    out = 100.0 * np.log10(ratio) / np.log10(float(p))
    return out.clip(lower=0.0, upper=100.0).to_numpy(dtype=np.float64)


def vwap(
    dates: pd.Series,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    price_series: Optional[np.ndarray] = None,
    period: Optional[int] = None,
) -> np.ndarray:
    """Session VWAP (resets each trading date) or rolling VWAP if period is provided."""
    px = (
        np.asarray(price_series, dtype=np.float64)
        if price_series is not None
        else (np.asarray(high, dtype=np.float64) + np.asarray(low, dtype=np.float64) + np.asarray(close, dtype=np.float64)) / 3.0
    )
    vol = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    pv = px * vol

    if period is not None and int(period) > 0:
        p = max(1, int(period))
        pv_sum = pd.Series(pv).rolling(p, min_periods=1).sum().to_numpy(dtype=np.float64)
        v_sum = pd.Series(vol).rolling(p, min_periods=1).sum().to_numpy(dtype=np.float64)
        return np.where(v_sum > 1e-12, pv_sum / np.where(v_sum > 1e-12, v_sum, 1.0), px)

    # Fast pure-NumPy intraday session VWAP resetting on calendar date change
    dt_ns = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").view(np.int64)
    n = len(pv)
    cs_pv = np.cumsum(pv)
    cs_v = np.cumsum(vol)
    new_sess = np.zeros(n, dtype=bool)
    if n > 1:
        new_sess[1:] = dt_ns[1:] != dt_ns[:-1]
    sess_start = np.maximum.accumulate(np.where(new_sess, np.arange(n, dtype=np.int64), 0))
    prev_idx = np.maximum(sess_start - 1, 0)
    offset_pv = np.where(sess_start > 0, cs_pv[prev_idx], 0.0)
    offset_v = np.where(sess_start > 0, cs_v[prev_idx], 0.0)
    cum_pv = cs_pv - offset_pv
    cum_v = cs_v - offset_v
    return np.where(cum_v > 1e-12, cum_pv / np.where(cum_v > 1e-12, cum_v, 1.0), px)


def vroc(volume: np.ndarray, period: int = 14, smooth: int = 1) -> np.ndarray:
    """Volume Rate of Change (%): ((Vol - Vol[period]) / Vol[period]) * 100, optional SMA smoothing."""
    p = max(1, int(period))
    s = pd.Series(volume, dtype=np.float64)
    prev = s.shift(p).replace(0.0, np.nan)
    raw = ((s - prev) / prev) * 100.0
    raw_arr = raw.fillna(0.0).to_numpy(dtype=np.float64)
    sm = max(1, int(smooth))
    if sm > 1:
        return sma(raw_arr, sm)
    return raw_arr


def linear_regression_slope(series: np.ndarray, period: int = 14) -> np.ndarray:
    """StratGenV3 Desktop / NT8 OLS LinearRegressionSlope over x = 1..period."""
    p = int(period)
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if p <= 1 or n < p:
        out[:] = 0.0
        return out
    x = np.arange(1, p + 1, dtype=np.float64)
    mean_x = (p + 1.0) / 2.0
    w = x - mean_x
    var_x = float(np.dot(w, w))
    if var_x <= 0.0:
        out[:] = 0.0
        return out
    # Rolling dot product: for each window arr[t-p+1 : t+1], cov_xy = sum(w * window)
    cov_xy = np.convolve(arr, w[::-1], mode="valid")
    out[p - 1 :] = cov_xy / var_x
    return out


def linear_regression(series: np.ndarray, period: int = 14) -> np.ndarray:
    """StratGenV3 Desktop / NT8 LinearRegression (LinReg): meanY + slope * ((n - 1) / 2)."""
    p = int(period)
    arr = np.asarray(series, dtype=np.float64)
    if p <= 1:
        return arr.copy()
    mean_y = sma(arr, p)
    slope = linear_regression_slope(arr, p)
    return mean_y + slope * ((p - 1.0) / 2.0)


def time_series_forecast(series: np.ndarray, period: int = 14, forecast: int = 1) -> np.ndarray:
    """StratGenV3 Desktop / NT8 TimeSeriesForecast (TSF): meanY + slope * ((n - 1) / 2 + forecast)."""
    p = int(period)
    f = int(forecast)
    arr = np.asarray(series, dtype=np.float64)
    if p <= 1:
        return arr.copy()
    mean_y = sma(arr, p)
    slope = linear_regression_slope(arr, p)
    return mean_y + slope * (((p - 1.0) / 2.0) + float(f))


def kama(series: np.ndarray, period: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    """StratGenV3 Desktop / NinjaTrader 8 KAMA(fast=2, period=p, slow=30)."""
    src = np.asarray(series, dtype=np.float64)
    n = len(src)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    p = max(1, int(period))
    fast_cf = 2.0 / (max(1, int(fast)) + 1.0)
    slow_cf = 2.0 / (max(2, int(slow)) + 1.0)
    diff_cf = fast_cf - slow_cf
    diffs = np.zeros(n, dtype=np.float64)
    if n > 1:
        diffs[1:] = np.abs(src[1:] - src[:-1])
    noise = 0.0
    for i in range(n):
        if i > 0:
            noise += diffs[i]
        if i > p:
            noise -= diffs[i - p]
        if i < p:
            out[i] = src[i]
        else:
            sig = abs(src[i] - src[i - p])
            er = (sig / noise) if noise > 1e-12 else 0.0
            sc = er * diff_cf + slow_cf
            sc *= sc
            prev = out[i - 1]
            out[i] = prev + sc * (src[i] - prev)
    return out


def psar(high: np.ndarray, low: np.ndarray, step: float = 0.02, max_af: float = 0.20) -> np.ndarray:
    """StratGenV3 Desktop Parabolic SAR."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    n = len(h)
    sar_arr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sar_arr
    af_step = max(1e-4, float(step))
    af_max = max(af_step, float(max_af))
    is_up = True
    af = af_step
    ep = h[0]
    sar = l[0]
    sar_arr[0] = sar
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if is_up:
            if i >= 2:
                sar = min(sar, l[i - 1], l[i - 2])
            else:
                sar = min(sar, l[i - 1])
            if l[i] < sar:
                is_up = False
                sar = ep
                ep = l[i]
                af = af_step
            elif h[i] > ep:
                ep = h[i]
                af = min(af_max, af + af_step)
        else:
            if i >= 2:
                sar = max(sar, h[i - 1], h[i - 2])
            else:
                sar = max(sar, h[i - 1])
            if h[i] > sar:
                is_up = True
                sar = ep
                ep = h[i]
                af = af_step
            elif l[i] < ep:
                ep = l[i]
                af = min(af_max, af + af_step)
        sar_arr[i] = sar
    return sar_arr


def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    """StratGenV3 Desktop SuperTrend (ATR-based trailing trend level)."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    p = max(1, int(period))
    m = float(mult) if float(mult) > 0.0 else 3.0
    atr_vals = np.nan_to_num(atr(h, l, c, p), nan=0.0)
    prev_upper = 0.0
    prev_lower = 0.0
    is_up = True
    for i in range(n):
        mid = 0.5 * (h[i] + l[i])
        basic_upper = mid + m * atr_vals[i]
        basic_lower = mid - m * atr_vals[i]
        final_upper = basic_upper if (i == 0 or basic_upper < prev_upper or c[i - 1] > prev_upper) else prev_upper
        final_lower = basic_lower if (i == 0 or basic_lower > prev_lower or c[i - 1] < prev_lower) else prev_lower
        if i > 0:
            if is_up and c[i] < final_lower:
                is_up = False
            elif not is_up and c[i] > final_upper:
                is_up = True
        out[i] = final_lower if is_up else final_upper
        prev_upper = final_upper
        prev_lower = final_lower
    return out


def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    """Standard Lambert CCI matching StratGenV3 Desktop / NT8 CCI(period)."""
    p = max(2, int(period))
    tp = pd.Series((np.asarray(high, dtype=np.float64) + np.asarray(low, dtype=np.float64) + np.asarray(close, dtype=np.float64)) / 3.0)
    mean_tp = tp.rolling(p, min_periods=p).mean()
    mad = tp.rolling(p, min_periods=p).apply(lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True)
    denom = (0.015 * mad).replace(0.0, np.nan)
    return ((tp - mean_tp) / denom).fillna(0.0).to_numpy(dtype=np.float64)


def mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, period: int = 14) -> np.ndarray:
    """Money Flow Index (0-100) matching StratGenV3 Desktop MFI(period)."""
    p = max(2, int(period))
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    v = np.asarray(volume, dtype=np.float64)
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    tp = (h + l + c) / 3.0
    vol_eff = v if np.any(v > 0.0) else np.ones(n, dtype=np.float64)
    mf = tp * vol_eff
    diff = np.diff(tp, prepend=tp[0])
    pos = np.where(diff > 0.0, mf, 0.0)
    neg = np.where(diff < 0.0, mf, 0.0)
    pos_sum = pd.Series(pos).rolling(p, min_periods=p).sum()
    neg_sum = pd.Series(neg).rolling(p, min_periods=p).sum()
    ratio = pos_sum / neg_sum.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + ratio))
    out = out.where(neg_sum > 0.0, np.where(pos_sum > 0.0, 100.0, 50.0))
    return out.fillna(50.0).to_numpy(dtype=np.float64)


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder ADX (0-100) matching StratGenV3 Desktop ADX(period)."""
    p = max(2, int(period))
    h = pd.Series(high, dtype=np.float64)
    l = pd.Series(low, dtype=np.float64)
    c = pd.Series(close, dtype=np.float64)
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean() / atr_w
    minus_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean() / atr_w
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean().fillna(25.0).to_numpy(dtype=np.float64)


def macd_signal(series: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    """MACD Signal line: EMA(MACD(fast, slow), signal)."""
    m = macd(series, fast, slow, signal)
    return pd.Series(m).ewm(span=max(1, int(signal)), adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)


def macd_hist(series: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    """MACD Histogram: MACD - MACDSignal."""
    m = macd(series, fast, slow, signal)
    s = pd.Series(m).ewm(span=max(1, int(signal)), adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)
    return m - s


def stoch_d(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14, smooth: int = 3) -> np.ndarray:
    """Stochastic %D: SMA(STOCH_K(period), smooth)."""
    k = stoch_k(high, low, close, period)
    return pd.Series(k).rolling(max(1, int(smooth)), min_periods=1).mean().to_numpy(dtype=np.float64)


def vwap_stddev_band(
    dates: pd.Series,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    mult: float = 1.0,
    upper: bool = True,
    std_period: int = 20,
) -> np.ndarray:
    """StratGenV3 Desktop VWAP +/- mult * StdDev(Close, 20)."""
    base = vwap(dates, high, low, close, volume)
    std = pd.Series(close, dtype=np.float64).rolling(max(2, int(std_period)), min_periods=2).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    m = float(mult)
    return (base + m * std) if upper else (base - m * std)


def pivot_level(high: np.ndarray, low: np.ndarray, close: np.ndarray, kind: str = "PP") -> np.ndarray:
    """StratGenV3 Desktop Floor & Fibonacci Pivot Levels."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    pp = (h + l + c) / 3.0
    rng = h - l
    k = kind.upper()
    if k == "R1":
        return 2.0 * pp - l
    if k == "R2":
        return pp + rng
    if k == "S1":
        return 2.0 * pp - h
    if k == "S2":
        return pp - rng
    if k == "FIBR1":
        return pp + 0.382 * rng
    if k == "FIBR2":
        return pp + 0.618 * rng
    if k == "FIBS1":
        return pp - 0.382 * rng
    if k == "FIBS2":
        return pp - 0.618 * rng
    return pp


def hurst_exponent(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    """StratGenV3 Desktop Hurst Exponent: (log(HH - LL) - log(SMA(TR, p))) / log(p)."""
    p = max(2, int(period))
    h = pd.Series(high, dtype=np.float64)
    l = pd.Series(low, dtype=np.float64)
    c = pd.Series(close, dtype=np.float64)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    tr.iloc[0] = h.iloc[0] - l.iloc[0] if len(h) > 0 else 0.0
    afatr = tr.rolling(p, min_periods=p).mean()
    rng = h.rolling(p, min_periods=p).max() - l.rolling(p, min_periods=p).min()
    valid = (rng > 0.0) & (afatr > 0.0)
    out = np.full(len(c), 0.5, dtype=np.float64)
    log_p = float(np.log(p))
    if log_p > 1e-12:
        vals = np.where(valid, (np.log(np.where(valid, rng, 1.0)) - np.log(np.where(valid, afatr, 1.0))) / log_p, 0.5)
        out = np.where(np.isfinite(vals), vals, 0.5)
        if p < len(out):
            out[:p] = 0.5
        else:
            out[:] = 0.5
    return out


def gap_up(open_a: np.ndarray, close_a: np.ndarray, pct: float = 0.5) -> np.ndarray:
    """Opening gap up >= pct% vs prior Close (Desktop parity: returns 1.0/0.0)."""
    o = np.asarray(open_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    thresh = (float(pct) / 100.0) if float(pct) > 0.05 else 0.005
    if n > 2:
        prev_c = np.maximum(1e-6, c[:-1])
        hit = ((o[1:] - c[:-1]) / prev_c) >= thresh
        out[1:] = np.where(hit, 1.0, 0.0)
        out[1] = 0.0  # Desktop starts at i >= 2
    return out


def gap_down(open_a: np.ndarray, close_a: np.ndarray, pct: float = 0.5) -> np.ndarray:
    """Opening gap down >= pct% vs prior Close (Desktop parity: returns 1.0/0.0)."""
    o = np.asarray(open_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    thresh = (float(pct) / 100.0) if float(pct) > 0.05 else 0.005
    if n > 2:
        prev_c = np.maximum(1e-6, c[:-1])
        hit = ((c[:-1] - o[1:]) / prev_c) >= thresh
        out[1:] = np.where(hit, 1.0, 0.0)
        out[1] = 0.0
    return out


def prev_day_close(dates: pd.Series, close_a: np.ndarray) -> np.ndarray:
    """Previous trading day's final bar Close, computed strictly causally on calendar date change."""
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= 1:
        return out
    day_keys = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").view(np.int64)
    new_day = np.zeros(n, dtype=bool)
    new_day[1:] = day_keys[1:] != day_keys[:-1]
    prev_close_idx = np.maximum.accumulate(np.where(new_day, np.arange(n, dtype=np.int64), 0))
    has_prev = prev_close_idx > 0
    out[has_prev] = c[prev_close_idx[has_prev] - 1]
    return out


def day_open(dates: pd.Series, open_a: np.ndarray) -> np.ndarray:
    """Current trading day's first bar Open, computed strictly causally on calendar date change."""
    o = np.asarray(open_a, dtype=np.float64)
    n = len(o)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    day_keys = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").view(np.int64)
    new_day = np.zeros(n, dtype=bool)
    if n > 1:
        new_day[1:] = day_keys[1:] != day_keys[:-1]
    day_start_idx = np.maximum.accumulate(np.where(new_day, np.arange(n, dtype=np.int64), 0))
    return o[day_start_idx].astype(np.float64, copy=True)


def session_gap_pct(dates: pd.Series, open_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Session opening gap %: ((DayOpen - PrevDayClose) / PrevDayClose) * 100.0, 0.0 when no prior day."""
    pdc = prev_day_close(dates, close_a)
    do = day_open(dates, open_a)
    valid = np.isfinite(pdc) & (np.abs(pdc) > 1e-12)
    return np.where(valid, ((do - pdc) / np.where(valid, pdc, 1.0)) * 100.0, 0.0)


def gap_from_prev_day_pct(dates: pd.Series, close_a: np.ndarray) -> np.ndarray:
    """Current bar % change vs previous trading day's final Close: ((Close - PrevDayClose) / PrevDayClose) * 100.0, 0.0 when no prior day."""
    c = np.asarray(close_a, dtype=np.float64)
    pdc = prev_day_close(dates, c)
    valid = np.isfinite(pdc) & (np.abs(pdc) > 1e-12)
    return np.where(valid, ((c - pdc) / np.where(valid, pdc, 1.0)) * 100.0, 0.0)


def day_gap_down(dates: pd.Series, open_a: np.ndarray, close_a: np.ndarray, pct: float = 0.25) -> np.ndarray:
    """Session gap down flag: 1.0 if SessionGapPct <= -abs(pct) else 0.0."""
    gap = session_gap_pct(dates, open_a, close_a)
    thresh = abs(float(pct))
    return np.where(gap <= -thresh, 1.0, 0.0)


def day_gap_up(dates: pd.Series, open_a: np.ndarray, close_a: np.ndarray, pct: float = 0.25) -> np.ndarray:
    """Session gap up flag: 1.0 if SessionGapPct >= abs(pct) else 0.0."""
    gap = session_gap_pct(dates, open_a, close_a)
    thresh = abs(float(pct))
    return np.where(gap >= thresh, 1.0, 0.0)


def consecutive_higher_closes(close_a: np.ndarray, bars: int = 3) -> np.ndarray:
    """StratGenV3 Desktop ConsecutiveHigherCloses(N) (returns 1.0/0.0)."""
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    k = max(1, int(bars))
    out = np.zeros(n, dtype=np.float64)
    if n <= k:
        return out
    up = np.zeros(n, dtype=np.int64)
    up[1:] = (c[1:] > c[:-1]).astype(np.int64)
    streak = pd.Series(up).rolling(k, min_periods=k).sum().to_numpy(dtype=np.float64)
    out[k:] = np.where(streak[k:] >= k, 1.0, 0.0)
    return out



def consecutive_lower_closes(close_a: np.ndarray, bars: int = 3) -> np.ndarray:
    """StratGenV3 Desktop ConsecutiveLowerCloses(N) (returns 1.0/0.0)."""
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    k = max(1, int(bars))
    out = np.zeros(n, dtype=np.float64)
    if n <= k:
        return out
    dn = np.zeros(n, dtype=np.int64)
    dn[1:] = (c[1:] < c[:-1]).astype(np.int64)
    streak = pd.Series(dn).rolling(k, min_periods=k).sum().to_numpy(dtype=np.float64)
    out[k:] = np.where(streak[k:] >= k, 1.0, 0.0)
    return out


def bar_range_percent(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray) -> np.ndarray:
    """StratGenV3 Desktop BarRangePercent: ((High - Low) / Open) * 100."""
    o = np.asarray(open_a, dtype=np.float64)
    h = np.asarray(high_a, dtype=np.float64)
    l = np.asarray(low_a, dtype=np.float64)
    return np.where(np.abs(o) > 1e-12, ((h - l) / o) * 100.0, 0.0)


def bullish_body_percent(open_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """StratGenV3 Desktop BullishBodyPercent: ((Close - Open) / Open) * 100 when Close > Open, else 0."""
    o = np.asarray(open_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    return np.where((c > o) & (np.abs(o) > 1e-12), ((c - o) / o) * 100.0, 0.0)


def bearish_body_percent(open_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """StratGenV3 Desktop BearishBodyPercent: ((Open - Close) / Open) * 100 when Open > Close, else 0."""
    o = np.asarray(open_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    return np.where((o > c) & (np.abs(o) > 1e-12), ((o - c) / o) * 100.0, 0.0)


def upper_wick_percent(open_a: np.ndarray, high_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """StratGenV3 Desktop UpperWickPercent: upper shadow as % of candle body top."""
    o = np.asarray(open_a, dtype=np.float64)
    h = np.asarray(high_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    top = np.where(c >= o, c, o)
    return np.where(np.abs(top) > 1e-12, ((h - top) / top) * 100.0, 0.0)


def lower_wick_percent(open_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """StratGenV3 Desktop LowerWickPercent: lower shadow as % of candle body bottom."""
    o = np.asarray(open_a, dtype=np.float64)
    l = np.asarray(low_a, dtype=np.float64)
    c = np.asarray(close_a, dtype=np.float64)
    bot = np.where(c >= o, o, c)
    return np.where(np.abs(bot) > 1e-12, ((bot - l) / bot) * 100.0, 0.0)


def elliott_wave_retrace(
    high_a: np.ndarray,
    low_a: np.ndarray,
    period: int = 20,
    ratio: float = 0.382,
    bullish: bool = True,
) -> np.ndarray:
    """StratGenV3 Desktop Elliott Wave Fibonacci retracement level over prior `period` bars."""
    hi = donchian_high(high_a, period)
    lo = donchian_low(low_a, period)
    span = hi - lo
    if bullish:
        return lo + span * float(ratio)
    return hi - span * float(ratio)


def elliott_wave_impulse_expansion(high_a: np.ndarray, low_a: np.ndarray, period: int = 20) -> np.ndarray:
    """StratGenV3 Desktop ElliottWaveImpulseExpansion: (Highest(P)-Lowest(P)) > (PrevHigh1-PrevLow1)*1.618."""
    hi = donchian_high(high_a, period)
    lo = donchian_low(low_a, period)
    prev_h = _shift1(high_a, len(high_a))
    prev_l = _shift1(low_a, len(low_a))
    cond = (hi - lo) > ((prev_h - prev_l) * 1.618)
    return np.where(np.isfinite(hi) & np.isfinite(prev_h) & cond, 1.0, 0.0)


def elliott_wave_corrective_compression(high_a: np.ndarray, low_a: np.ndarray, period: int = 20) -> np.ndarray:
    """StratGenV3 Desktop ElliottWaveCorrectiveCompression: (Highest(P)-Lowest(P)) <= (PrevHigh1-PrevLow1)*0.618."""
    hi = donchian_high(high_a, period)
    lo = donchian_low(low_a, period)
    prev_h = _shift1(high_a, len(high_a))
    prev_l = _shift1(low_a, len(low_a))
    cond = (hi - lo) <= ((prev_h - prev_l) * 0.618)
    return np.where(np.isfinite(hi) & np.isfinite(prev_h) & cond, 1.0, 0.0)


def support_level(low_a: np.ndarray, period: int = 20) -> np.ndarray:
    """Rolling swing Support level (prior `period`-bar low)."""
    return donchian_low(low_a, period)


def resistance_level(high_a: np.ndarray, period: int = 20) -> np.ndarray:
    """Rolling swing Resistance level (prior `period`-bar high)."""
    return donchian_high(high_a, period)


def pattern_doji(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Doji candlestick: tiny body <= 10% of full bar range (1.0/0.0)."""
    rng = high_a - low_a
    body = np.abs(close_a - open_a)
    return np.where((rng > 1e-12) & (body <= 0.10 * rng), 1.0, 0.0)


def pattern_hammer(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Bullish Hammer: small body near top of range with lower wick >= 2x body (1.0/0.0)."""
    rng = high_a - low_a
    body = np.abs(close_a - open_a)
    lower_wick = np.minimum(open_a, close_a) - low_a
    upper_wick = high_a - np.maximum(open_a, close_a)
    prev_c = _shift1(close_a, len(close_a))
    downtrend = np.isfinite(prev_c) & (close_a <= prev_c)
    cond = (rng > 1e-12) & (body > 0) & (lower_wick >= 2.0 * body) & (upper_wick <= 0.5 * body) & downtrend
    return np.where(cond, 1.0, 0.0)


def pattern_inverted_hammer(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Inverted Hammer: small body near bottom of range with upper wick >= 2x body after decline (1.0/0.0)."""
    rng = high_a - low_a
    body = np.abs(close_a - open_a)
    lower_wick = np.minimum(open_a, close_a) - low_a
    upper_wick = high_a - np.maximum(open_a, close_a)
    prev_c = _shift1(close_a, len(close_a))
    downtrend = np.isfinite(prev_c) & (close_a <= prev_c)
    cond = (rng > 1e-12) & (body > 0) & (upper_wick >= 2.0 * body) & (lower_wick <= 0.5 * body) & downtrend
    return np.where(cond, 1.0, 0.0)


def pattern_hanging_man(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Hanging Man: hammer shape occurring after an upswing (1.0/0.0)."""
    rng = high_a - low_a
    body = np.abs(close_a - open_a)
    lower_wick = np.minimum(open_a, close_a) - low_a
    upper_wick = high_a - np.maximum(open_a, close_a)
    prev_c = _shift1(close_a, len(close_a))
    uptrend = np.isfinite(prev_c) & (close_a > prev_c)
    cond = (rng > 1e-12) & (body > 0) & (lower_wick >= 2.0 * body) & (upper_wick <= 0.5 * body) & uptrend
    return np.where(cond, 1.0, 0.0)


def pattern_shooting_star(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """Shooting Star: long upper wick >= 2x body near bottom of range after upswing (1.0/0.0)."""
    rng = high_a - low_a
    body = np.abs(close_a - open_a)
    lower_wick = np.minimum(open_a, close_a) - low_a
    upper_wick = high_a - np.maximum(open_a, close_a)
    prev_c = _shift1(close_a, len(close_a))
    uptrend = np.isfinite(prev_c) & (close_a > prev_c)
    cond = (rng > 1e-12) & (body > 0) & (upper_wick >= 2.0 * body) & (lower_wick <= 0.5 * body) & uptrend
    return np.where(cond, 1.0, 0.0)


def pattern_morning_star(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3-bar bullish Morning Star reversal (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    h1, l1 = _shift_n(high_a, 1, n), _shift_n(low_a, 1, n)
    bar2_bear = c2 < o2
    bar1_small = np.abs(c1 - o1) <= 0.35 * np.maximum(h1 - l1, 1e-12)
    bar0_bull = (close_a > open_a) & (close_a > 0.5 * (o2 + c2))
    return np.where(np.isfinite(c2) & bar2_bear & bar1_small & bar0_bull, 1.0, 0.0)


def pattern_evening_star(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3-bar bearish Evening Star reversal (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    h1, l1 = _shift_n(high_a, 1, n), _shift_n(low_a, 1, n)
    bar2_bull = c2 > o2
    bar1_small = np.abs(c1 - o1) <= 0.35 * np.maximum(h1 - l1, 1e-12)
    bar0_bear = (close_a < open_a) & (close_a < 0.5 * (o2 + c2))
    return np.where(np.isfinite(c2) & bar2_bull & bar1_small & bar0_bear, 1.0, 0.0)


def pattern_dark_cloud_cover(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """2-bar bearish Dark Cloud Cover reversal (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift1(open_a, n), _shift1(close_a, n)
    cond = np.isfinite(c1) & (c1 > o1) & (open_a > c1) & (close_a < 0.5 * (o1 + c1)) & (close_a > o1)
    return np.where(cond, 1.0, 0.0)


def pattern_piercing_line(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """2-bar bullish Piercing Line reversal (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift1(open_a, n), _shift1(close_a, n)
    cond = np.isfinite(c1) & (c1 < o1) & (open_a < c1) & (close_a > 0.5 * (o1 + c1)) & (close_a < o1)
    return np.where(cond, 1.0, 0.0)


def pattern_three_white_soldiers(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3 consecutive strong bullish bars with progressively higher closes (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    cond = (
        np.isfinite(c2)
        & (c2 > o2)
        & (c1 > o1)
        & (close_a > open_a)
        & (c1 > c2)
        & (close_a > c1)
    )
    return np.where(cond, 1.0, 0.0)


def pattern_three_black_crows(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3 consecutive strong bearish bars with progressively lower closes (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    cond = (
        np.isfinite(c2)
        & (c2 < o2)
        & (c1 < o1)
        & (close_a < open_a)
        & (c1 < c2)
        & (close_a < c1)
    )
    return np.where(cond, 1.0, 0.0)


def pattern_stick_sandwich(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3-bar Stick Sandwich: bearish, bullish, bearish with matching support closes (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    tol = np.maximum(np.abs(c2) * 0.0025, 1e-6)
    cond = np.isfinite(c2) & (c2 < o2) & (c1 > o1) & (close_a < open_a) & (np.abs(close_a - c2) <= tol)
    return np.where(cond, 1.0, 0.0)


def pattern_upside_gap_two_crows(open_a: np.ndarray, high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray) -> np.ndarray:
    """3-bar bearish Upside Gap Two Crows reversal (1.0/0.0)."""
    n = len(close_a)
    o1, c1 = _shift_n(open_a, 1, n), _shift_n(close_a, 1, n)
    o2, c2 = _shift_n(open_a, 2, n), _shift_n(close_a, 2, n)
    cond = (
        np.isfinite(c2)
        & (c2 > o2)
        & (c1 < o1)
        & (c1 > c2)
        & (close_a < open_a)
        & (open_a >= o1)
        & (close_a <= c1)
        & (close_a > c2)
    )
    return np.where(cond, 1.0, 0.0)


def pattern_breakaway_gap(
    open_a: np.ndarray,
    high_a: np.ndarray,
    low_a: np.ndarray,
    close_a: np.ndarray,
    vol_a: np.ndarray,
) -> np.ndarray:
    """Breakaway gap: opening gap beyond prior high/low with elevated volume or range (1.0/0.0)."""
    n = len(close_a)
    ph = _shift1(high_a, n)
    pl = _shift1(low_a, n)
    avg_vol = sma(vol_a, 20)
    gap_up_bar = (open_a > ph) & (close_a > open_a)
    gap_dn_bar = (open_a < pl) & (close_a < open_a)
    vol_ok = np.where(np.isfinite(avg_vol) & (avg_vol > 0), vol_a >= avg_vol, True)
    return np.where(np.isfinite(ph) & (gap_up_bar | gap_dn_bar) & vol_ok, 1.0, 0.0)


def pattern_consolidation(high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray, period: int = 10) -> np.ndarray:
    """Tight price range consolidation: N-bar range <= 1.5 * ATR(period) * 2 (1.0/0.0)."""
    p = max(3, int(period))
    hi = pd.Series(high_a).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)
    lo = pd.Series(low_a).rolling(p, min_periods=p).min().to_numpy(dtype=np.float64)
    span_pct = np.where(np.abs(close_a) > 1e-12, ((hi - lo) / close_a) * 100.0, np.nan)
    return np.where(np.isfinite(span_pct) & (span_pct <= 2.5), 1.0, 0.0)


def pattern_flat_base(high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray, period: int = 15) -> np.ndarray:
    """Horizontal Flat Base: N-bar high-low range <= 5% with close near upper half (1.0/0.0)."""
    p = max(5, int(period))
    hi = pd.Series(high_a).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)
    lo = pd.Series(low_a).rolling(p, min_periods=p).min().to_numpy(dtype=np.float64)
    span_pct = np.where(np.abs(close_a) > 1e-12, ((hi - lo) / close_a) * 100.0, np.nan)
    mid = 0.5 * (hi + lo)
    return np.where(np.isfinite(span_pct) & (span_pct <= 5.0) & (close_a >= mid), 1.0, 0.0)


def pattern_double_bottom(low_a: np.ndarray, close_a: np.ndarray, period: int = 20) -> np.ndarray:
    """W-shaped Double Bottom reversal: two similar lows separated by a bounce, closing above midpoint (1.0/0.0)."""
    p = max(6, int(period))
    half = p // 2
    lo_recent = pd.Series(low_a).rolling(half, min_periods=half).min().to_numpy(dtype=np.float64)
    lo_prior = _shift_n(lo_recent, half, len(low_a))
    mid_high = pd.Series(close_a).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)
    tol = np.maximum(np.abs(lo_prior) * 0.015, 1e-6)
    cond = (
        np.isfinite(lo_prior)
        & (np.abs(lo_recent - lo_prior) <= tol)
        & (close_a > 0.5 * (mid_high + lo_recent))
    )
    return np.where(cond, 1.0, 0.0)


def pattern_cup_and_handle(high_a: np.ndarray, low_a: np.ndarray, close_a: np.ndarray, period: int = 30) -> np.ndarray:
    """Cup and Handle bullish continuation: deep prior trough followed by tight handle near highs (1.0/0.0)."""
    p = max(12, int(period))
    h_span = max(3, p // 5)
    cup_hi = pd.Series(high_a).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)
    cup_lo = pd.Series(low_a).rolling(p, min_periods=p).min().to_numpy(dtype=np.float64)
    handle_lo = pd.Series(low_a).rolling(h_span, min_periods=h_span).min().to_numpy(dtype=np.float64)
    depth = cup_hi - cup_lo
    cond = (
        np.isfinite(cup_hi)
        & (depth > 1e-12)
        & (handle_lo >= cup_lo + 0.5 * depth)
        & (close_a >= cup_hi - 0.25 * depth)
    )
    return np.where(cond, 1.0, 0.0)


def pattern_head_and_shoulders(high_a: np.ndarray, close_a: np.ndarray, period: int = 20) -> np.ndarray:
    """Head and Shoulders bearish reversal: center peak higher than left/right shoulders with weak close (1.0/0.0)."""
    p = max(9, int(period))
    seg = max(3, p // 3)
    right_sh = pd.Series(high_a).rolling(seg, min_periods=seg).max().to_numpy(dtype=np.float64)
    head = _shift_n(right_sh, seg, len(high_a))
    left_sh = _shift_n(right_sh, 2 * seg, len(high_a))
    cond = np.isfinite(left_sh) & (head > left_sh) & (head > right_sh) & (close_a < 0.5 * (left_sh + right_sh))
    return np.where(cond, 1.0, 0.0)


def period_return_pct(dates: pd.Series, close_a: np.ndarray, mode: str = "YTD") -> np.ndarray:
    """Compute calendar YTD, QTD, or MTD percentage return from the first bar of each period."""
    c = np.asarray(close_a, dtype=np.float64)
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    dt = pd.to_datetime(dates)
    m = mode.strip().upper()
    if m == "YTD":
        keys = dt.dt.year.to_numpy()
    elif m == "QTD":
        keys = (dt.dt.year * 10 + dt.dt.quarter).to_numpy()
    else:
        keys = (dt.dt.year * 100 + dt.dt.month).to_numpy()

    out = np.zeros(n, dtype=np.float64)
    anchor = c[0]
    prev_key = keys[0]
    for i in range(n):
        if keys[i] != prev_key:
            anchor = c[i]
            prev_key = keys[i]
        out[i] = ((c[i] - anchor) / anchor) * 100.0 if abs(anchor) > 1e-12 else 0.0
    return out


def macro_event_flag(dates: pd.Series, event_name: str) -> np.ndarray:
    """Deterministic US macro calendar & report-day flag (1.0/0.0) for StratGenV3 macro signals."""
    dt = pd.to_datetime(dates)
    wd = dt.dt.dayofweek.to_numpy()  # Mon=0 .. Sun=6
    day = dt.dt.day.to_numpy()
    month = dt.dt.month.to_numpy()
    ev = event_name.strip().upper()

    if ev == "ISOPEXREPORT":
        cond = (wd == 4) & (day >= 15) & (day <= 21)
    elif ev == "ISJOBS":
        cond = (wd == 4) & (day >= 1) & (day <= 7)
    elif ev == "ISOILEIACRUDEREPORT":
        cond = wd == 2  # Wednesday
    elif ev == "ISNATGASEIASTORAGEREPORT":
        cond = wd == 3  # Thursday
    elif ev == "ISISM":
        cond = (wd < 5) & (day <= 3)
    elif ev == "ISCPI":
        cond = (wd < 5) & (day >= 11) & (day <= 14)
    elif ev == "ISPPI":
        cond = (wd < 5) & (day >= 12) & (day <= 15)
    elif ev == "ISHOUSING":
        cond = (wd < 5) & (day >= 17) & (day <= 20)
    elif ev == "ISHOLIDAY":
        cond = (
            ((month == 1) & (day <= 2))
            | ((month == 7) & (day >= 3) & (day <= 5))
            | ((month == 11) & (day >= 22) & (day <= 28) & (wd >= 3))
            | ((month == 12) & (day >= 24) & (day <= 26))
        )
    else:
        cond = np.zeros(len(dt), dtype=bool)
    return np.where(cond, 1.0, 0.0)


def _resolve_series_and_params(default_series: np.ndarray, args: tuple) -> tuple[np.ndarray, list]:
    """Allow optional price-series array as first or last arg: e.g. RSI(14), RSI(Low, 14), RSI(14, Low)."""
    if not args:
        return default_series, []
    if isinstance(args[0], np.ndarray):
        return args[0], list(args[1:])
    if isinstance(args[-1], np.ndarray):
        return args[-1], list(args[:-1])
    return default_series, list(args)


def _shift_n(arr: Any, k: int, n: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a), dtype=np.float64)
    out = np.empty_like(a)
    kk = max(1, int(k))
    if kk >= n:
        out[:] = np.nan
    else:
        out[:kk] = np.nan
        out[kk:] = a[:-kk]
    return out


def _shift1(arr: Any, n: int) -> np.ndarray:
    return _shift_n(arr, 1, n)


def cross_above(a: Any, b: Any, n: int) -> np.ndarray:
    """Return a boolean array that is True on bars where series `a` crosses above series `b`."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return (a_arr > b_arr) & (_shift1(a_arr, n) <= _shift1(b_arr, n))


def cross_below(a: Any, b: Any, n: int) -> np.ndarray:
    """Return a boolean array that is True on bars where series `a` crosses below series `b`."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return (a_arr < b_arr) & (_shift1(a_arr, n) >= _shift1(b_arr, n))


def mirror_rule_to_short(expr: Optional[str], preserve_price_source: bool = False) -> Optional[str]:
    """
    StratGenV3 Directional Mirror: converts a Long rule expression into its symmetric Short counterpart.
    Example:
      'Open > KeltnerUpper(30, 2.5) && PrevOpen1 < KeltnerUpper(30, 2.5)'
      -> 'Open < KeltnerLower(30, 2.5) && PrevOpen1 > KeltnerLower(30, 2.5)'
    """
    if not expr or not expr.strip():
        return None
    s = expr.strip()

    # Token-safe temporary placeholder swaps so replacements don't collide
    swaps = [
        ("KeltnerUpper", "KeltnerLower"),
        ("KELTNER_UPPER", "KELTNER_LOWER"),
        ("BollingerBandUpper", "BollingerBandLower"),
        ("BB_UPPER", "BB_LOWER"),
        ("DonchianHigh", "DonchianLow"),
        ("DONCHIAN_HIGH", "DONCHIAN_LOW"),
        ("Highest", "Lowest"),
        ("VWAPUpperStdDev1", "VWAPLowerStdDev1"),
        ("VWAPUpperStdDev2", "VWAPLowerStdDev2"),
        ("VWAPUpperStdDev3", "VWAPLowerStdDev3"),
        ("VWAPUpperStdDev", "VWAPLowerStdDev"),
        ("PivotPointR1", "PivotPointS1"),
        ("PivotPointR2", "PivotPointS2"),
        ("FibR1", "FibS1"),
        ("FibR2", "FibS2"),
        ("R1", "S1"),
        ("R2", "S2"),
        ("GapUp", "GapDown"),
        ("DayGapUp", "DayGapDown"),
        ("ConsecutiveHigherCloses", "ConsecutiveLowerCloses"),
        ("BullishBodyPercent", "BearishBodyPercent"),
        ("UpperWickPercent", "LowerWickPercent"),
        ("Resistance", "Support"),
        ("ElliottWaveBullishRetrace382", "ElliottWaveBearishRetrace382"),
        ("ElliottWaveBullishRetrace500", "ElliottWaveBearishRetrace500"),
        ("ElliottWaveBullishRetrace618", "ElliottWaveBearishRetrace618"),
        ("Hammer", "ShootingStar"),
        ("MorningStar", "EveningStar"),
        ("PiercingLine", "DarkCloudCover"),
        ("ThreeWhiteSoldiers", "ThreeBlackCrows"),
        ("CrossAbove", "CrossBelow"),
    ]
    if not preserve_price_source:
        swaps.extend([
            ("PrevHigh1", "PrevLow1"),
            ("High", "Low"),
        ])
    for a, b in swaps:
        tok = f"__SWAP_{a}__"
        s = re.sub(rf"\b{a}\b", tok, s)
        s = re.sub(rf"\b{b}\b", a, s)
        s = s.replace(tok, b)

    # Flip comparison operators safely
    s = s.replace(">=", "__GTE__").replace("<=", "__LTE__")
    s = s.replace(">", "__GT__").replace("<", "__LT__")
    s = s.replace("__GTE__", "<=").replace("__LTE__", ">=")
    s = s.replace("__GT__", "<").replace("__LT__", ">")
    return s


# Safe AST whitelist for rule expressions
_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.UAdd,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
    ast.BitAnd,
    ast.BitOr,
    ast.Invert,
)


def normalize_rule_expression(expr: str) -> str:
    """Normalize C#/Roslyn boolean operators (&&, ||, !) to bitwise/vectorized Python syntax."""
    s = expr.strip()
    s = re.sub(r"&&", " & ", s)
    s = re.sub(r"\|\|", " | ", s)
    # Replace standalone logical keywords with bitwise operators for NumPy array evaluation
    s = re.sub(r"\band\b", "&", s, flags=re.IGNORECASE)
    s = re.sub(r"\bor\b", "|", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnot\s+", "~", s, flags=re.IGNORECASE)
    s = re.sub(r"!(?!=)", "~", s)
    return s


def _parenthesize_comparisons(tree: ast.AST) -> ast.AST:
    """Ensure `&` and `|` work safely around comparisons by checking AST node types."""
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Disallowed syntax element in rule expression: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"Disallowed identifier: {node.id}")
    return tree


def validate_rule_expression(expr: str) -> Dict[str, Any]:
    """Validate a strategy rule expression against the safe AST whitelist."""
    if not expr or not expr.strip():
        return {"valid": False, "error": "Rule expression is empty."}
    try:
        # First check Python boolean syntax before converting to bitwise
        py_expr = re.sub(r"&&", " and ", expr.strip())
        py_expr = re.sub(r"\|\|", " or ", py_expr)
        py_expr = re.sub(r"!(?!=)", " not ", py_expr)
        tree = ast.parse(py_expr, mode="eval")
        _parenthesize_comparisons(tree)
        return {"valid": True, "normalized": py_expr}
    except Exception as ex:
        return {"valid": False, "error": str(ex)}


class _VectorBoolTransformer(ast.NodeTransformer):
    """Transforms Python `and`/`or`/`not` AST nodes into NumPy vectorized `&`/`|`/`~`."""

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        op = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
        res = node.values[0]
        for val in node.values[1:]:
            res = ast.BinOp(left=res, op=op, right=val)
        return res

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.UnaryOp(op=ast.Invert(), operand=node.operand)
        return node


def evaluate_rule(
    df: pd.DataFrame,
    expr: str,
    custom_signals: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """Safely evaluate a strategy rule expression over OHLCV bars, returning a bool array."""
    if not expr or not expr.strip():
        return np.zeros(len(df), dtype=bool)

    check = validate_rule_expression(expr)
    if not check["valid"]:
        raise ValueError(f"Invalid rule expression '{expr}': {check['error']}")

    tree = ast.parse(check["normalized"], mode="eval")
    tree = _VectorBoolTransformer().visit(tree)
    ast.fix_missing_locations(tree)

    open_a = df["Open"].to_numpy(dtype=np.float64)
    high_a = df["High"].to_numpy(dtype=np.float64)
    low_a = df["Low"].to_numpy(dtype=np.float64)
    close_a = df["Close"].to_numpy(dtype=np.float64)
    vol_a = df["Volume"].to_numpy(dtype=np.float64)
    typical_a = (high_a + low_a + close_a) / 3.0
    median_a = (high_a + low_a) / 2.0
    weighted_a = (high_a + low_a + 2.0 * close_a) / 4.0
    dates_s = df["Date"]
    dt_s = pd.to_datetime(dates_s)
    ohlc4_a = (open_a + high_a + low_a + close_a) / 4.0
    n_bars = len(df)

    def _call_1p(fn: Callable, default_p: int):
        def _inner(*args: Any) -> np.ndarray:
            ser, params = _resolve_series_and_params(close_a, args)
            p = int(params[0]) if params else default_p
            return fn(ser, p)
        return _inner

    def _call_bb(fn: Callable):
        def _inner(*args: Any) -> np.ndarray:
            ser, params = _resolve_series_and_params(close_a, args)
            p = int(params[0]) if len(params) >= 1 else 20
            m = float(params[1]) if len(params) >= 2 else 2.0
            return fn(ser, p, m)
        return _inner

    def _call_macd(*args: Any) -> np.ndarray:
        ser, params = _resolve_series_and_params(close_a, args)
        f = int(params[0]) if len(params) >= 1 else 12
        s = int(params[1]) if len(params) >= 2 else 26
        sig = int(params[2]) if len(params) >= 3 else 9
        return macd(ser, f, s, sig)

    def _call_macd_signal(*args: Any) -> np.ndarray:
        ser, params = _resolve_series_and_params(close_a, args)
        f = int(params[0]) if len(params) >= 1 else 12
        s = int(params[1]) if len(params) >= 2 else 26
        sig = int(params[2]) if len(params) >= 3 else 9
        return macd_signal(ser, f, s, sig)

    def _call_macd_hist(*args: Any) -> np.ndarray:
        ser, params = _resolve_series_and_params(close_a, args)
        f = int(params[0]) if len(params) >= 1 else 12
        s = int(params[1]) if len(params) >= 2 else 26
        sig = int(params[2]) if len(params) >= 3 else 9
        return macd_hist(ser, f, s, sig)

    def _call_vwap(*args: Any) -> np.ndarray:
        px = None
        period = None
        for a in args:
            if isinstance(a, np.ndarray):
                px = a
            else:
                period = int(a)
        return vwap(dates_s, high_a, low_a, close_a, vol_a, price_series=px, period=period)

    def _call_vroc(*args: Any) -> np.ndarray:
        _, params = _resolve_series_and_params(vol_a, args)
        p = int(params[0]) if len(params) >= 1 else 14
        sm = int(params[1]) if len(params) >= 2 else 1
        return vroc(vol_a, p, sm)

    def _call_tsf(*args: Any) -> np.ndarray:
        ser, params = _resolve_series_and_params(close_a, args)
        p = int(params[0]) if len(params) >= 1 else 14
        f = int(params[1]) if len(params) >= 2 else 1
        return time_series_forecast(ser, p, f)

    env: Dict[str, Any] = {
        "Open": open_a,
        "High": high_a,
        "Low": low_a,
        "Close": close_a,
        "Volume": vol_a,
        "Typical": typical_a,
        "Median": median_a,
        "Weighted": weighted_a,
        "PrevOpen1": _shift1(open_a, n_bars),
        "PrevHigh1": _shift1(high_a, n_bars),
        "PrevLow1": _shift1(low_a, n_bars),
        "PrevClose1": _shift1(close_a, n_bars),
        "PrevVolume1": _shift1(vol_a, n_bars),
        **{f"PrevOpen{k}": _shift_n(open_a, k, n_bars) for k in range(2, 6)},
        **{f"PrevHigh{k}": _shift_n(high_a, k, n_bars) for k in range(2, 6)},
        **{f"PrevLow{k}": _shift_n(low_a, k, n_bars) for k in range(2, 6)},
        **{f"PrevClose{k}": _shift_n(close_a, k, n_bars) for k in range(2, 6)},
        **{f"PrevVolume{k}": _shift_n(vol_a, k, n_bars) for k in range(2, 6)},
        "CrossAbove": lambda a, b: cross_above(a, b, n_bars),
        "CrossBelow": lambda a, b: cross_below(a, b, n_bars),
        "KeltnerUpper": lambda p=20, m=2.0: keltner_upper(high_a, low_a, close_a, p, m),
        "KeltnerMiddle": lambda p=20: sma(typical_a, p),
        "KeltnerLower": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "KELTNER_UPPER": lambda p=20, m=2.0: keltner_upper(high_a, low_a, close_a, p, m),
        "KELTNER_MID": lambda p=20: sma(typical_a, p),
        "KELTNER_LOWER": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "ChoppinessIndex": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "CHOPPINESSINDEX": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "CHOP": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "VWAP": _call_vwap,
        "SESSION_VWAP": _call_vwap,
        "VWAPUpperStdDev": lambda m=1.0: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, m, True),
        "VWAPLowerStdDev": lambda m=1.0: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, m, False),
        "VWAPUpperStdDev1": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 1.0, True),
        "VWAPUpperStdDev2": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 2.0, True),
        "VWAPUpperStdDev3": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 3.0, True),
        "VWAPLowerStdDev1": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 1.0, False),
        "VWAPLowerStdDev2": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 2.0, False),
        "VWAPLowerStdDev3": lambda: vwap_stddev_band(dates_s, high_a, low_a, close_a, vol_a, 3.0, False),
        "PivotPoint": lambda: pivot_level(high_a, low_a, close_a, "PP"),
        "PivotPointR1": lambda: pivot_level(high_a, low_a, close_a, "R1"),
        "PivotPointR2": lambda: pivot_level(high_a, low_a, close_a, "R2"),
        "PivotPointS1": lambda: pivot_level(high_a, low_a, close_a, "S1"),
        "PivotPointS2": lambda: pivot_level(high_a, low_a, close_a, "S2"),
        "R1": lambda: pivot_level(high_a, low_a, close_a, "R1"),
        "R2": lambda: pivot_level(high_a, low_a, close_a, "R2"),
        "S1": lambda: pivot_level(high_a, low_a, close_a, "S1"),
        "S2": lambda: pivot_level(high_a, low_a, close_a, "S2"),
        "FibPivotPoint": lambda: pivot_level(high_a, low_a, close_a, "PP"),
        "FibR1": lambda: pivot_level(high_a, low_a, close_a, "FIBR1"),
        "FibR2": lambda: pivot_level(high_a, low_a, close_a, "FIBR2"),
        "FibS1": lambda: pivot_level(high_a, low_a, close_a, "FIBS1"),
        "FibS2": lambda: pivot_level(high_a, low_a, close_a, "FIBS2"),
        "VROC": _call_vroc,
        "VOLUME_ROC": _call_vroc,
        "LinearRegression": _call_1p(linear_regression, 14),
        "LINEARREGRESSION": _call_1p(linear_regression, 14),
        "LinReg": _call_1p(linear_regression, 14),
        "LINREG": _call_1p(linear_regression, 14),
        "MLR": _call_1p(linear_regression, 14),
        "TimeSeriesForecast": _call_tsf,
        "TIMESERIESFORECAST": _call_tsf,
        "TSF": _call_tsf,
        "Forecast": _call_tsf,
        "LinearRegressionSlope": _call_1p(linear_regression_slope, 14),
        "LINEARREGRESSIONSLOPE": _call_1p(linear_regression_slope, 14),
        "LRS": _call_1p(linear_regression_slope, 14),
        "SMA": _call_1p(sma, 20),
        "EMA": _call_1p(ema, 20),
        "WMA": _call_1p(wma, 20),
        "HMA": _call_1p(hma, 20),
        "ZLEMA": _call_1p(zlema, 20),
        "KAMA": _call_1p(kama, 10),
        "PSAR": lambda step=0.02, max_af=0.20: psar(high_a, low_a, step, max_af),
        "Psar": lambda step=0.02, max_af=0.20: psar(high_a, low_a, step, max_af),
        "SuperTrend": lambda p=10, m=3.0: supertrend(high_a, low_a, close_a, p, m),
        "SUPERTREND": lambda p=10, m=3.0: supertrend(high_a, low_a, close_a, p, m),
        "CCI": lambda p=20: cci(high_a, low_a, close_a, p),
        "MFI": lambda p=14: mfi(high_a, low_a, close_a, vol_a, p),
        "ADX": lambda p=14: adx(high_a, low_a, close_a, p),
        "Hurst": lambda p=20: hurst_exponent(high_a, low_a, close_a, p),
        "HURST": lambda p=20: hurst_exponent(high_a, low_a, close_a, p),
        "RSI": _call_1p(rsi, 14),
        "MACD": _call_macd,
        "MACDSignal": _call_macd_signal,
        "MACDSIGNAL": _call_macd_signal,
        "MACDHist": _call_macd_hist,
        "MACDHIST": _call_macd_hist,
        "MACDDiff": _call_macd_hist,
        "MOM": _call_1p(mom, 10),
        "ROC": _call_1p(roc, 10),
        "STOCH_K": lambda p=14: stoch_k(high_a, low_a, close_a, p),
        "StochK": lambda p=14: stoch_k(high_a, low_a, close_a, p),
        "STOCH_D": lambda p=14, sm=3: stoch_d(high_a, low_a, close_a, p, sm),
        "StochD": lambda p=14, sm=3: stoch_d(high_a, low_a, close_a, p, sm),
        "ATR": lambda p=14: atr(high_a, low_a, close_a, p),
        "ZSCORE": _call_1p(zscore, 20),
        "ZScore": _call_1p(zscore, 20),
        "BB_UPPER": _call_bb(bb_upper),
        "BB_MID": _call_1p(sma, 20),
        "BB_LOWER": _call_bb(bb_lower),
        "BollingerBandUpper": _call_bb(bb_upper),
        "BollingerBandMiddle": lambda p=20, m=2.0: sma(close_a, p),
        "BollingerBandLower": _call_bb(bb_lower),
        "DONCHIAN_HIGH": lambda p=20: donchian_high(high_a, p),
        "DONCHIAN_MID": lambda p=20: 0.5 * (donchian_high(high_a, p) + donchian_low(low_a, p)),
        "DONCHIAN_LOW": lambda p=20: donchian_low(low_a, p),
        "DonchianHigh": lambda p=20: donchian_high(high_a, p),
        "DonchianMid": lambda p=20: 0.5 * (donchian_high(high_a, p) + donchian_low(low_a, p)),
        "DonchianLow": lambda p=20: donchian_low(low_a, p),
        "Highest": lambda p=20: donchian_high(high_a, p),
        "Lowest": lambda p=20: donchian_low(low_a, p),
        "GapUp": lambda pct=0.5: gap_up(open_a, close_a, pct),
        "GAPUP": lambda pct=0.5: gap_up(open_a, close_a, pct),
        "GapDown": lambda pct=0.5: gap_down(open_a, close_a, pct),
        "GAPDOWN": lambda pct=0.5: gap_down(open_a, close_a, pct),
        "PrevDayClose": prev_day_close(dates_s, close_a),
        "DayOpen": day_open(dates_s, open_a),
        "SessionGapPct": session_gap_pct(dates_s, open_a, close_a),
        "GapFromPrevDayPct": gap_from_prev_day_pct(dates_s, close_a),
        "DayGapDown": lambda pct=0.25: day_gap_down(dates_s, open_a, close_a, pct),
        "DAYGAPDOWN": lambda pct=0.25: day_gap_down(dates_s, open_a, close_a, pct),
        "DayGapUp": lambda pct=0.25: day_gap_up(dates_s, open_a, close_a, pct),
        "DAYGAPUP": lambda pct=0.25: day_gap_up(dates_s, open_a, close_a, pct),
        "ConsecutiveHigherCloses": lambda bars=3: consecutive_higher_closes(close_a, bars),
        "ConsecutiveLowerCloses": lambda bars=3: consecutive_lower_closes(close_a, bars),
        # Bar Geometry & OHLC4
        "OHLC": ohlc4_a,
        "OHLC4": ohlc4_a,
        "BarRangePercent": lambda: bar_range_percent(open_a, high_a, low_a),
        "BullishBodyPercent": lambda: bullish_body_percent(open_a, close_a),
        "BearishBodyPercent": lambda: bearish_body_percent(open_a, close_a),
        "UpperWickPercent": lambda: upper_wick_percent(open_a, high_a, close_a),
        "LowerWickPercent": lambda: lower_wick_percent(open_a, low_a, close_a),
        # Elliott Wave & Support/Resistance
        "ElliottWaveBullishRetrace382": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.382, True),
        "ElliottWaveBullishRetrace500": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.500, True),
        "ElliottWaveBullishRetrace618": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.618, True),
        "ElliottWaveBearishRetrace382": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.382, False),
        "ElliottWaveBearishRetrace500": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.500, False),
        "ElliottWaveBearishRetrace618": lambda p=20: elliott_wave_retrace(high_a, low_a, p, 0.618, False),
        "ElliottWaveImpulseExpansion": lambda p=20: elliott_wave_impulse_expansion(high_a, low_a, p),
        "ElliottWaveCorrectiveCompression": lambda p=20: elliott_wave_corrective_compression(high_a, low_a, p),
        "Support": lambda p=20: support_level(low_a, p),
        "Resistance": lambda p=20: resistance_level(high_a, p),
        # Candlestick & Structural Chart Patterns
        "Doji": lambda: pattern_doji(open_a, high_a, low_a, close_a),
        "Hammer": lambda: pattern_hammer(open_a, high_a, low_a, close_a),
        "InvertedHammer": lambda: pattern_inverted_hammer(open_a, high_a, low_a, close_a),
        "HangingMan": lambda: pattern_hanging_man(open_a, high_a, low_a, close_a),
        "ShootingStar": lambda: pattern_shooting_star(open_a, high_a, low_a, close_a),
        "MorningStar": lambda: pattern_morning_star(open_a, high_a, low_a, close_a),
        "EveningStar": lambda: pattern_evening_star(open_a, high_a, low_a, close_a),
        "DarkCloudCover": lambda: pattern_dark_cloud_cover(open_a, high_a, low_a, close_a),
        "PiercingLine": lambda: pattern_piercing_line(open_a, high_a, low_a, close_a),
        "ThreeWhiteSoldiers": lambda: pattern_three_white_soldiers(open_a, high_a, low_a, close_a),
        "ThreeBlackCrows": lambda: pattern_three_black_crows(open_a, high_a, low_a, close_a),
        "StickSandwich": lambda: pattern_stick_sandwich(open_a, high_a, low_a, close_a),
        "UpsideGapTwoCrows": lambda: pattern_upside_gap_two_crows(open_a, high_a, low_a, close_a),
        "BreakawayGap": lambda: pattern_breakaway_gap(open_a, high_a, low_a, close_a, vol_a),
        "Consolidation": lambda p=10: pattern_consolidation(high_a, low_a, close_a, p),
        "FlatBase": lambda p=15: pattern_flat_base(high_a, low_a, close_a, p),
        "DoubleBottom": lambda p=20: pattern_double_bottom(low_a, close_a, p),
        "CupAndHandle": lambda p=30: pattern_cup_and_handle(high_a, low_a, close_a, p),
        "HeadAndShoulders": lambda p=20: pattern_head_and_shoulders(high_a, close_a, p),
        # Periodic Returns & Calendar / Time / Macro Filters
        "YTD": lambda: period_return_pct(dates_s, close_a, "YTD"),
        "QTD": lambda: period_return_pct(dates_s, close_a, "QTD"),
        "MTD": lambda: period_return_pct(dates_s, close_a, "MTD"),
        "DayOfWeek": dt_s.dt.dayofweek.to_numpy(dtype=np.float64),
        "Monday": 0.0,
        "Tuesday": 1.0,
        "Wednesday": 2.0,
        "Thursday": 3.0,
        "Friday": 4.0,
        "Saturday": 5.0,
        "Sunday": 6.0,
        "Month": dt_s.dt.month.to_numpy(dtype=np.float64),
        "January": 1.0,
        "February": 2.0,
        "March": 3.0,
        "April": 4.0,
        "May": 5.0,
        "June": 6.0,
        "July": 7.0,
        "August": 8.0,
        "September": 9.0,
        "October": 10.0,
        "November": 11.0,
        "December": 12.0,
        "Quarter": dt_s.dt.quarter.to_numpy(dtype=np.float64),
        "Hour": dt_s.dt.hour.to_numpy(dtype=np.float64),
        "Minute": dt_s.dt.minute.to_numpy(dtype=np.float64),
        "TimeHHMM": (dt_s.dt.hour * 100 + dt_s.dt.minute).to_numpy(dtype=np.float64),
        "IsOPEXReport": lambda: macro_event_flag(dates_s, "IsOPEXReport"),
        "IsJobs": lambda: macro_event_flag(dates_s, "IsJobs"),
        "IsOilEIACrudeReport": lambda: macro_event_flag(dates_s, "IsOilEIACrudeReport"),
        "IsNatGasEIAStorageReport": lambda: macro_event_flag(dates_s, "IsNatGasEIAStorageReport"),
        "IsCPI": lambda: macro_event_flag(dates_s, "IsCPI"),
        "IsPPI": lambda: macro_event_flag(dates_s, "IsPPI"),
        "IsISM": lambda: macro_event_flag(dates_s, "IsISM"),
        "IsHousing": lambda: macro_event_flag(dates_s, "IsHousing"),
        "IsHoliday": lambda: macro_event_flag(dates_s, "IsHoliday"),
    }

    if custom_signals:
        for cname, cexpr in custom_signals.items():
            if cname not in env:
                env[cname] = evaluate_rule(df, cexpr)

    compiled = compile(tree, filename="<stratgen_rule>", mode="eval")
    result = eval(compiled, {"__builtins__": {}}, env)  # noqa: S307 (AST-whitelisted)
    arr = np.asarray(result, dtype=bool)
    if arr.shape != (len(df),):
        arr = np.full(len(df), bool(arr), dtype=bool)
    return arr
