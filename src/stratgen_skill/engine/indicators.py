"""Vectorized NumPy technical indicators and safe AST rule expression compiler."""

from __future__ import annotations

import ast
import re
from typing import Dict, Any, Callable, List, Optional

import numpy as np
import pandas as pd


SIGNAL_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "MovingAverage": [
        {"name": "SMA", "params": ["period"], "default": [20], "description": "Simple Moving Average"},
        {"name": "EMA", "params": ["period"], "default": [20], "description": "Exponential Moving Average"},
        {"name": "WMA", "params": ["period"], "default": [20], "description": "Weighted Moving Average"},
        {"name": "HMA", "params": ["period"], "default": [20], "description": "Hull Moving Average"},
        {"name": "ZLEMA", "params": ["period"], "default": [20], "description": "Zero-Lag EMA (NT8 parity)"},
    ],
    "BandsAndChannels": [
        {"name": "BB_UPPER", "params": ["period", "mult"], "default": [20, 2.0], "description": "Bollinger Upper Band"},
        {"name": "BB_MID", "params": ["period"], "default": [20], "description": "Bollinger Middle Band"},
        {"name": "BB_LOWER", "params": ["period", "mult"], "default": [20, 2.0], "description": "Bollinger Lower Band"},
        {"name": "KeltnerUpper", "params": ["period", "mult"], "default": [20, 2.0], "description": "Keltner Channel Upper (SMA(Typical) + mult * SMA(High - Low), NT8/Desktop parity)"},
        {"name": "KeltnerLower", "params": ["period", "mult"], "default": [20, 2.0], "description": "Keltner Channel Lower (SMA(Typical) - mult * SMA(High - Low), NT8/Desktop parity)"},
        {"name": "DONCHIAN_HIGH", "params": ["period"], "default": [20], "description": "Donchian Channel High (prior N bars)"},
        {"name": "DONCHIAN_LOW", "params": ["period"], "default": [20], "description": "Donchian Channel Low (prior N bars)"},
    ],
    "Oscillators": [
        {"name": "RSI", "params": ["period"], "default": [14], "description": "Relative Strength Index"},
        {"name": "MACD", "params": ["fast", "slow", "signal"], "default": [12, 26, 9], "description": "MACD Line"},
        {"name": "MOM", "params": ["period"], "default": [10], "description": "Momentum (Close - Close[N])"},
        {"name": "ROC", "params": ["period"], "default": [10], "description": "Rate of Change (%)"},
        {"name": "STOCH_K", "params": ["period"], "default": [14], "description": "Fast Stochastic %K"},
    ],
    "MeanReversionAndVolatility": [
        {"name": "ZSCORE", "params": ["period"], "default": [20], "description": "Rolling Z-Score (Price - Mean) / StdDev"},
        {"name": "ATR", "params": ["period"], "default": [14], "description": "Average True Range"},
        {"name": "ChoppinessIndex", "params": ["period"], "default": [14], "description": "Choppiness Index (0-100: low = trending, high = choppy/sideways)"},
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
}


def sma(series: np.ndarray, period: int) -> np.ndarray:
    p = max(1, int(period))
    return pd.Series(series).rolling(p, min_periods=p).mean().to_numpy(dtype=np.float64)


def ema(series: np.ndarray, period: int) -> np.ndarray:
    p = max(1, int(period))
    return pd.Series(series).ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)


def wma(series: np.ndarray, period: int) -> np.ndarray:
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
    p = max(2, int(period))
    half = max(1, p // 2)
    sqrt_p = max(1, int(np.sqrt(p)))
    raw = 2.0 * wma(series, half) - wma(series, p)
    return wma(raw, sqrt_p)


def zlema(series: np.ndarray, period: int) -> np.ndarray:
    p = max(2, int(period))
    lag = max(1, (p - 1) // 2)
    s = pd.Series(series)
    adjusted = s + (s - s.shift(lag))
    return adjusted.ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)


def rsi(series: np.ndarray, period: int = 14) -> np.ndarray:
    p = max(2, int(period))
    delta = pd.Series(series).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean()
    avg_loss = loss.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0).to_numpy(dtype=np.float64)


def macd(series: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    return ema(series, fast) - ema(series, slow)


def mom(series: np.ndarray, period: int = 10) -> np.ndarray:
    p = max(1, int(period))
    return pd.Series(series).diff(p).to_numpy(dtype=np.float64)


def roc(series: np.ndarray, period: int = 10) -> np.ndarray:
    p = max(1, int(period))
    return (pd.Series(series).pct_change(p) * 100.0).to_numpy(dtype=np.float64)


def stoch_k(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    p = max(2, int(period))
    hh = pd.Series(high).rolling(p, min_periods=p).max()
    ll = pd.Series(low).rolling(p, min_periods=p).min()
    denom = (hh - ll).replace(0.0, np.nan)
    return (((pd.Series(close) - ll) / denom) * 100.0).fillna(50.0).to_numpy(dtype=np.float64)


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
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
    p = max(2, int(period))
    s = pd.Series(series)
    mean = s.rolling(p, min_periods=p).mean()
    std = s.rolling(p, min_periods=p).std(ddof=0).replace(0.0, np.nan)
    return ((s - mean) / std).to_numpy(dtype=np.float64)


def bb_upper(series: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    p = max(2, int(period))
    s = pd.Series(series)
    return (s.rolling(p, min_periods=p).mean() + float(mult) * s.rolling(p, min_periods=p).std(ddof=0)).to_numpy(dtype=np.float64)


def bb_lower(series: np.ndarray, period: int = 20, mult: float = 2.0) -> np.ndarray:
    p = max(2, int(period))
    s = pd.Series(series)
    return (s.rolling(p, min_periods=p).mean() - float(mult) * s.rolling(p, min_periods=p).std(ddof=0)).to_numpy(dtype=np.float64)


def donchian_high(high: np.ndarray, period: int = 20) -> np.ndarray:
    p = max(1, int(period))
    return pd.Series(high).shift(1).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)


def donchian_low(low: np.ndarray, period: int = 20) -> np.ndarray:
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
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return (a_arr > b_arr) & (_shift1(a_arr, n) <= _shift1(b_arr, n))


def cross_below(a: Any, b: Any, n: int) -> np.ndarray:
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
        "KeltnerLower": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "KELTNER_UPPER": lambda p=20, m=2.0: keltner_upper(high_a, low_a, close_a, p, m),
        "KELTNER_LOWER": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "ChoppinessIndex": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "CHOPPINESSINDEX": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "CHOP": lambda p=14: choppiness_index(high_a, low_a, close_a, p),
        "VWAP": _call_vwap,
        "SESSION_VWAP": _call_vwap,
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
        "RSI": _call_1p(rsi, 14),
        "MACD": _call_macd,
        "MOM": _call_1p(mom, 10),
        "ROC": _call_1p(roc, 10),
        "STOCH_K": lambda p=14: stoch_k(high_a, low_a, close_a, p),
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
        "DONCHIAN_LOW": lambda p=20: donchian_low(low_a, p),
        "DonchianHigh": lambda p=20: donchian_high(high_a, p),
        "DonchianLow": lambda p=20: donchian_low(low_a, p),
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
