"""Vectorized NumPy technical indicators and safe AST rule expression compiler."""

from __future__ import annotations

import ast
import re
from typing import Dict, Any, Callable, List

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
        {"name": "ZSCORE", "params": ["period"], "default": [20], "description": "Rolling Z-Score (Close - Mean) / StdDev"},
        {"name": "ATR", "params": ["period"], "default": [14], "description": "Average True Range"},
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


def _shift1(arr: Any, n: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a), dtype=np.float64)
    out = np.empty_like(a)
    out[0] = np.nan
    out[1:] = a[:-1]
    return out


def cross_above(a: Any, b: Any, n: int) -> np.ndarray:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return (a_arr > b_arr) & (_shift1(a_arr, n) <= _shift1(b_arr, n))


def cross_below(a: Any, b: Any, n: int) -> np.ndarray:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return (a_arr < b_arr) & (_shift1(a_arr, n) >= _shift1(b_arr, n))


def mirror_rule_to_short(expr: Optional[str]) -> Optional[str]:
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
        ("PrevHigh1", "PrevLow1"),
        ("High", "Low"),
    ]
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
    n_bars = len(df)

    env: Dict[str, Any] = {
        "Open": open_a,
        "High": high_a,
        "Low": low_a,
        "Close": close_a,
        "Volume": vol_a,
        "PrevOpen1": _shift1(open_a, n_bars),
        "PrevHigh1": _shift1(high_a, n_bars),
        "PrevLow1": _shift1(low_a, n_bars),
        "PrevClose1": _shift1(close_a, n_bars),
        "PrevVolume1": _shift1(vol_a, n_bars),
        "CrossAbove": lambda a, b: cross_above(a, b, n_bars),
        "CrossBelow": lambda a, b: cross_below(a, b, n_bars),
        "KeltnerUpper": lambda p=20, m=2.0: keltner_upper(high_a, low_a, close_a, p, m),
        "KeltnerLower": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "KELTNER_UPPER": lambda p=20, m=2.0: keltner_upper(high_a, low_a, close_a, p, m),
        "KELTNER_LOWER": lambda p=20, m=2.0: keltner_lower(high_a, low_a, close_a, p, m),
        "SMA": lambda p=20: sma(close_a, p),
        "EMA": lambda p=20: ema(close_a, p),
        "WMA": lambda p=20: wma(close_a, p),
        "HMA": lambda p=20: hma(close_a, p),
        "ZLEMA": lambda p=20: zlema(close_a, p),
        "RSI": lambda p=14: rsi(close_a, p),
        "MACD": lambda f=12, s=26, sig=9: macd(close_a, f, s, sig),
        "MOM": lambda p=10: mom(close_a, p),
        "ROC": lambda p=10: roc(close_a, p),
        "STOCH_K": lambda p=14: stoch_k(high_a, low_a, close_a, p),
        "ATR": lambda p=14: atr(high_a, low_a, close_a, p),
        "ZSCORE": lambda p=20: zscore(close_a, p),
        "ZScore": lambda p=20: zscore(close_a, p),
        "BB_UPPER": lambda p=20, m=2.0: bb_upper(close_a, p, m),
        "BB_MID": lambda p=20: sma(close_a, p),
        "BB_LOWER": lambda p=20, m=2.0: bb_lower(close_a, p, m),
        "BollingerBandUpper": lambda p=20, m=2.0: bb_upper(close_a, p, m),
        "BollingerBandMiddle": lambda p=20, m=2.0: sma(close_a, p),
        "BollingerBandLower": lambda p=20, m=2.0: bb_lower(close_a, p, m),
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
