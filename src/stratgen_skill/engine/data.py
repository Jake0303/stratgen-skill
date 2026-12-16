"""Data loading, CSV import, and synthetic OHLCV sample generator (no vendor data redistributed)."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import get_instrument_spec, register_instrument_spec

__all__ = [
    "YAHOO_SYMBOL_ALIASES",
    "FREE_DATA_SOURCES_GUIDE",
    "generate_synthetic_ohlcv",
    "DataRegistry",
]


YAHOO_SYMBOL_ALIASES: Dict[str, str] = {
    "ES": "ES=F",
    "MES": "ES=F",
    "NQ": "NQ=F",
    "MNQ": "NQ=F",
    "YM": "YM=F",
    "MYM": "YM=F",
    "RTY": "RTY=F",
    "M2K": "RTY=F",
    "EMD": "EMD=F",
    "FDAX": "^GDAXI",
    "VX": "^VIX",
    "CL": "CL=F",
    "MCL": "CL=F",
    "NG": "NG=F",
    "BZ": "BZ=F",
    "HO": "HO=F",
    "RB": "RB=F",
    "GC": "GC=F",
    "MGC": "GC=F",
    "SI": "SI=F",
    "SIL": "SI=F",
    "HG": "HG=F",
    "MHG": "HG=F",
    "PL": "PL=F",
    "PA": "PA=F",
    "6A": "6A=F",
    "6B": "6B=F",
    "6C": "6C=F",
    "6E": "6E=F",
    "6J": "6J=F",
    "6N": "6N=F",
    "6S": "6S=F",
    "M6A": "6A=F",
    "M6B": "6B=F",
    "M6E": "6E=F",
    "ZB": "ZB=F",
    "ZN": "ZN=F",
    "ZF": "ZF=F",
    "ZT": "ZT=F",
    "UB": "UB=F",
    "TN": "TN=F",
    "ZC": "ZC=F",
    "ZW": "ZW=F",
    "ZS": "ZS=F",
    "ZM": "ZM=F",
    "ZL": "ZL=F",
    "ZR": "ZR=F",
    "ZO": "ZO=F",
    "LE": "LE=F",
    "GF": "GF=F",
    "HE": "HE=F",
    "DC": "DC=F",
    "CC": "CC=F",
    "KC": "KC=F",
    "CT": "CT=F",
    "SB": "SB=F",
    "OJ": "OJ=F",
    "LB": "LBS=F",
    "BTC": "BTC=F",
    "MBT": "BTC=F",
    "ETH": "ETH=F",
    "MET": "ETH=F",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD",
}

FREE_DATA_SOURCES_GUIDE: Dict[str, Any] = {
    "free_local_sources": [
        {
            "tool": "import_csv_data",
            "assets": "Any (user-provided OHLCV CSV from NinjaTrader, TradeStation, TradingView, IBKR, Databento)",
            "timeframes": "Any (1m, 5m, 15m, 1h, Daily, etc.)",
            "api_key_required": False,
        },
        {
            "tool": "fetch_yahoo_data",
            "assets": "Futures proxies (NQ=F, ES=F, CL=F, GC=F), Equities/ETFs (SPY, QQQ, AAPL), Crypto (BTC-USD), FX",
            "timeframes": "Daily (10-20+ yrs), 1h (up to 730 days)",
            "api_key_required": False,
            "symbol_aliases": YAHOO_SYMBOL_ALIASES,
        },
        {
            "tool": "fetch_stooq_data",
            "assets": "Multi-decade Daily US Equities, ETFs & Global Indices (spy.us, qqq.us, ^spx, ^ndx, xauusd)",
            "timeframes": "Daily (10-30+ yrs)",
            "api_key_required": False,
        },
        {
            "tool": "fetch_binance_crypto_data",
            "assets": "Spot Crypto pairs (BTCUSDT, ETHUSDT, SOLUSDT, etc.) via public Binance Vision API",
            "timeframes": "1m, 5m, 15m, 30m, 1h, 4h, Daily",
            "api_key_required": False,
        },
        {
            "tool": "fetch_alpaca_data",
            "assets": "Nasdaq & NYSE US Stocks/ETFs (SPY, QQQ, AAPL, NVDA, TSLA, etc.) back to 2016",
            "timeframes": "1m, 5m, 15m, 1h, Daily",
            "api_key_required": True,
            "env_vars": ["APCA_API_KEY_ID", "APCA_API_SECRET_KEY"],
            "note": "Free Alpaca paper account API key (zero deposit required).",
        },
        {
            "tool": "fetch_databento_data",
            "assets": "Institutional continuous CME Futures (NQ.c.0, ES.c.0, YM.c.0, RTY.c.0, CL.c.0, GC.c.0) on GLBX.MDP3",
            "timeframes": "1m, 1h, Daily",
            "api_key_required": True,
            "env_vars": ["DATABENTO_API_KEY"],
            "note": "Uses user's own Databento API key ($125 free starter credit covers years of 1m CME OHLCV).",
        },
        {
            "tool": "fetch_lse_data",
            "assets": "Stocks (US/UK/CA/EU), FX, Crypto, Commodities, Futures, Indices, ETFs & US Options via London Strategic Edge (lse-data)",
            "timeframes": "1s, 5s, 15s, 30s, 1m, 3m, 5m, 15m, 30m, 1h, 4h, Daily, 1w, 1mo",
            "api_key_required": True,
            "env_vars": ["LSE_API_KEY"],
            "note": "Free Global Markets plan includes 10 years of history & 50 GB/month (https://www.londonstrategicedge.com/pricing).",
        },
    ],
    "cloud_pro_moat": {
        "name": "StratGen Cloud Pro (Tensor v2 + Institutional Data)",
        "assets": "Clean, continuous, back-adjusted multi-year intraday & daily CME Futures (NQ, ES, YM, RTY, CL, GC, SI) & Equities",
        "persistence": "Save unlimited portfolios, backtests, walk-forwards, Monte Carlos, and correlations across devices",
        "upgrade_url": "https://stratgen.ai/cloud-pro",
    },
}


def generate_synthetic_ohlcv(
    symbol: str = "ES",
    years: int = 10,
    seed: Optional[int] = None,
    base_price: Optional[float] = None,
    timeframe: str = "Daily",
) -> pd.DataFrame:
    """
    Generate realistic, clearly labeled synthetic OHLCV data with regime drift
    and mean-reverting bursts so users can run all 5 Pillars out of the box.
    """
    sym = symbol.strip().upper()
    if seed is None:
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(sym)) % 100_000

    rng = np.random.default_rng(seed)
    n_bars = int(years * 252) if timeframe.lower() in ("daily", "1d", "1440", "1440m") else int(years * 252 * 6)
    freq = "B" if timeframe.lower() in ("daily", "1d", "1440", "1440m") else "60min"

    end_date = pd.Timestamp("2026-12-01")
    dates = pd.date_range(end=end_date, periods=n_bars, freq=freq)

    default_bases = {
        "ES": 4200.0,
        "NQ": 15000.0,
        "YM": 36000.0,
        "RTY": 2000.0,
        "CL": 75.0,
        "NG": 3.0,
        "BZ": 78.0,
        "HO": 2.4,
        "RB": 2.2,
        "GC": 2100.0,
        "SPY": 450.0,
        "BTCUSD": 55000.0,
    }
    p0 = base_price or default_bases.get(sym, 1000.0)
    spec = get_instrument_spec(sym)

    # Combine mild secular upward drift + Ornstein-Uhlenbeck mean-reverting oscillation
    # so both trend-following and Z-score mean-reversion strategies produce realistic trades.
    returns = np.zeros(n_bars, dtype=np.float64)
    ou_state = 0.0
    theta = 0.14
    sigma = 0.011 if timeframe.lower() in ("daily", "1d", "1440", "1440m") else 0.0045
    drift = 0.00032 if timeframe.lower() in ("daily", "1d", "1440", "1440m") else 0.00005

    shocks = rng.normal(0.0, sigma, size=n_bars)
    for i in range(n_bars):
        ou_next = ou_state * (1.0 - theta) + shocks[i]
        returns[i] = drift + (ou_next - ou_state) * 0.85 + shocks[i] * 0.35
        ou_state = ou_next

    close = p0 * np.exp(np.cumsum(returns))
    # Snap close to tick size
    close = np.round(close / spec.tick_size) * spec.tick_size

    open_p = np.empty_like(close)
    open_p[0] = p0
    open_p[1:] = close[:-1] * (1.0 + rng.normal(0.0, sigma * 0.15, size=n_bars - 1))
    open_p = np.round(open_p / spec.tick_size) * spec.tick_size

    bar_range = np.abs(rng.normal(0.0, sigma * 0.85, size=n_bars)) * close
    high = np.maximum(open_p, close) + bar_range * rng.uniform(0.2, 1.0, size=n_bars)
    low = np.minimum(open_p, close) - bar_range * rng.uniform(0.2, 1.0, size=n_bars)
    high = np.round(high / spec.tick_size) * spec.tick_size
    low = np.maximum(spec.tick_size, np.round(low / spec.tick_size) * spec.tick_size)
    volume = rng.integers(25_000, 250_000, size=n_bars).astype(np.float64)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        }
    )
    df.attrs["synthetic"] = True
    df.attrs["symbol"] = sym
    df.attrs["timeframe"] = timeframe
    return df


class DataRegistry:
    """Manages imported user CSV datasets and built-in synthetic sample datasets."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.data_dir = workspace_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, pd.DataFrame] = {}

    def import_csv(
        self,
        csv_path: str,
        symbol: str,
        timeframe: str = "Daily",
        point_value: Optional[float] = None,
        tick_size: Optional[float] = None,
        initial_margin: Optional[float] = None,
        asset_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate, normalize, and import a local OHLCV CSV file into the workspace registry."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(path)
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower()
            if cl in ("date", "datetime", "time", "timestamp"):
                col_map[c] = "Date"
            elif cl == "open":
                col_map[c] = "Open"
            elif cl == "high":
                col_map[c] = "High"
            elif cl == "low":
                col_map[c] = "Low"
            elif cl == "close":
                col_map[c] = "Close"
            elif cl in ("volume", "vol"):
                col_map[c] = "Volume"

        df = df.rename(columns=col_map)
        required = {"Date", "Open", "High", "Low", "Close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        if "Volume" not in df.columns:
            df["Volume"] = 0.0

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)

        sym = symbol.strip().upper()
        if any(v is not None for v in (point_value, tick_size, initial_margin, asset_class)):
            spec = register_instrument_spec(
                symbol=sym,
                point_value=point_value,
                tick_size=tick_size,
                initial_margin=initial_margin,
                asset_class=asset_class,
            )
        else:
            spec = get_instrument_spec(sym)

        out_file = self.data_dir / f"{sym}_{timeframe}.csv"
        df.to_csv(out_file, index=False)
        df.attrs["synthetic"] = False
        df.attrs["symbol"] = sym
        df.attrs["timeframe"] = timeframe
        self._cache[f"{sym}_{timeframe}"] = df

        return {
            "status": "success",
            "symbol": sym,
            "timeframe": timeframe,
            "bars": len(df),
            "start_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "synthetic": False,
            "stored_path": str(out_file),
            "instrument_spec": {
                "symbol": spec.symbol,
                "tick_size": spec.tick_size,
                "point_value": spec.point_value,
                "initial_margin": spec.initial_margin,
                "asset_class": spec.asset_class,
            },
        }

    def load_bars(
        self,
        symbol: str,
        timeframe: str = "Daily",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load OHLCV bars from cache or workspace CSV, falling back to deterministic synthetic data."""
        sym = symbol.strip().upper()
        key = f"{sym}_{timeframe}"

        if key in self._cache:
            df = self._cache[key].copy()
        else:
            stored = self.data_dir / f"{sym}_{timeframe}.csv"
            if stored.exists():
                df = pd.read_csv(stored)
                df["Date"] = pd.to_datetime(df["Date"])
                df.attrs["synthetic"] = False
                df.attrs["symbol"] = sym
                df.attrs["timeframe"] = timeframe
            else:
                df = generate_synthetic_ohlcv(symbol=sym, years=10, timeframe=timeframe)
            self._cache[key] = df.copy()

        if start_date:
            df = df[df["Date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["Date"] <= pd.Timestamp(end_date)]

        return df.reset_index(drop=True)

    def list_symbols(self) -> List[Dict[str, Any]]:
        """List all imported workspace datasets alongside built-in synthetic sample symbols."""
        results: List[Dict[str, Any]] = []
        seen = set()

        for csv_file in sorted(self.data_dir.glob("*.csv")):
            parts = csv_file.stem.split("_", 1)
            sym = parts[0]
            tf = parts[1] if len(parts) > 1 else "Daily"
            df = self.load_bars(sym, tf)
            spec = get_instrument_spec(sym)
            results.append(
                {
                    "symbol": sym,
                    "timeframe": tf,
                    "bars": len(df),
                    "start_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
                    "end_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
                    "source": "imported_csv",
                    "point_value": spec.point_value,
                    "tick_size": spec.tick_size,
                    "initial_margin": spec.initial_margin,
                    "asset_class": spec.asset_class,
                }
            )
            seen.add(sym)

        for sym in ("ES", "NQ", "YM", "RTY", "CL", "GC", "SPY", "BTCUSD"):
            if sym not in seen:
                df = self.load_bars(sym, "Daily")
                spec = get_instrument_spec(sym)
                results.append(
                    {
                        "symbol": sym,
                        "timeframe": "Daily",
                        "bars": len(df),
                        "start_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
                        "end_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
                        "source": "synthetic_sample",
                        "point_value": spec.point_value,
                        "tick_size": spec.tick_size,
                        "initial_margin": spec.initial_margin,
                        "asset_class": spec.asset_class,
                    }
                )
        return results

    def _store_dataframe(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        source_name: str,
        remote_ticker: str,
    ) -> Dict[str, Any]:
        clean = df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        clean["Date"] = pd.to_datetime(clean["Date"]).dt.tz_localize(None)
        clean = clean.sort_values("Date").drop_duplicates(subset=["Date"]).dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)
        if clean.empty:
            raise ValueError(f"No valid OHLCV bars returned for {remote_ticker} from {source_name}.")

        sym = symbol.strip().upper()
        out_file = self.data_dir / f"{sym}_{timeframe}.csv"
        clean.to_csv(out_file, index=False)
        clean.attrs["synthetic"] = False
        clean.attrs["symbol"] = sym
        clean.attrs["timeframe"] = timeframe
        self._cache[f"{sym}_{timeframe}"] = clean

        return {
            "status": "success",
            "source": source_name,
            "symbol": sym,
            "remote_ticker": remote_ticker,
            "timeframe": timeframe,
            "bars": len(clean),
            "start_date": clean["Date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": clean["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "synthetic": False,
            "stored_path": str(out_file),
        }

    def fetch_yahoo_data(
        self,
        symbol: str,
        timeframe: str = "Daily",
        start_date: str = "2015-01-01",
        end_date: Optional[str] = None,
        yahoo_ticker: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch real historical Daily or Hourly OHLCV bars from Yahoo Finance (uses yfinance if installed, else stdlib HTTP)."""
        sym = symbol.strip().upper()
        ticker = (yahoo_ticker or YAHOO_SYMBOL_ALIASES.get(sym, sym)).strip()
        tf_lower = timeframe.strip().lower()
        interval = "1h" if tf_lower in ("1h", "60m", "hourly") else "1d"
        tf_norm = "1h" if interval == "1h" else "Daily"

        # Prefer yfinance if installed
        try:
            import yfinance as yf  # type: ignore

            raw = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=False,
                progress=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = [c[0] for c in raw.columns]
                raw = raw.reset_index()
                date_col = "Datetime" if "Datetime" in raw.columns else "Date"
                raw = raw.rename(columns={date_col: "Date"})
                if "Volume" not in raw.columns:
                    raw["Volume"] = 0.0
                return self._store_dataframe(raw, sym, tf_norm, "yahoo_finance", ticker)
        except ImportError:
            pass

        # Zero-dependency stdlib fallback: Yahoo Finance v8 chart JSON API
        p1 = int(pd.Timestamp(start_date).timestamp())
        p2 = int(pd.Timestamp(end_date).timestamp()) if end_date else int(pd.Timestamp.now().timestamp())
        q_ticker = urllib.parse.quote(ticker, safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q_ticker}?period1={p1}&period2={p2}&interval={interval}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 StratGenSkill/0.3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        results = payload.get("chart", {}).get("result") or []
        if not results:
            raise ValueError(f"Yahoo Finance returned no data for '{ticker}'.")
        res0 = results[0]
        timestamps = res0.get("timestamp") or []
        quote = (res0.get("indicators", {}).get("quote") or [{}])[0]
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(timestamps, unit="s"),
                "Open": quote.get("open", []),
                "High": quote.get("high", []),
                "Low": quote.get("low", []),
                "Close": quote.get("close", []),
                "Volume": quote.get("volume", [0.0] * len(timestamps)),
            }
        )
        return self._store_dataframe(df, sym, tf_norm, "yahoo_finance", ticker)

    def fetch_stooq_data(
        self,
        symbol: str,
        stooq_ticker: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch free multi-decade Daily OHLCV bars from Stooq.com (zero API key, stdlib HTTP)."""
        sym = symbol.strip().upper()
        if stooq_ticker:
            ticker = stooq_ticker.strip().lower()
        elif sym in ("SPY", "QQQ", "IWM", "DIA", "GLD", "TLT", "AAPL", "MSFT", "NVDA", "TSLA"):
            ticker = f"{sym.lower()}.us"
        elif sym == "SPX":
            ticker = "^spx"
        elif sym == "NDX":
            ticker = "^ndx"
        else:
            ticker = sym.lower()

        url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(ticker)}&i=d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 StratGenSkill/0.3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            df = pd.read_csv(resp)

        if "Date" not in df.columns or df.empty:
            raise ValueError(f"Stooq returned no Daily data for '{ticker}'. Try suffix '.us' for US equities (e.g. 'spy.us').")
        if "Volume" not in df.columns:
            df["Volume"] = 0.0
        df["Date"] = pd.to_datetime(df["Date"])
        if start_date:
            df = df[df["Date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["Date"] <= pd.Timestamp(end_date)]
        return self._store_dataframe(df, sym, "Daily", "stooq", ticker)

    def fetch_binance_crypto_data(
        self,
        symbol: str = "BTCUSD",
        binance_pair: Optional[str] = None,
        timeframe: str = "Daily",
        limit: int = 1000,
    ) -> Dict[str, Any]:
        """Fetch free historical crypto OHLCV bars from Binance public Vision API (works globally, zero API key)."""
        sym = symbol.strip().upper()
        if binance_pair:
            pair = binance_pair.strip().upper()
        elif sym.endswith("USDT"):
            pair = sym
        elif sym.endswith("USD"):
            pair = sym + "T"
        else:
            pair = sym + "USDT"

        tf_map = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1h": "1h",
            "60m": "1h",
            "4h": "4h",
            "daily": "1d",
            "1d": "1d",
            "1440": "1d",
            "1440m": "1d",
        }
        interval = tf_map.get(timeframe.strip().lower(), "1d")
        tf_norm = "Daily" if interval == "1d" else interval
        lim = max(100, min(1000, int(limit)))

        url = f"https://data-api.binance.vision/api/v3/klines?symbol={urllib.parse.quote(pair)}&interval={interval}&limit={lim}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 StratGenSkill/0.3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            rows = json.loads(resp.read().decode("utf-8"))

        if not rows:
            raise ValueError(f"Binance returned no klines for '{pair}' ({interval}).")

        df = pd.DataFrame(
            [
                {
                    "Date": pd.to_datetime(r[0], unit="ms"),
                    "Open": float(r[1]),
                    "High": float(r[2]),
                    "Low": float(r[3]),
                    "Close": float(r[4]),
                    "Volume": float(r[5]),
                }
                for r in rows
            ]
        )
        return self._store_dataframe(df, sym, tf_norm, "binance_vision", pair)

    def fetch_alpaca_data(
        self,
        symbol: str,
        timeframe: str = "1m",
        start_date: str = "2024-01-01",
        end_date: Optional[str] = None,
        feed: str = "iex",
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        max_pages: int = 25,
    ) -> Dict[str, Any]:
        """
        Fetch real Nasdaq/NYSE 1m/5m/15m/1h/Daily OHLCV bars back to 2016 via user's free Alpaca API key.
        Reads `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` from environment if not passed directly.
        """
        key = (api_key or os.environ.get("APCA_API_KEY_ID", "")).strip()
        secret = (api_secret or os.environ.get("APCA_API_SECRET_KEY", "")).strip()
        if not key or not secret:
            raise ValueError(
                "Alpaca API credentials required. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY "
                "environment variables (free Alpaca paper account, no deposit required)."
            )

        sym = symbol.strip().upper()
        tf_map = {
            "1m": ("1Min", "1m"),
            "5m": ("5Min", "5m"),
            "15m": ("15Min", "15m"),
            "30m": ("30Min", "30m"),
            "1h": ("1Hour", "1h"),
            "60m": ("1Hour", "1h"),
            "daily": ("1Day", "Daily"),
            "1d": ("1Day", "Daily"),
            "1440": ("1Day", "Daily"),
            "1440m": ("1Day", "Daily"),
        }
        alpaca_tf, tf_norm = tf_map.get(timeframe.strip().lower(), ("1Min", "1m"))
        start_iso = f"{start_date[:10]}T00:00:00Z"
        end_iso = f"{end_date[:10]}T23:59:59Z" if end_date else None

        all_rows: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        pages = 0

        while pages < max(1, int(max_pages)):
            params = {
                "timeframe": alpaca_tf,
                "start": start_iso,
                "limit": "10000",
                "adjustment": "split",
                "feed": feed.strip().lower() or "iex",
            }
            if end_iso:
                params["end"] = end_iso
            if page_token:
                params["page_token"] = page_token

            url = f"https://data.alpaca.markets/v2/stocks/{urllib.parse.quote(sym)}/bars?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(
                url,
                headers={
                    "APCA-API-KEY-ID": key,
                    "APCA-API-SECRET-KEY": secret,
                    "User-Agent": "StratGenSkill/0.4",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            bars = payload.get("bars") or []
            for b in bars:
                all_rows.append(
                    {
                        "Date": b["t"],
                        "Open": float(b["o"]),
                        "High": float(b["h"]),
                        "Low": float(b["l"]),
                        "Close": float(b["c"]),
                        "Volume": float(b.get("v", 0.0)),
                    }
                )

            page_token = payload.get("next_page_token")
            pages += 1
            if not page_token:
                break

        if not all_rows:
            raise ValueError(f"Alpaca returned no {tf_norm} bars for '{sym}' ({start_date}..{end_date or 'now'}).")

        df = pd.DataFrame(all_rows)
        return self._store_dataframe(df, sym, tf_norm, f"alpaca_{feed.lower()}", sym)

    def fetch_databento_data(
        self,
        symbol: str = "NQ",
        timeframe: str = "1m",
        start_date: str = "2024-01-01",
        end_date: Optional[str] = None,
        dataset: str = "GLBX.MDP3",
        databento_symbol: Optional[str] = None,
        stype_in: str = "continuous",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch institutional 1m/1h/Daily CME futures OHLCV via user's own Databento API key ($125 free starter credit).
        Reads `DATABENTO_API_KEY` from environment if not passed directly.
        """
        key = (api_key or os.environ.get("DATABENTO_API_KEY", "")).strip()
        if not key:
            raise ValueError(
                "Databento API key required. Set DATABENTO_API_KEY environment variable "
                "(new Databento accounts include $125 in free historical data credits)."
            )

        sym = symbol.strip().upper()
        db_sym = (databento_symbol or (f"{sym}.c.0" if stype_in == "continuous" and "." not in sym else sym)).strip()

        schema_map = {
            "1m": ("ohlcv-1m", "1m"),
            "1h": ("ohlcv-1h", "1h"),
            "60m": ("ohlcv-1h", "1h"),
            "daily": ("ohlcv-1d", "Daily"),
            "1d": ("ohlcv-1d", "Daily"),
            "1440": ("ohlcv-1d", "Daily"),
            "1440m": ("ohlcv-1d", "Daily"),
        }
        schema, tf_norm = schema_map.get(timeframe.strip().lower(), ("ohlcv-1m", "1m"))
        end_str = end_date or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")

        # Prefer official databento SDK if installed
        try:
            import databento as db  # type: ignore

            client = db.Historical(key)
            data = client.timeseries.get_range(
                dataset=dataset,
                symbols=[db_sym],
                stype_in=stype_in,
                schema=schema,
                start=start_date,
                end=end_str,
            )
            raw = data.to_df().reset_index()
            date_col = "ts_event" if "ts_event" in raw.columns else raw.columns[0]
            df = pd.DataFrame(
                {
                    "Date": raw[date_col],
                    "Open": raw["open"].astype(float),
                    "High": raw["high"].astype(float),
                    "Low": raw["low"].astype(float),
                    "Close": raw["close"].astype(float),
                    "Volume": raw["volume"].astype(float) if "volume" in raw.columns else 0.0,
                }
            )
            return self._store_dataframe(df, sym, tf_norm, f"databento_{dataset}", db_sym)
        except ImportError:
            pass

        # Zero-dependency stdlib fallback: Databento Historical HTTP API (CSV encoding)
        params = {
            "dataset": dataset,
            "symbols": db_sym,
            "stype_in": stype_in,
            "schema": schema,
            "start": start_date,
            "end": end_str,
            "encoding": "csv",
            "pretty_px": "true",
            "pretty_ts": "true",
        }
        url = f"https://hist.databento.com/v0/timeseries.get_range?{urllib.parse.urlencode(params)}"
        auth_token = base64.b64encode(f"{key}:".encode("utf-8")).decode("ascii")
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Basic {auth_token}",
                "User-Agent": "StratGenSkill/0.4",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = pd.read_csv(resp)

        if raw.empty:
            raise ValueError(f"Databento returned no {schema} bars for '{db_sym}' on {dataset}.")
        date_col = "ts_event" if "ts_event" in raw.columns else raw.columns[0]
        df = pd.DataFrame(
            {
                "Date": raw[date_col],
                "Open": pd.to_numeric(raw["open"], errors="coerce"),
                "High": pd.to_numeric(raw["high"], errors="coerce"),
                "Low": pd.to_numeric(raw["low"], errors="coerce"),
                "Close": pd.to_numeric(raw["close"], errors="coerce"),
                "Volume": pd.to_numeric(raw["volume"], errors="coerce") if "volume" in raw.columns else 0.0,
            }
        )
        return self._store_dataframe(df, sym, tf_norm, f"databento_{dataset}", db_sym)

    def fetch_lse_data(
        self,
        symbol: str,
        timeframe: str = "Daily",
        start_date: str = "2020-01-01",
        end_date: Optional[str] = None,
        market: Optional[str] = None,
        lse_symbol: Optional[str] = None,
        adjusted: bool = True,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch historical OHLCV bars for Stocks (US/UK/CA/EU), FX, Crypto, Commodities,
        Futures, Indices, and ETFs via London Strategic Edge (LSE Data 3.0).
        Uses the official `lse-data` SDK if installed, else zero-dependency stdlib HTTP.
        Reads `LSE_API_KEY` from environment if not passed directly.
        """
        key = (api_key or os.environ.get("LSE_API_KEY", "")).strip()
        if not key:
            raise ValueError(
                "LSE Data API key required. Set LSE_API_KEY environment variable "
                "(Global Markets Free plan includes 10 years of history & 50 GB/month at "
                "https://www.londonstrategicedge.com/pricing)."
            )

        sym = symbol.strip().upper()
        remote_sym = (lse_symbol or sym).strip()

        tf_map = {
            "1s": ("1s", "1s"),
            "5s": ("5s", "5s"),
            "15s": ("15s", "15s"),
            "30s": ("30s", "30s"),
            "1m": ("1m", "1m"),
            "3m": ("3m", "3m"),
            "5m": ("5m", "5m"),
            "15m": ("15m", "15m"),
            "30m": ("30m", "30m"),
            "1h": ("1h", "1h"),
            "60m": ("1h", "1h"),
            "hourly": ("1h", "1h"),
            "4h": ("4h", "4h"),
            "daily": ("1d", "Daily"),
            "1d": ("1d", "Daily"),
            "1440": ("1d", "Daily"),
            "1440m": ("1d", "Daily"),
            "1w": ("1w", "1w"),
            "weekly": ("1w", "1w"),
            "1mo": ("1mo", "1mo"),
            "monthly": ("1mo", "1mo"),
        }
        lse_tf, tf_norm = tf_map.get(timeframe.strip().lower(), ("1d", "Daily"))
        start_str = start_date[:10]
        end_str = (end_date[:10] if end_date else pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"))
        mkt_norm = market.strip().lower() if market else None

        def _normalize_lse_df(raw: pd.DataFrame) -> pd.DataFrame:
            lower_cols = {c.strip().lower(): c for c in raw.columns}
            date_key = next((lower_cols[k] for k in ("time", "timestamp", "date", "datetime") if k in lower_cols), None)
            if not date_key:
                raise ValueError(f"LSE Data response missing timestamp column for '{remote_sym}'. Columns: {list(raw.columns)}")
            return pd.DataFrame(
                {
                    "Date": raw[date_key],
                    "Open": pd.to_numeric(raw[lower_cols["open"]], errors="coerce"),
                    "High": pd.to_numeric(raw[lower_cols["high"]], errors="coerce"),
                    "Low": pd.to_numeric(raw[lower_cols["low"]], errors="coerce"),
                    "Close": pd.to_numeric(raw[lower_cols["close"]], errors="coerce"),
                    "Volume": pd.to_numeric(raw[lower_cols["volume"]], errors="coerce") if "volume" in lower_cols else 0.0,
                }
            )

        # Prefer official lse-data SDK if installed
        try:
            from lse import LSE  # type: ignore

            client = LSE(api_key=key)
            with tempfile.TemporaryDirectory() as tmpdir:
                raw = client.history(
                    remote_sym,
                    timeframe=lse_tf,
                    start=start_str,
                    end=end_str,
                    market=mkt_norm,
                    format="csv",
                    adjusted=adjusted,
                    dest=tmpdir,
                    dataframe=True,
                )
            if raw is None or raw.empty:
                raise ValueError(f"LSE Data returned no {lse_tf} bars for '{remote_sym}'.")
            df = _normalize_lse_df(raw)
            src = f"lse_{mkt_norm}" if mkt_norm else "lse_data"
            return self._store_dataframe(df, sym, tf_norm, src, remote_sym)
        except ImportError:
            pass

        # Zero-dependency stdlib fallback: LSE Data 3.0 HTTPS API
        base_url = "https://download.londonstrategicedge.com"
        headers = {
            "X-API-Key": key,
            "User-Agent": "StratGenSkill/0.12",
        }

        def _raise_lse_http_error(exc: urllib.error.HTTPError) -> None:
            raw_body = exc.read(65536).decode("utf-8", "replace")
            try:
                err_obj = json.loads(raw_body)
                code = err_obj.get("code", "request-failed")
                msg = err_obj.get("message") or err_obj.get("detail") or raw_body
            except ValueError:
                code = "request-failed"
                msg = raw_body.strip()[:300] or str(exc)
            raise ValueError(f"LSE Data API error [{exc.code} {code}]: {msg}") from exc

        resolved_market = mkt_norm
        resolved_sym = remote_sym

        if not resolved_market:
            lookup_url = f"{base_url}/v3/pairs?{urllib.parse.urlencode({'symbol': remote_sym, 'limit': '50'})}"
            lookup_req = urllib.request.Request(lookup_url, headers=headers)
            try:
                with urllib.request.urlopen(lookup_req, timeout=30) as resp:
                    page = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                _raise_lse_http_error(exc)

            want = remote_sym.upper()
            candidates = [
                r for r in (page.get("pairs") or [])
                if str(r.get("symbol", "")).upper() == want and r.get("folder")
            ]
            if not candidates and ("/" in want or "-" in want):
                alt_fx = want.replace("/", "_").replace("-", "_")
                alt_crypto = want.replace("/", "").replace("-", "")
                if alt_crypto.endswith("USD") and not alt_crypto.endswith("USDT"):
                    alt_crypto = alt_crypto + "T"
                for alt in (alt_fx, alt_crypto):
                    alt_url = f"{base_url}/v3/pairs?{urllib.parse.urlencode({'symbol': alt, 'limit': '20'})}"
                    try:
                        with urllib.request.urlopen(urllib.request.Request(alt_url, headers=headers), timeout=30) as resp:
                            alt_page = json.loads(resp.read().decode("utf-8"))
                        candidates = [
                            r for r in (alt_page.get("pairs") or [])
                            if str(r.get("symbol", "")).upper() == alt and r.get("folder")
                        ]
                        if candidates:
                            resolved_sym = str(candidates[0].get("symbol") or alt)
                            break
                    except urllib.error.HTTPError:
                        continue

            if not candidates:
                raise ValueError(
                    f"Could not auto-resolve LSE market for '{remote_sym}'. "
                    "Pass `market` explicitly (e.g. us_stocks, uk_stocks, ca_stocks, eu_stocks, "
                    "forex, crypto, futures, indices, commodities)."
                )
            us_match = next((r for r in candidates if r.get("folder") == "us_stocks"), None)
            chosen = us_match or next(
                (r for r in candidates if r.get("folder") not in ("cme", "nasdaq", "us_options")),
                candidates[0],
            )
            resolved_market = str(chosen["folder"])
            resolved_sym = str(chosen.get("symbol") or resolved_sym)

        params = {
            "market": resolved_market,
            "symbol": resolved_sym,
            "timeframe": lse_tf,
            "from": start_str,
            "to": end_str,
            "format": "csv",
            "adjusted": "1" if adjusted else "0",
            "data": "candles",
        }
        export_url = f"{base_url}/v3/export?{urllib.parse.urlencode(params)}"
        export_req = urllib.request.Request(export_url, headers=headers)
        try:
            with urllib.request.urlopen(export_req, timeout=90) as resp:
                raw = pd.read_csv(resp)
        except urllib.error.HTTPError as exc:
            _raise_lse_http_error(exc)

        if raw.empty:
            raise ValueError(f"LSE Data returned no {lse_tf} bars for '{resolved_sym}' ({resolved_market}).")

        df = _normalize_lse_df(raw)
        return self._store_dataframe(df, sym, tf_norm, f"lse_{resolved_market}", resolved_sym)
