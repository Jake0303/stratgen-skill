"""Data loading, CSV import, and synthetic OHLCV sample generator (no vendor data redistributed)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill.config import get_instrument_spec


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
    n_bars = int(years * 252) if timeframe.lower() in ("daily", "1d", "1440m") else int(years * 252 * 6)
    freq = "B" if timeframe.lower() in ("daily", "1d", "1440m") else "60min"

    end_date = pd.Timestamp("2026-12-01")
    dates = pd.date_range(end=end_date, periods=n_bars, freq=freq)

    default_bases = {
        "ES": 4200.0,
        "NQ": 15000.0,
        "YM": 36000.0,
        "RTY": 2000.0,
        "CL": 75.0,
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
    sigma = 0.011 if timeframe.lower() in ("daily", "1d", "1440m") else 0.0045
    drift = 0.00032 if timeframe.lower() in ("daily", "1d", "1440m") else 0.00005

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
    ) -> Dict[str, Any]:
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
        }

    def load_bars(
        self,
        symbol: str,
        timeframe: str = "Daily",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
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
        results: List[Dict[str, Any]] = []
        seen = set()

        for csv_file in sorted(self.data_dir.glob("*.csv")):
            parts = csv_file.stem.split("_", 1)
            sym = parts[0]
            tf = parts[1] if len(parts) > 1 else "Daily"
            df = self.load_bars(sym, tf)
            results.append(
                {
                    "symbol": sym,
                    "timeframe": tf,
                    "bars": len(df),
                    "start_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
                    "end_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
                    "source": "imported_csv",
                }
            )
            seen.add(sym)

        for sym in ("ES", "NQ", "YM", "RTY", "CL", "GC", "SPY", "BTCUSD"):
            if sym not in seen:
                df = self.load_bars(sym, "Daily")
                results.append(
                    {
                        "symbol": sym,
                        "timeframe": "Daily",
                        "bars": len(df),
                        "start_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
                        "end_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
                        "source": "synthetic_sample",
                    }
                )
        return results
