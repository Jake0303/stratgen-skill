"""Regression tests for NinjaTrader 8 Calculate.OnBarClose fill timing and slippage parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.backtester import run_bar_close_backtest


def _make_ohlcv(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=len(rows), freq="B")
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [r[0] for r in rows],
            "High": [r[1] for r in rows],
            "Low": [r[2] for r in rows],
            "Close": [r[3] for r in rows],
            "Volume": [100_000.0] * len(rows),
        }
    )


def test_instrument_spec_resolves_timeframe_suffix():
    spec = get_instrument_spec("nq1440")
    assert spec.symbol == "NQ1440"
    assert spec.tick_size == 0.25
    assert spec.point_value == 20.0

    es_spec = get_instrument_spec("ES60M")
    assert es_spec.tick_size == 0.25
    assert es_spec.point_value == 50.0


def test_next_bar_open_fills_and_no_double_slippage_long():
    """Verify NT8 Calculate.OnBarClose parity: signal on bar i close fills at Open[i+1] + 2 ticks,
    exit triggered on bar j close fills at Open[j+1] - 2 ticks, and net_pnl matches (xp - ep)*20 - comm exactly."""
    # Build 35 bars: flat at 10000, then bar 30 closes at 10100 (triggers Close > 10050),
    # bar 31 opens at 10120 (entry fill = 10120.50) and closes at 10300 (+$3590 >= $3000 PT),
    # bar 32 opens at 10350 (exit fill = 10349.50).
    rows = [(10000.0, 10010.0, 9990.0, 10000.0)] * 30
    rows.append((10000.0, 10110.0, 10000.0, 10100.0))  # idx 30: Long entry signal
    rows.append((10120.0, 10320.0, 10110.0, 10300.0))  # idx 31: Entry fills at Open=10120; Close=10300 triggers PT
    rows.append((10350.0, 10360.0, 10340.0, 10350.0))  # idx 32: Exit fills at Open=10350
    rows.append((10000.0, 10010.0, 9990.0, 10000.0))   # idx 33: flat
    rows.append((10000.0, 10010.0, 9990.0, 10000.0))   # idx 34: flat
    df = _make_ohlcv(rows)

    cfg = StratGenSettings(
        slippage_ticks=2.0,
        round_trip_commission=4.0,
        stop_loss_pct=None,
        profit_target_pct=None,
        stop_loss_dollars=3000.0,
        profit_target_dollars=3000.0,
    )
    res = run_bar_close_backtest(
        df=df,
        symbol="NQ1440",
        long_entry_expr="Close > 10050 && PrevClose1 <= 10050",
        settings=cfg,
    )
    assert len(res["trades"]) == 1
    t = res["trades"][0]

    # Entry fills on bar 31 Open (10120.00 + 0.50 slip = 10120.50)
    assert t["entry_time"][:10] == str(df["Date"].iloc[31])[:10]
    assert t["entry_price"] == pytest.approx(10120.50)

    # Exit fills on bar 32 Open (10350.00 - 0.50 slip = 10349.50)
    assert t["exit_time"][:10] == str(df["Date"].iloc[32])[:10]
    assert t["exit_price"] == pytest.approx(10349.50)
    assert t["exit_reason"] == "ProfitTargetDollars_BarClose"

    # Exact 4-tick total slippage ($20), NOT 6-tick ($30) double-counted
    expected_gross = (10350.0 - 10120.0) * 20.0  # $4,600.00
    expected_slip = 4 * 0.25 * 20.0              # $20.00
    expected_net = (t["exit_price"] - t["entry_price"]) * 20.0 - 4.0  # $4,576.00
    assert t["gross_pnl"] == pytest.approx(expected_gross)
    assert t["slippage_cost"] == pytest.approx(expected_slip)
    assert t["net_pnl"] == pytest.approx(expected_net)


def test_next_bar_open_fills_and_no_double_slippage_short():
    """Verify mirrored Short next-bar-open fill and exact 4-tick slippage."""
    rows = [(10000.0, 10010.0, 9990.0, 10000.0)] * 30
    rows.append((10000.0, 10000.0, 9890.0, 9900.0))    # idx 30: Short entry signal (Close < 9950)
    rows.append((9880.0, 10100.0, 9870.0, 10060.0))    # idx 31: Entry fills at Open=9880 (-0.50 = 9879.50); Close=10060 triggers -$3k SL
    rows.append((10080.0, 10090.0, 10070.0, 10080.0))  # idx 32: Exit fills at Open=10080 (+0.50 = 10080.50)
    rows.append((10000.0, 10010.0, 9990.0, 10000.0))
    rows.append((10000.0, 10010.0, 9990.0, 10000.0))
    df = _make_ohlcv(rows)

    cfg = StratGenSettings(
        slippage_ticks=2.0,
        round_trip_commission=4.0,
        stop_loss_pct=None,
        profit_target_pct=None,
        stop_loss_dollars=3000.0,
        profit_target_dollars=3000.0,
    )
    res = run_bar_close_backtest(
        df=df,
        symbol="NQ1440",
        short_entry_expr="Close < 9950 && PrevClose1 >= 9950",
        settings=cfg,
    )
    assert len(res["trades"]) == 1
    t = res["trades"][0]

    assert t["side"] == "Short"
    assert t["entry_price"] == pytest.approx(9879.50)
    assert t["exit_price"] == pytest.approx(10080.50)
    assert t["exit_reason"] == "StopLossDollars_BarClose"

    expected_net = (t["entry_price"] - t["exit_price"]) * 20.0 - 4.0  # -$4,024.00
    assert t["slippage_cost"] == pytest.approx(20.0)
    assert t["net_pnl"] == pytest.approx(expected_net)
