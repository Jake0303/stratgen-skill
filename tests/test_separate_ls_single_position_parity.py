"""Tests for single-position NT8 parity in Separate Long+Short WFO and Blind Holdout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.walkforward import replay_single_position_long_short
from stratgen_skill.router import StratGenRouter


def _make_synthetic_ohlcv(n_bars: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_bars)
    # Oscillating + trending price series so both Long and Short signals trigger frequently
    t = np.arange(n_bars, dtype=np.float64)
    wave = 30.0 * np.sin(t / 14.0) + 15.0 * np.cos(t / 31.0)
    noise = np.cumsum(rng.normal(0.0, 2.5, size=n_bars))
    close = 4000.0 + 0.15 * t + wave + noise
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + np.abs(rng.normal(8.0, 4.0, size=n_bars))
    low = np.minimum(open_, close) - np.abs(rng.normal(8.0, 4.0, size=n_bars))
    vol = rng.integers(50_000, 150_000, size=n_bars)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": np.round(open_, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": vol,
        }
    )


def _assert_no_overlapping_trades(trades: list[dict]) -> None:
    """Assert strict single-position invariant: no trade enters before prior trade exits."""
    sorted_tr = sorted(trades, key=lambda t: (t["entry_time"], t["exit_time"]))
    for prev, cur in zip(sorted_tr, sorted_tr[1:]):
        assert pd.Timestamp(cur["entry_time"]) >= pd.Timestamp(prev["exit_time"]), (
            f"Overlapping position detected: {prev['side']} [{prev['entry_time']} -> {prev['exit_time']}] "
            f"overlaps {cur['side']} [{cur['entry_time']} -> {cur['exit_time']}]"
        )


def test_separate_ls_wfo_uses_single_position_replay_and_exposes_overlap_diagnostic(tmp_path: Path):
    df = _make_synthetic_ohlcv(n_bars=1800, seed=101)
    csv_path = tmp_path / "ES_Daily.csv"
    df.to_csv(csv_path, index=False)

    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    router.dispatch("import_csv_data", {"file_path": str(csv_path), "symbol": "ES", "timeframe": "Daily"})

    res = router.dispatch(
        "run_separate_long_short_walkforward",
        {
            "symbol": "ES",
            "timeframe": "Daily",
            "years": 6.0,
            "windows": 4,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "Close > SMA(Close, {p1})",
            "short_entry_expression": "Close < SMA(Close, {p1})",
            "p1_grid": [10, 20],
            "sl_grid": [1.5],
            "pt_grid": [3.0],
        },
    )

    assert res["status"] == "success"
    assert res["replay_mode"] == "single_position_unified"
    assert "overlapping_sum_metrics" in res
    assert "overlap_drag" in res

    combined_trades = router.last_walkforward["oos_trades"]
    assert len(combined_trades) > 0
    _assert_no_overlapping_trades(combined_trades)

    # Single-position replay must never produce MORE trades than the naive 2-book overlapping sum
    assert res["combined_oos_metrics"]["trades_count"] <= res["overlapping_sum_metrics"]["trades_count"]
    assert res["overlap_drag"]["trades_blocked_by_single_position"] == (
        res["overlapping_sum_metrics"]["trades_count"] - res["combined_oos_metrics"]["trades_count"]
    )

    # Monte Carlo must run on the unified single-position OOS ledger
    mc = router.dispatch("run_monte_carlo_analysis", {"simulations": 100, "oos_only": True})
    assert mc["status"] == "success"
    assert mc["trades_sampled"] == len(combined_trades)


def test_blind_holdout_for_separate_ls_stores_both_schedules_and_replays_single_position(tmp_path: Path):
    df = _make_synthetic_ohlcv(n_bars=1800, seed=202)
    csv_path = tmp_path / "NQ_Daily.csv"
    df.to_csv(csv_path, index=False)

    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    router.dispatch("import_csv_data", {"file_path": str(csv_path), "symbol": "NQ", "timeframe": "Daily"})

    wf_res = router.dispatch(
        "run_separate_long_short_walkforward",
        {
            "symbol": "NQ",
            "timeframe": "Daily",
            "years": 6.0,
            "windows": 4,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "Close > SMA(Close, {p1})",
            "short_entry_expression": "Close < SMA(Close, {p1})",
            "p1_grid": [10, 20],
            "sl_dollars_grid": [2000.0, 3000.0],
            "pt_dollars_grid": [3000.0, 4000.0],
        },
    )
    assert wf_res["status"] == "success"
    assert router.holdout_lock["mode"] == "separate_long_short_combined"
    assert router.holdout_lock["locked_long_params"] is not None
    assert router.holdout_lock["locked_short_params"] is not None

    bh_res = router.dispatch("run_blind_holdout_backtest", {})
    assert bh_res["status"] == "success"
    assert bh_res["replay_mode"] == "single_position_unified_long_short"
    assert "locked_long_params" in bh_res
    assert "locked_short_params" in bh_res
    assert bh_res["blind_metrics"]["trades_count"] > 0

    # Strictly one-shot anti-leakage check
    bh_second = router.dispatch("run_blind_holdout_backtest", {})
    assert bh_second["status"] == "error"
    assert bh_second.get("anti_leakage_block") is True


def test_replay_wf_window_end_and_periodic_risk_isolation():
    df = _make_synthetic_ohlcv(n_bars=400, seed=303)
    w1_start = str(df["Date"].iloc[80])[:10]
    w1_end = str(df["Date"].iloc[180])[:10]
    w2_start = str(df["Date"].iloc[181])[:10]
    w2_end = str(df["Date"].iloc[-1])[:10]

    long_windows = [
        {
            "oos_start": w1_start,
            "oos_end": w1_end,
            "risk_mode": "currency",
            "selected_stop_loss_dollars": 50000.0,
            "selected_profit_target_dollars": 50000.0,
            "selected_monthly_stop_loss_dollars": 0.0,
            "selected_monthly_profit_target_dollars": 0.0,
            "selected_long_entry": "Close > 0",
            "selected_long_exit": None,
        },
        {
            "oos_start": w2_start,
            "oos_end": w2_end,
            "risk_mode": "currency",
            "selected_stop_loss_dollars": 50000.0,
            "selected_profit_target_dollars": 50000.0,
            "selected_monthly_stop_loss_dollars": 0.0,
            "selected_monthly_profit_target_dollars": 0.0,
            "selected_long_entry": "Close > 0",
            "selected_long_exit": None,
        },
    ]
    short_windows = [
        {
            "oos_start": w1_start,
            "oos_end": w1_end,
            "risk_mode": "currency",
            "selected_stop_loss_dollars": 50000.0,
            "selected_profit_target_dollars": 50000.0,
            "selected_monthly_stop_loss_dollars": 0.0,
            "selected_monthly_profit_target_dollars": 0.0,
            "selected_short_entry": "Close > 0",
            "selected_short_exit": None,
        },
        {
            "oos_start": w2_start,
            "oos_end": w2_end,
            "risk_mode": "currency",
            "selected_stop_loss_dollars": 50000.0,
            "selected_profit_target_dollars": 50000.0,
            "selected_monthly_stop_loss_dollars": 0.0,
            "selected_monthly_profit_target_dollars": 0.0,
            "selected_short_entry": "Close > 0",
            "selected_short_exit": None,
        },
    ]

    res = replay_single_position_long_short(
        df=df,
        symbol="ES",
        long_windows=long_windows,
        short_windows=short_windows,
        settings=StratGenSettings(),
        wf_mode=True,
        share_periodic_risk_across_sides=False,
    )
    trades = res["trades"]
    assert len(trades) >= 2
    _assert_no_overlapping_trades(trades)
    assert any(t["exit_reason"] == "WFWindowEnd_BarClose" for t in trades)
    # Because Long has priority when both fire on the same bar and enableReversals=False,
    # Short entries should be blocked while Long is held.
    assert all(t["side"] == "Long" for t in trades)
