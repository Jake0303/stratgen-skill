"""Parity tests for high-impact StratGenV3 Desktop indicators and exit mechanics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import run_bar_close_backtest
from stratgen_skill.engine.codegen import generate_ninjatrader8_code, generate_python_code, generate_tradestation_code
from stratgen_skill.engine.discovery import discover_strategies, generate_candidate_rule_sets
from stratgen_skill.engine.indicators import (
    SIGNAL_CATALOG,
    evaluate_rule,
    mirror_rule_to_short,
)


def _make_ohlcv(n: int = 240, intraday: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    if intraday:
        dates = pd.date_range("2025-01-02 09:30:00", periods=n, freq="30min")
    else:
        dates = pd.bdate_range("2024-01-02", periods=n)
    steps = rng.normal(0.15, 1.5, size=n)
    close = 5000.0 + np.cumsum(steps)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    # Inject a deliberate gap up and gap down for testing
    if n > 40:
        open_[25] = close[24] * 1.012
        close[25] = open_[25] + 2.0
        open_[35] = close[34] * 0.988
        close[35] = open_[35] - 2.0
    high = np.maximum(open_, close) + np.abs(rng.normal(2.0, 0.8, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(2.0, 0.8, size=n))
    vol = rng.integers(500, 5000, size=n).astype(float)
    return pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )


def test_all_new_indicators_cataloged_and_evaluable():
    catalog_names = {item["name"] for grp in SIGNAL_CATALOG.values() for item in grp}
    expected = {
        "KAMA",
        "PSAR",
        "SuperTrend",
        "CCI",
        "MFI",
        "ADX",
        "MACDSignal",
        "MACDHist",
        "STOCH_D",
        "VWAPUpperStdDev",
        "VWAPLowerStdDev",
        "PivotPoint",
        "Hurst",
        "GapUp",
        "GapDown",
        "ConsecutiveHigherCloses",
        "ConsecutiveLowerCloses",
        "KeltnerMiddle",
        "DONCHIAN_MID",
    }
    assert expected.issubset(catalog_names)

    df = _make_ohlcv(200)
    exprs = [
        "Close > KAMA(10)",
        "Close > PSAR()",
        "Close > SuperTrend(10, 3.0)",
        "CCI(20) > 0",
        "MFI(14) > 50",
        "ADX(14) > 15",
        "MACD(12, 26, 9) > MACDSignal(12, 26, 9)",
        "MACDHist(12, 26, 9) > 0",
        "STOCH_K(14) > STOCH_D(14, 3)",
        "Close > VWAPUpperStdDev(1.0)",
        "Close < VWAPLowerStdDev2()",
        "Close > PivotPoint() && High > PivotPointR1()",
        "Close > FibR1() || Close < FibS1()",
        "Hurst(20) > 0.4",
        "GapUp(0.5) > 0",
        "GapDown(0.5) > 0",
        "ConsecutiveHigherCloses(3) > 0",
        "ConsecutiveLowerCloses(3) > 0",
        "Close > KeltnerMiddle(20)",
        "Close > DONCHIAN_MID(20)",
    ]
    for ex in exprs:
        mask = evaluate_rule(df, ex)
        assert mask.dtype == bool and len(mask) == len(df)

    # Deliberate gap up at bar 25 and gap down at bar 35
    assert bool(evaluate_rule(df, "GapUp(0.5) > 0")[25]) is True
    assert bool(evaluate_rule(df, "GapDown(0.5) > 0")[35]) is True


def test_mirror_rule_new_pairs():
    assert mirror_rule_to_short("Close > VWAPUpperStdDev(2.0)") == "Close < VWAPLowerStdDev(2.0)"
    assert mirror_rule_to_short("Close > PivotPointR1()") == "Close < PivotPointS1()"
    assert mirror_rule_to_short("GapUp(0.5) > 0") == "GapDown(0.5) < 0"
    assert mirror_rule_to_short("ConsecutiveHigherCloses(3) > 0") == "ConsecutiveLowerCloses(3) < 0"


def test_trailing_stop_dollars_exit():
    # Construct a clean rising-then-falling price series so trailing_stop_dollars triggers
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 5000.0)
    close[10:20] = np.linspace(5000.0, 5040.0, 10)  # +40 pts = +$2000 on ES
    close[20:30] = np.linspace(5040.0, 5015.0, 10)  # -25 pts pullback = -$1250 from peak
    close[30:] = 5015.0
    df = pd.DataFrame(
        {"Date": dates, "Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close, "Volume": np.full(n, 1000.0)}
    )
    entries = np.zeros(n, dtype=bool)
    entries[9] = True  # fills at bar 10 open
    cfg = StratGenSettings(
        stop_loss_pct=None,
        profit_target_pct=None,
        trailing_stop_dollars=500.0,  # 10 pts pullback on ES ($50/pt)
        slippage_ticks=0.0,
        round_trip_commission=0.0,
    )
    res = run_bar_close_backtest(
        df=df,
        symbol="ES",
        settings=cfg,
        precomputed_signals={
            "long_entries": entries,
            "short_entries": np.zeros(n, dtype=bool),
            "long_exits": np.zeros(n, dtype=bool),
            "short_exits": np.zeros(n, dtype=bool),
        },
    )
    assert len(res["trades"]) == 1
    assert res["trades"][0]["exit_reason"] == "TrailingStopDollars_BarClose"


def test_daily_and_weekly_periodic_risk_governors():
    # 5 days x 8 intraday bars = 40 bars
    dates = []
    for d in pd.bdate_range("2025-01-06", periods=5):
        for h in range(9, 17):
            dates.append(d + pd.Timedelta(hours=h))
    n = len(dates)
    close = np.full(n, 5000.0)
    # Day 1 rallies +30 pts (+$1500 on ES)
    close[1:8] = np.linspace(5000.0, 5030.0, 7)
    # Day 2..5 flat
    close[8:] = 5030.0
    df = pd.DataFrame(
        {"Date": dates, "Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close, "Volume": np.full(n, 1000.0)}
    )
    entries = np.zeros(n, dtype=bool)
    entries[1] = True
    entries[4] = True  # Should be blocked on Day 1 once daily PT locks out
    entries[9] = True  # Day 2 should unlock

    cfg_daily = StratGenSettings(
        stop_loss_pct=None,
        profit_target_pct=None,
        daily_profit_target_dollars=400.0,
        slippage_ticks=0.0,
        round_trip_commission=0.0,
    )
    res_daily = run_bar_close_backtest(
        df=df,
        symbol="ES",
        settings=cfg_daily,
        precomputed_signals={
            "long_entries": entries,
            "short_entries": np.zeros(n, dtype=bool),
            "long_exits": np.zeros(n, dtype=bool),
            "short_exits": np.zeros(n, dtype=bool),
        },
    )
    assert any(t["exit_reason"] == "DailyProfitTarget_BarClose" for t in res_daily["trades"])

    # Weekly governor locks out Day 2 too (same ISO week)
    cfg_weekly = StratGenSettings(
        stop_loss_pct=None,
        profit_target_pct=None,
        weekly_profit_target_dollars=400.0,
        slippage_ticks=0.0,
        round_trip_commission=0.0,
    )
    res_weekly = run_bar_close_backtest(
        df=df,
        symbol="ES",
        settings=cfg_weekly,
        precomputed_signals={
            "long_entries": entries,
            "short_entries": np.zeros(n, dtype=bool),
            "long_exits": np.zeros(n, dtype=bool),
            "short_exits": np.zeros(n, dtype=bool),
        },
    )
    assert len(res_weekly["trades"]) == 1
    assert res_weekly["trades"][0]["exit_reason"] == "WeeklyProfitTarget_BarClose"


def test_multi_exit_discovery_and_new_signal_families():
    cands = generate_candidate_rule_sets(
        entry_signals=["KAMA", "SuperTrend", "CCI", "ADX", "Hurst"],
        entry_rule_count=2,
        exit_signals=["PSAR", "MFI"],
        exit_rule_count=2,
        max_rule_combinations=20,
    )
    assert len(cands) > 0
    # Verify combined multi-exit expressions (&&) were generated from both PSAR and MFI
    assert any("&&" in (c["long_exit_expression"] or "") for c in cands)

    df = _make_ohlcv(180)
    disc = discover_strategies(
        df=df,
        symbol="ES",
        entry_signals=["KAMA", "CCI", "SuperTrend"],
        exit_signals=["PSAR", "MFI"],
        exit_rule_count=1,
        sl_dollars_grid=[1000.0],
        pt_dollars_grid=[2000.0],
        trailing_stop_dollars_grid=[500.0, 1000.0],
        max_hold_bars_grid=[10, 20],
        max_rule_combinations=6,
        min_trades=1,
        top_n=3,
    )
    assert disc.get("total_backtests_evaluated", disc.get("backtests_run", 0)) >= 4
    assert len(disc["top_strategies"]) > 0


def test_codegen_transpiles_new_indicators():
    rules = {
        "long_entry": "Close > KAMA(10) && Close > SuperTrend(10, 3.0) && CCI(20) > 0 && ADX(14) > 20 && Hurst(20) > 0.5",
        "short_entry": "Close < KAMA(10) && Close < PSAR() && MFI(14) > 70 && MACDHist(12, 26, 9) < 0",
        "long_exit": "GapDown(0.5) > 0 || ConsecutiveLowerCloses(3) > 0 || Close < PivotPointS1()",
        "short_exit": "GapUp(0.5) > 0 || ConsecutiveHigherCloses(3) > 0 || Close > VWAPUpperStdDev(2.0)",
    }
    cfg = StratGenSettings()
    nt = generate_ninjatrader8_code("ES", "Daily", rules, cfg)
    ts = generate_tradestation_code("ES", "Daily", rules, cfg)
    py = generate_python_code("ES", "Daily", rules, cfg)
    assert "KAMA(" in nt["code"]
    assert "ParitySuperTrendState" in nt["code"]
    assert "ParityPsarState" in nt["code"]
    assert "State == State.DataLoaded" in nt["code"]
    assert "UpdateParityIndicators();" in nt["code"]
    assert "AdaptiveMovAvg(" in ts["code"]
    assert "MACDDiff(" in ts["code"]
    assert 'self._ind("KAMA"' in py["code"]


def test_position_sizing_modes_exact_qty():
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 500.0)
    close[10:15] = np.linspace(500.0, 520.0, 5)
    close[15:] = 520.0
    df = pd.DataFrame(
        {"Date": dates, "Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close, "Volume": np.full(n, 1000.0)}
    )
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entries[9] = True
    exits[14] = True
    pre = {"long_entries": entries, "short_entries": np.zeros(n, dtype=bool), "long_exits": exits, "short_exits": np.zeros(n, dtype=bool)}

    # 1. Fixed Notional: $10,000 / $500 = 20 shares
    res_notional = run_bar_close_backtest(
        df, "SPY",
        settings=StratGenSettings(position_sizing_mode="Fixed Notional", fixed_notional=10000.0, stop_loss_pct=None, profit_target_pct=None, slippage_ticks=0.0, round_trip_commission=0.0),
        precomputed_signals=pre,
    )
    assert res_notional["trades"][0]["qty"] == 20

    # 2. Fixed Dollar Risk: $2,000 budget / $500 SL per contract = 4 contracts
    res_fdr = run_bar_close_backtest(
        df, "ES",
        settings=StratGenSettings(position_sizing_mode="Fixed Dollar Risk", fixed_dollar_risk=2000.0, stop_loss_dollars=500.0, stop_loss_pct=None, profit_target_pct=None, slippage_ticks=0.0, round_trip_commission=0.0),
        precomputed_signals=pre,
    )
    assert res_fdr["trades"][0]["qty"] == 4

    # 3. Percent Equity Risk: 3% of $100,000 = $3,000 / $500 SL = 6 contracts
    res_per = run_bar_close_backtest(
        df, "ES",
        settings=StratGenSettings(position_sizing_mode="Percent Equity Risk", percent_equity_risk=3.0, stop_loss_dollars=500.0, stop_loss_pct=None, profit_target_pct=None, slippage_ticks=0.0, round_trip_commission=0.0),
        precomputed_signals=pre,
    )
    assert res_per["trades"][0]["qty"] == 6


def test_pyramiding_accumulates_lots_and_exits_all():
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 5000.0)
    close[10:20] = np.linspace(5000.0, 5020.0, 10)
    close[20:] = 5020.0
    df = pd.DataFrame(
        {"Date": dates, "Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close, "Volume": np.full(n, 1000.0)}
    )
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entries[9] = True   # initial entry (lot 1)
    entries[11] = True  # pyramid add (lot 2)
    entries[13] = True  # pyramid add (lot 3)
    entries[15] = True  # capped by max_pyramid_entries=3
    exits[18] = True    # exit all 3 lots
    pre = {"long_entries": entries, "short_entries": np.zeros(n, dtype=bool), "long_exits": exits, "short_exits": np.zeros(n, dtype=bool)}

    res = run_bar_close_backtest(
        df, "ES",
        settings=StratGenSettings(
            position_entry_mode="Pyramiding",
            max_pyramid_entries=3,
            stop_loss_pct=None,
            profit_target_pct=None,
            slippage_ticks=0.0,
            round_trip_commission=0.0,
        ),
        precomputed_signals=pre,
    )
    assert len(res["trades"]) == 1
    assert res["trades"][0]["qty"] == 3


def test_periodic_pct_governor_and_selectable_goal_metric_and_nt8_path(tmp_path):
    # Periodic % PT: 0.4% of $100,000 = $400 daily target
    dates = []
    for d in pd.bdate_range("2025-01-06", periods=5):
        for h in range(9, 17):
            dates.append(d + pd.Timedelta(hours=h))
    n = len(dates)
    close = np.full(n, 5000.0)
    close[1:8] = np.linspace(5000.0, 5030.0, 7)
    close[8:] = 5030.0
    df = pd.DataFrame(
        {"Date": dates, "Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close, "Volume": np.full(n, 1000.0)}
    )
    entries = np.zeros(n, dtype=bool)
    entries[1] = True
    res = run_bar_close_backtest(
        df, "ES",
        settings=StratGenSettings(
            stop_loss_pct=None,
            profit_target_pct=None,
            periodic_risk_period="Daily",
            periodic_profit_target_pct=0.4,
            slippage_ticks=0.0,
            round_trip_commission=0.0,
        ),
        precomputed_signals={"long_entries": entries, "short_entries": np.zeros(n, dtype=bool), "long_exits": np.zeros(n, dtype=bool), "short_exits": np.zeros(n, dtype=bool)},
    )
    assert any(t["exit_reason"] == "DailyProfitTarget_BarClose" for t in res["trades"])

    # Selectable goal metric in discover_strategies
    df2 = _make_ohlcv(160)
    disc = discover_strategies(
        df=df2,
        symbol="ES",
        entry_signals=["KAMA", "CCI"],
        sl_dollars_grid=[1000.0],
        pt_dollars_grid=[2000.0],
        goal_metric="ProfitFactor",
        goal_value=1.0,
        max_rule_combinations=4,
        min_trades=1,
        top_n=2,
    )
    assert len(disc["top_strategies"]) > 0

    # Persistent settings & direct NT8 strategy path save via router
    from stratgen_skill.router import StratGenRouter
    router = StratGenRouter(workspace_dir=tmp_path / "ws")
    nt_dir = tmp_path / "NT8Strategies"
    upd = router.dispatch("update_stratgen_settings", {
        "position_sizing_mode": "Fixed Dollar Risk",
        "fixed_dollar_risk": 1500.0,
        "goal_metric": "Sharpe",
        "goal_value": 1.5,
        "incubation_period_months": 6,
        "oos_percent": 40,
        "ninja_strategies_path": str(nt_dir),
    })
    assert upd["settings"]["goal_metric"] == "Sharpe"
    assert upd["settings"]["incubation_period_months"] == 6
    assert upd["settings"]["oos_percent"] == 40
    exp = router.dispatch("generate_ninjatrader_code", {
        "symbol": "ES",
        "timeframe": "Daily",
        "long_entry_expression": "Close > KAMA(10)",
    })
    assert "saved_ninja_path" in exp
    assert (nt_dir / f"{exp['strategy_name']}.cs").exists()
