"""Tests for institutional performance metrics (open/closed DD, costs, L/S, Sortino, CAGR, Calmar, extremes, recovery, streaks)."""

import pandas as pd
import pytest

from stratgen_skill.engine.backtester import TradeRecord, compute_performance_metrics


def test_empty_trades_includes_all_institutional_metric_keys():
    m = compute_performance_metrics([], principal_account_size=100_000.0)
    expected_keys = [
        "closed_trade_max_drawdown",
        "closed_trade_max_drawdown_pct",
        "open_trade_max_drawdown",
        "open_trade_max_drawdown_pct",
        "total_commission",
        "total_slippage",
        "total_trading_costs",
        "long_profit",
        "short_profit",
        "long_trades_count",
        "short_trades_count",
        "sortino",
        "cagr_pct",
        "calmar",
        "biggest_winning_trade",
        "biggest_winning_trade_date",
        "biggest_losing_trade",
        "biggest_losing_trade_date",
        "biggest_winning_day",
        "biggest_winning_day_date",
        "biggest_losing_day",
        "biggest_losing_day_date",
        "biggest_winning_month",
        "biggest_winning_month_date",
        "biggest_losing_month",
        "biggest_losing_month_date",
        "dd_recovery_days",
        "dd_recovery_recovered",
        "dd_recovery_time",
        "max_consecutive_wins",
        "max_consecutive_losses",
    ]
    for k in expected_keys:
        assert k in m, f"Missing key {k}"


def test_exact_institutional_metrics_and_open_vs_closed_dd():
    # Build ES daily bars ($50/point) where Trade 2 dips heavily intrabar before recovering to close
    dates = pd.to_datetime([
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
        "2024-01-10",
        "2024-02-01",
        "2024-02-05",
        "2025-01-02",
        "2025-01-05",
    ])
    df = pd.DataFrame({
        "Date": dates,
        "Open":  [5000.0, 5020.0, 5020.0, 4960.0, 5010.0, 5050.0, 5000.0, 5100.0, 5150.0],
        "High":  [5030.0, 5030.0, 5025.0, 4990.0, 5020.0, 5060.0, 5020.0, 5160.0, 5180.0],
        "Low":   [4995.0, 5010.0, 4900.0, 4950.0, 5000.0, 5040.0, 4990.0, 5090.0, 5140.0],
        "Close": [5020.0, 5020.0, 4950.0, 4980.0, 5010.0, 5050.0, 5000.0, 5150.0, 5170.0],
        "Volume": [1000.0] * len(dates),
    })

    # 6 trades:
    # 1. Long  Win  +$1000 (2024-01-02 -> 2024-01-03)
    # 2. Long  Loss -$500  (2024-01-03 -> 2024-01-10) -- dips to Low 4900 on Jan 4 -> open unrealized -$6000!
    # 3. Short Loss -$800  (2024-01-10 -> 2024-01-10) -- same day loss with #2 -> Jan 10 daily PnL = -$1300
    # 4. Short Win  +$2500 (2024-02-01 -> 2024-02-05) -- recovers peak on Feb 5 (33 days from Jan 3 peak)
    # 5. Long  Win  +$1200 (2025-01-02 -> 2025-01-05)
    # 6. Long  Win  +$3000 (2025-01-02 -> 2025-01-05) -- same day -> 2025-01-05 daily = +$4200, 2025-01 monthly = +$4200
    trades = [
        TradeRecord("ES", "Long",  "2024-01-02 00:00:00", "2024-01-03 00:00:00", 5000.0, 5020.0, 1, 1029.0, 25.0, 4.0,  1000.0, "ProfitTarget_BarClose", 1),
        TradeRecord("ES", "Long",  "2024-01-03 00:00:00", "2024-01-10 00:00:00", 5020.0, 5010.0, 1, -471.0, 25.0, 4.0,  -500.0, "SignalExit_BarClose",   3),
        TradeRecord("ES", "Short", "2024-01-10 00:00:00", "2024-01-10 00:00:00", 5010.0, 5026.0, 1, -771.0, 25.0, 4.0,  -800.0, "StopLoss_BarClose",     1),
        TradeRecord("ES", "Short", "2024-02-01 00:00:00", "2024-02-05 00:00:00", 5050.0, 5000.0, 1, 2529.0, 25.0, 4.0,  2500.0, "ProfitTarget_BarClose", 1),
        TradeRecord("ES", "Long",  "2025-01-02 00:00:00", "2025-01-05 00:00:00", 5100.0, 5124.0, 1, 1229.0, 25.0, 4.0,  1200.0, "ProfitTarget_BarClose", 1),
        TradeRecord("ES", "Long",  "2025-01-02 00:00:00", "2025-01-05 00:00:00", 5100.0, 5160.0, 1, 3029.0, 25.0, 4.0,  3000.0, "ProfitTarget_BarClose", 1),
    ]

    m = compute_performance_metrics(trades, principal_account_size=100_000.0, df=df, symbol="ES")

    # Closed-trade Max DD: Peak 101,000 -> Trough 99,700 -> $1,300
    assert m["closed_trade_max_drawdown"] == pytest.approx(1300.0, abs=0.01)
    assert m["max_drawdown"] == pytest.approx(1300.0, abs=0.01)
    assert m["closed_trade_max_drawdown_pct"] == pytest.approx(1.30, abs=0.01)

    # Open-trade Max DD: On Jan 4, Low=4900 vs entry 5020 -> -120 pts * $50 = -$6,000 open DD!
    assert m["open_trade_max_drawdown"] == pytest.approx(6000.0, abs=0.01)
    assert m["open_trade_max_drawdown"] > m["closed_trade_max_drawdown"]
    assert m["open_trade_max_drawdown_pct"] == pytest.approx(6.00, abs=0.01)

    # Commissions & slippage total costs
    assert m["total_commission"] == pytest.approx(24.0, abs=0.01)
    assert m["total_slippage"] == pytest.approx(150.0, abs=0.01)
    assert m["total_trading_costs"] == pytest.approx(174.0, abs=0.01)

    # Long vs Short profit
    assert m["long_profit"] == pytest.approx(4700.0, abs=0.01)
    assert m["short_profit"] == pytest.approx(1700.0, abs=0.01)
    assert m["long_trades_count"] == 4
    assert m["short_trades_count"] == 2

    # Risk ratios (Sortino, CAGR, Calmar)
    assert m["sortino"] > 0.0
    assert m["cagr_pct"] > 5.0  # +6.4% over ~1.01 years
    assert m["calmar"] == pytest.approx(m["cagr_pct"] / m["closed_trade_max_drawdown_pct"], rel=0.02)

    # Biggest winning/losing trade, day, month
    assert m["biggest_winning_trade"] == 3000.0
    assert m["biggest_winning_trade_date"] == "2025-01-05"
    assert m["biggest_losing_trade"] == -800.0
    assert m["biggest_losing_trade_date"] == "2024-01-10"

    assert m["biggest_winning_day"] == 4200.0
    assert m["biggest_winning_day_date"] == "2025-01-05"
    assert m["biggest_losing_day"] == -1300.0
    assert m["biggest_losing_day_date"] == "2024-01-10"

    assert m["biggest_winning_month"] == 4200.0
    assert m["biggest_winning_month_date"] == "2025-01"
    assert m["biggest_losing_month"] == -300.0  # 2024-01: +1000 - 500 - 800 = -300
    assert m["biggest_losing_month_date"] == "2024-01"

    # DD recovery time: peak on 2024-01-03, recovered on 2024-02-05 -> 33 days
    assert m["dd_recovery_days"] == 33
    assert m["dd_recovery_recovered"] is True
    assert m["dd_recovery_time"] == "33 days"

    # Consecutive streaks: W, L, L, W, W, W -> max win streak 3, max loss streak 2
    assert m["max_consecutive_wins"] == 3
    assert m["max_consecutive_losses"] == 2
