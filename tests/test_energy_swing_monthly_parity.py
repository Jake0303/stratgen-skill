"""Parity tests for StratGenV3 Desktop Energy Swing Monthly PT/SL + LinearRegression / TimeSeriesForecast prompt."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from stratgen_skill.config import StratGenSettings, get_instrument_spec, resolve_sector_symbols
from stratgen_skill.engine.backtester import run_bar_close_backtest
from stratgen_skill.engine.codegen import generate_ninjatrader8_code, transpile_rule_for_platform
from stratgen_skill.engine.data import YAHOO_SYMBOL_ALIASES
from stratgen_skill.engine.indicators import (
    evaluate_rule,
    linear_regression,
    linear_regression_slope,
    time_series_forecast,
)
from stratgen_skill.router import StratGenRouter


def test_energy_sector_specs_and_yahoo_aliases():
    syms = resolve_sector_symbols("Energy")
    assert syms == ["CL", "NG", "BZ", "HO", "RB"]
    for s in syms:
        spec = get_instrument_spec(s)
        assert spec.asset_class == "Futures"
        assert spec.point_value >= 1000.0
        assert s in YAHOO_SYMBOL_ALIASES
        assert YAHOO_SYMBOL_ALIASES[s] == f"{s}=F"


def test_linear_regression_and_tsf_exact_desktop_math():
    # Exact linear series y = 10 + 2 * t -> slope = 2.0, LinReg(t) = y(t), TSF(t) = y(t) + 2.0
    t = np.arange(30, dtype=np.float64)
    y = 10.0 + 2.0 * t
    slope = linear_regression_slope(y, 14)
    lr = linear_regression(y, 14)
    tsf = time_series_forecast(y, 14, 1)

    assert np.allclose(slope[13:], 2.0, atol=1e-9)
    assert np.allclose(lr[13:], y[13:], atol=1e-9)
    assert np.allclose(tsf[13:], y[13:] + 2.0, atol=1e-9)

    df = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=30, freq="B"),
            "Open": y,
            "High": y + 1.0,
            "Low": y - 1.0,
            "Close": y,
            "Volume": np.full(30, 1000.0),
        }
    )
    # Since TSF = y + 2 > Close = y, Close < TimeSeriesForecast(14) is True after warmup
    mask = evaluate_rule(df, "Close < TimeSeriesForecast(14) && LinearRegressionSlope(14) > 0")
    assert mask[13:].all()


def test_monthly_pt_sl_open_position_exit_without_regular_pt_sl():
    # Construct a 90-bar CL-like price series with a +$5,000 rally in month 1 and -$5,000 drop in month 2
    dates = pd.date_range("2020-01-02", periods=90, freq="B")
    close = np.full(90, 50.0, dtype=np.float64)
    # Month 1 rally (+$6.00 = +$6,000 on CL point_value=1000)
    close[5:25] = np.linspace(50.0, 56.0, 20)
    close[25:45] = 56.0
    # Month 2 drop (-$5.00 = -$5,000 on CL)
    close[45:65] = np.linspace(56.0, 51.0, 20)
    close[65:] = 51.0
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": close,
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": np.full(90, 5000.0),
        }
    )
    cfg = StratGenSettings(
        stop_loss_pct=None,
        profit_target_pct=None,
        stop_loss_dollars=None,
        profit_target_dollars=None,
        monthly_profit_target_dollars=3000.0,
        monthly_stop_loss_dollars=3000.0,
        exit_on_session_close=False,
    )
    res = run_bar_close_backtest(
        df=df,
        symbol="CL",
        long_entry_expr="Close >= 50.0",
        short_entry_expr=None,
        long_exit_expr=None,
        short_exit_expr=None,
        settings=cfg,
    )
    reasons = [t["exit_reason"] for t in res["trades"]]
    assert "MonthlyProfitTarget_BarClose" in reasons
    assert "MonthlyStopLoss_BarClose" in reasons
    # Monthly lockout ensures at most 1 exit per month once target/stop is hit
    assert len(res["trades"]) >= 2


def test_energy_swing_prompt_end_to_end_discovery_wfo_and_nt8_codegen():
    with tempfile.TemporaryDirectory() as tmp:
        router = StratGenRouter(workspace_dir=Path(tmp), mode="local")
        disc = router.dispatch(
            "discover_strategies",
            {
                "symbol": "Energy",
                "timeframe": "1440",
                "entry_signals": ["LinearRegression", "TimeSeriesForecast"],
                "exit_signals": [],
                "entry_rule_count": 1,
                "start_date": "2019-01-01",
                "end_date": "2020-12-31",
                "monthly_sl_dollars_min": 3000,
                "monthly_sl_dollars_max": 5000,
                "monthly_sl_dollars_step": 1000,
                "monthly_pt_dollars_min": 3000,
                "monthly_pt_dollars_max": 5000,
                "monthly_pt_dollars_step": 1000,
                "disable_regular_sl": True,
                "disable_regular_pt": True,
                "exit_on_session_close": False,
                "min_ret_dd": 2.0,
                "top_n": 10,
                "min_trades": 2,
            },
        )
        assert disc["status"] == "success"
        assert disc["symbols_tested"] == ["CL", "NG", "BZ", "HO", "RB"]
        assert disc["monthly_sl_grid_tested"] == [3000.0, 4000.0, 5000.0]
        assert disc["monthly_pt_grid_tested"] == [3000.0, 4000.0, 5000.0]
        assert disc["sl_grid_tested"] == [None]
        assert disc["pt_grid_tested"] == [None]
        assert len(disc["top_strategies"]) > 0
        assert all(s["symbol"] in ("CL", "NG", "BZ", "HO", "RB") for s in disc["top_strategies"])

        wfo = router.dispatch(
            "run_top_n_walkforward",
            {
                "symbol": "Energy",
                "timeframe": "1440",
                "start_date": "2019-01-01",
                "is_days": 365,
                "oos_days": 365,
                "top_n": 10,
                "monthly_sl_dollars_min": 3000,
                "monthly_sl_dollars_max": 5000,
                "monthly_sl_dollars_step": 1000,
                "monthly_pt_dollars_min": 3000,
                "monthly_pt_dollars_max": 5000,
                "monthly_pt_dollars_step": 1000,
                "disable_regular_sl": True,
                "disable_regular_pt": True,
                "exit_on_session_close": False,
                "min_ret_dd": 2.0,
                "auto_generate_ninjatrader_code": True,
            },
        )
        assert wfo["status"] == "success"
        assert wfo["symbol"] in ("CL", "NG", "BZ", "HO", "RB")
        assert len(wfo["best_windows"]) >= 3
        first_win = wfo["best_windows"][0]
        assert first_win["selected_stop_loss_dollars"] == 0.0
        assert first_win["selected_profit_target_dollars"] == 0.0
        assert first_win["selected_monthly_stop_loss_dollars"] in (3000.0, 4000.0, 5000.0)
        assert first_win["selected_monthly_profit_target_dollars"] in (3000.0, 4000.0, 5000.0)

        # Verify NT8 transpilation & Monthly PT/SL codegen directly
        nt_rule = transpile_rule_for_platform("CrossAbove(Close, TimeSeriesForecast(14))", "ninjatrader")
        assert "CalcTimeSeriesForecast(Close, 14, 1, 0)" in nt_rule
        assert "CalcTimeSeriesForecast(Close, 14, 1, 1)" in nt_rule

        nt_out = generate_ninjatrader8_code(
            strategy_name=None,
            symbol=wfo["symbol"],
            rules=wfo["best_strategy"]["rules"],
            settings=StratGenSettings(
                stop_loss_pct=None,
                profit_target_pct=None,
                monthly_profit_target_dollars=4000.0,
                monthly_stop_loss_dollars=3000.0,
                exit_on_session_close=False,
            ),
            mode="walkforward",
            wfo_windows=wfo["best_windows"],
            timeframe="1440",
        )
        code = nt_out["code"]
        assert "CalcLinearRegression(" in code
        assert "CalcTimeSeriesForecast(" in code
        assert "MonthlyPT_BarClose" in code
        assert "MonthlySL_BarClose" in code
        assert "_mptL[0] = " in code and "_mptL[0] = 0;" not in code
        assert "_mslL[0] = " in code and "_mslL[0] = 0;" not in code
        # Unified Both WFO must share one strategy-wide periodic PT/SL lock across Long and Short
        assert "private const bool sharePeriodicRiskAcrossSides = true;" in code
        assert "if (sharePeriodicRiskAcrossSides) _periodLockedShort = true;" in code
        assert "if (sharePeriodicRiskAcrossSides) _periodLockedLong = true;" in code

        # Separate Long & Short WFO must preserve independent per-side periodic locks
        nt_sep = generate_ninjatrader8_code(
            strategy_name=None,
            symbol=wfo["symbol"],
            rules=wfo["best_strategy"]["rules"],
            settings=StratGenSettings(
                stop_loss_pct=None,
                profit_target_pct=None,
                monthly_profit_target_dollars=4000.0,
                monthly_stop_loss_dollars=3000.0,
                exit_on_session_close=False,
            ),
            mode="walkforward",
            wfo_windows_long=wfo["best_windows"],
            wfo_windows_short=wfo["best_windows"],
            timeframe="1440",
        )
        assert "private const bool sharePeriodicRiskAcrossSides = false;" in nt_sep["code"]


def test_separate_long_short_fallback_never_mixes_symbols():
    """Regression test: multi-symbol WFO separate L+S fallback must never stitch RB longs with CL/BZ shorts."""
    from stratgen_skill.engine.data import generate_synthetic_ohlcv
    from stratgen_skill.engine.discovery import run_top_n_walkforward

    df_rb = generate_synthetic_ohlcv("RB", years=8, seed=101, timeframe="Daily")
    df_cl = generate_synthetic_ohlcv("CL", years=8, seed=202, timeframe="Daily")

    # Force a scenario where long_candidates only has RB and short_candidates only has CL
    long_cands = [
        {
            "symbol": "RB",
            "candidate_id": "RB_LongOnly",
            "rules": {
                "long_entry": "Close > LinearRegression(20)",
                "short_entry": "Close < LinearRegression(20)",
                "long_exit": None,
                "short_exit": None,
            },
        }
    ]
    short_cands = [
        {
            "symbol": "CL",
            "candidate_id": "CL_ShortOnly",
            "rules": {
                "long_entry": "Close > LinearRegression(20)",
                "short_entry": "Close < LinearRegression(20)",
                "long_exit": None,
                "short_exit": None,
            },
        }
    ]
    res = run_top_n_walkforward(
        df=df_rb,
        symbol="ENERGY",
        candidates=long_cands,
        settings=StratGenSettings(
            stop_loss_pct=None,
            profit_target_pct=None,
            monthly_profit_target_dollars=4000.0,
            monthly_stop_loss_dollars=4000.0,
            exit_on_session_close=False,
        ),
        top_n=1,
        windows=3,
        reserve_blind_holdout_months=0,
        monthly_sl_dollars_grid=[4000.0],
        monthly_pt_dollars_grid=[4000.0],
        disable_regular_sl=True,
        disable_regular_pt=True,
        min_ret_dd=99.0,  # force 0 passing Both-side so fallback triggers
        auto_retry_separate_long_short=True,
        long_candidates=long_cands,
        short_candidates=short_cands,
        dfs_by_symbol={"RB": df_rb, "CL": df_cl},
    )
    fb = res.get("separate_long_short_fallback")
    assert fb is not None and fb["triggered"] is True
    combined_wfo = fb["_combined_wfo"]
    sym = combined_wfo["symbol"]
    assert sym == "RB"
    assert all(t["symbol"] == sym for t in combined_wfo["oos_trades"])
