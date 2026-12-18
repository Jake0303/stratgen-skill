"""End-to-end parity tests for StratGenV3 Desktop AI Copilot intraday discovery, Top-N WFO,
ChoppinessIndex/VWAP/VROC + Low price source, 15:30 session close exit, $ Max DD gate, and NT8 codegen."""

from pathlib import Path
import numpy as np
import pandas as pd

from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import run_bar_close_backtest
from stratgen_skill.engine.codegen import generate_ninjatrader8_code, transpile_rule_for_platform
from stratgen_skill.engine.indicators import choppiness_index, evaluate_rule, vroc, vwap
from stratgen_skill.router import StratGenRouter


def _make_synthetic_intraday_es(days: int = 8, bars_per_day: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create synthetic intraday ES bars spanning 09:30 to 16:00 across multiple sessions."""
    rng = np.random.default_rng(seed)
    rows = []
    price = 4500.0
    start_day = pd.Timestamp("2015-01-05 09:30:00")
    for d in range(days):
        day_start = start_day + pd.Timedelta(days=d)
        for b in range(bars_per_day):
            # 10-minute increments from 09:30 to 16:00 so 15:30 is crossed cleanly every day
            ts = day_start + pd.Timedelta(minutes=10 * b)
            step = rng.normal(0.15 if b < 20 else -0.1, 2.5)
            o = price
            c = max(100.0, o + step)
            h = max(o, c) + abs(rng.normal(0.75, 0.5))
            l = min(o, c) - abs(rng.normal(0.75, 0.5))
            v = float(rng.integers(500, 5000))
            rows.append({"Date": ts, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
            price = c
    return pd.DataFrame(rows)


def test_choppiness_vwap_vroc_and_low_price_source():
    df = _make_synthetic_intraday_es(days=4, bars_per_day=30)

    ci = choppiness_index(df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy(), period=14)
    valid_ci = ci[~np.isnan(ci)]
    assert len(valid_ci) > 0
    assert np.all((valid_ci >= 0.0) & (valid_ci <= 100.0))

    vw = vwap(df["Date"], df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy(), df["Volume"].to_numpy(), price_series=df["Low"].to_numpy())
    # First bar of each session must equal that bar's Low price
    assert np.isclose(vw[0], df["Low"].iloc[0])
    assert np.isclose(vw[30], df["Low"].iloc[30])

    vr = vroc(df["Volume"].to_numpy(), period=5)
    assert len(vr) == len(df)
    assert np.isfinite(vr).all()

    # Evaluate combined 2-rule expression with Low price source
    sig_first = evaluate_rule(df, "(ChoppinessIndex(14) < 60) && (Low > VWAP(Low))")
    sig_rsi_a = evaluate_rule(df, "(RSI(Low, 14) < 55) && (VROC(5) > -50)")
    sig_rsi_b = evaluate_rule(df, "(RSI(14, Low) < 55) && (VROC(5) > -50)")
    assert sig_first.dtype == bool and len(sig_first) == len(df)
    assert np.array_equal(sig_rsi_a, sig_rsi_b)


def test_intraday_session_close_at_1530_and_dollar_dd_gate():
    df = _make_synthetic_intraday_es(days=6, bars_per_day=40)
    cfg = StratGenSettings(
        exit_on_session_close=True,
        session_close_time="15:30",
        stop_loss_pct=None,
        profit_target_pct=None,
        stop_loss_dollars=2000.0,
        profit_target_dollars=3000.0,
        trailing_stop_pct=None,
        max_hold_bars=None,
        max_hold_bars_in_profit=None,
        monthly_profit_target_dollars=None,
        monthly_stop_loss_dollars=None,
        max_dd_dollars=25_000.0,
    )
    res = run_bar_close_backtest(
        df=df,
        symbol="ES",
        long_entry_expr="(Low > VWAP(Low))",
        short_entry_expr="(Low < VWAP(Low))",
        settings=cfg,
    )
    assert res["global_rules_applied"]["exit_on_session_close"] is True
    assert res["global_rules_applied"]["session_close_time"] == "15:30"
    assert res["metrics"]["max_allowed_dd_dollars"] == 25_000.0
    # Verify no trade is held past 15:30 into the next day
    for t in res["trades"]:
        assert t["entry_time"][:10] == t["exit_time"][:10]
        assert t["entry_time"][11:16] < "15:30"
    assert any(t["exit_reason"] == "SessionClose_BarClose" for t in res["trades"])


def test_discover_strategies_and_top_n_walkforward_end_to_end(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # Build a multi-year intraday ES CSV (2013-01-02 to 2017-12-29, 10 bars/day) for fast WFO testing
    dates = pd.bdate_range("2013-01-02", "2017-12-29")
    rng = np.random.default_rng(7)
    rows = []
    px = 1450.0
    for dt in dates[::4]:  # ~325 trading days across 5 years (fast in pytest)
        for slot in range(8):
            ts = dt + pd.Timedelta(hours=9, minutes=30 + slot * 55)
            drift = 0.25 if slot < 5 else -0.15
            o = px
            c = max(500.0, o + drift + rng.normal(0.0, 2.0))
            h = max(o, c) + 1.0
            l = min(o, c) - 1.0
            v = float(rng.integers(1000, 6000))
            rows.append({"Date": ts, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
            px = c
    csv_path = tmp_path / "ES_1m.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    imp = router.dispatch("import_csv_data", {"csv_path": str(csv_path), "symbol": "ES", "timeframe": "1m"})
    assert imp["status"] == "success"

    disc = router.dispatch(
        "discover_strategies",
        {
            "symbol": "ES",
            "timeframe": "1m",
            "direction": "Both",
            "entry_signals": ["ChoppinessIndex", "VWAP", "RSI", "VROC"],
            "exit_signals": [],
            "price_source": "Low",
            "entry_rule_count": 2,
            "start_date": "2013-01-01",
            "end_date": "2015-12-31",
            "sl_dollars_min": 500,
            "sl_dollars_max": 2000,
            "sl_dollars_step": 500,
            "pt_dollars_min": 500,
            "pt_dollars_max": 3000,
            "pt_dollars_step": 500,
            "trailing_stop_pct": None,
            "max_hold_bars": None,
            "max_hold_bars_in_profit": None,
            "monthly_profit_target_dollars": None,
            "monthly_stop_loss_dollars": None,
            "exit_on_session_close": True,
            "session_close_time": "15:30",
            "min_ret_dd": 2.0,
            "max_dd_dollars": 25000.0,
            "top_n": 10,
            "max_rule_combinations": 6,
            "min_trades": 2,
        },
    )
    assert disc["status"] == "success"
    assert disc["sl_grid_tested"] == [500.0, 1000.0, 1500.0, 2000.0]
    assert disc["pt_grid_tested"] == [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    assert disc["exit_on_session_close"] is True
    assert disc["session_close_time"] == "15:30"
    assert len(disc["top_strategies"]) > 0
    assert all(s["rules"]["long_exit"] is None and s["rules"]["short_exit"] is None for s in disc["top_strategies"])

    # Run continuous Top-N Walk-Forward (1095d IS / 365d OOS) from 2013-01-01 to end of data
    wfo = router.dispatch(
        "run_top_n_walkforward",
        {
            "symbol": "ES",
            "timeframe": "1m",
            "start_date": "2013-01-01",
            "is_days": 1095,
            "oos_days": 365,
            "reserve_blind_holdout_months": 0,
            "sl_dollars_grid": [500, 1000, 1500, 2000],
            "pt_dollars_grid": [500, 1000, 1500, 2000, 2500, 3000],
            "exit_on_session_close": True,
            "session_close_time": "15:30",
            "min_ret_dd": 2.0,
            "max_dd_dollars": 25000.0,
            "top_n": 3,
            "auto_generate_ninjatrader_code": True,
        },
    )
    assert wfo["status"] == "success"
    assert wfo["strategies_evaluated"] == 3
    assert "ninjatrader_export" in wfo


def test_ninjatrader8_codegen_for_new_indicators_and_session_close():
    nt_expr = transpile_rule_for_platform(
        "(ChoppinessIndex(14) < 50) && (Low > VWAP(Low)) && (RSI(Low, 14) < 35) && (VROC(14) > 10)",
        "ninjatrader",
    )
    assert "CalcChoppinessIndex(14)" in nt_expr
    assert "CalcSessionVWAP(Low)" in nt_expr
    assert "RSI(Low, 14, 1)[0]" in nt_expr
    assert "VROC(14, 1)[0]" in nt_expr

    cfg = StratGenSettings(
        exit_on_session_close=True,
        session_close_time="15:30",
        stop_loss_pct=None,
        profit_target_pct=None,
        stop_loss_dollars=1000.0,
        profit_target_dollars=2000.0,
    )
    exp = generate_ninjatrader8_code(
        strategy_name=None,
        symbol="ES",
        rules={
            "long_entry": "(ChoppinessIndex(14) < 50) && (Low > VWAP(Low))",
            "short_entry": "(ChoppinessIndex(14) < 50) && (Low < VWAP(Low))",
            "long_exit": None,
            "short_exit": None,
        },
        settings=cfg,
        mode="walkforward",
        wfo_windows=[
            {
                "is_start": "2013-01-01",
                "oos_start": "2016-01-01",
                "oos_end": "2017-01-01",
                "risk_mode": "currency",
                "selected_stop_loss_dollars": 1000.0,
                "selected_profit_target_dollars": 2000.0,
            }
        ],
        timeframe="1m",
    )
    assert exp["status"] == "success"
    assert exp["filename"].startswith("es1LS_")
    assert "private const bool exitOnSessionClose = true;" in exp["code"]
    assert "_sessionCloseTime = new TimeSpan(15, 30, 0);" in exp["code"]
    assert "SessionClose_BarClose" in exp["code"]
    assert "private double CalcChoppinessIndex(int period)" in exp["code"]
    assert "private double CalcSessionVWAP(ISeries<double> priceSeries, int offset = 0)" in exp["code"]
    assert "private const bool useCurrency = true;" in exp["code"]


def test_top_n_walkforward_auto_separate_ls_fallback_and_speed():
    import time
    from stratgen_skill.engine.backtester import prepare_backtest_context
    from stratgen_skill.engine.discovery import run_top_n_walkforward

    # 1. Verify automatic Separate L+S fallback triggers when Both-side WFO fails the gate
    df_small = _make_synthetic_intraday_es(days=45, bars_per_day=20, seed=11)
    cands = [
        {
            "candidate_id": "CHOP_VWAP",
            "rules": {
                "long_entry": "(ChoppinessIndex(14) < 55) && (Low > VWAP(Low))",
                "short_entry": "(ChoppinessIndex(14) < 55) && (Low < VWAP(Low))",
                "long_exit": None,
                "short_exit": None,
            },
        },
        {
            "candidate_id": "RSI_VROC",
            "rules": {
                "long_entry": "(RSI(Low, 14) < 40) && (VROC(5) > 0)",
                "short_entry": "(RSI(Low, 14) > 60) && (VROC(5) > 0)",
                "long_exit": None,
                "short_exit": None,
            },
        },
    ]
    cfg = StratGenSettings(
        exit_on_session_close=True,
        session_close_time="15:30",
        stop_loss_pct=None,
        profit_target_pct=None,
        max_dd_dollars=25_000.0,
    )
    res = run_top_n_walkforward(
        df=df_small,
        symbol="ES",
        candidates=cands,
        settings=cfg,
        is_days=20,
        oos_days=10,
        reserve_blind_holdout_months=0,
        sl_dollars_grid=[500.0, 1000.0],
        pt_dollars_grid=[1000.0, 2000.0],
        min_ret_dd=99.0,  # Force Both-side failure so Separate L+S fallback triggers deterministically
        max_dd_dollars=25_000.0,
        top_n=2,
        auto_retry_separate_long_short=True,
    )
    fb = res["separate_long_short_fallback"]
    assert fb is not None
    assert fb["triggered"] is True
    assert "long_only" in fb and "short_only" in fb and "combined" in fb
    # Single-position unified replay enforces non-overlapping L+S execution (never exceeds 2-book sum)
    assert 0 < fb["combined"]["oos_trades"] <= fb["long_only"]["oos_trades"] + fb["short_only"]["oos_trades"]

    # 2. Verify 1-minute speed optimization (100,000 bars x 24 SL/PT combos)
    n_bars = 100_000
    rng = np.random.default_rng(123)
    ts = pd.date_range("2020-01-02 09:30:00", periods=n_bars, freq="1min")
    close = 4000.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_bars))
    df_100k = pd.DataFrame(
        {
            "Date": ts,
            "Open": close,
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": rng.integers(100, 1000, size=n_bars).astype(float),
        }
    )
    # Sparse realistic intraday entry signals (~1% of 1m bars)
    long_sig = rng.random(n_bars) < 0.005
    short_sig = rng.random(n_bars) < 0.005
    precomp = {
        "long_entries": long_sig,
        "short_entries": short_sig,
        "long_exits": np.zeros(n_bars, dtype=bool),
        "short_exits": np.zeros(n_bars, dtype=bool),
    }
    t0 = time.perf_counter()
    ctx = prepare_backtest_context(df_100k)
    for sl in (500.0, 1000.0, 1500.0, 2000.0):
        for pt in (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0):
            c = StratGenSettings(
                exit_on_session_close=True,
                session_close_time="15:30",
                stop_loss_pct=None,
                profit_target_pct=None,
                stop_loss_dollars=sl,
                profit_target_dollars=pt,
            )
            run_bar_close_backtest(
                df=df_100k,
                symbol="ES",
                settings=c,
                precomputed_signals=precomp,
                precomputed_context=ctx,
            )
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"24-combo 100k-bar sweep too slow: {elapsed:.2f}s"

    # 3. Verify intraday equity chart downsampling stays compact (<200 KB) even on 100k 1m bars
    from stratgen_skill.engine.charts import build_equity_vs_buyhold_html
    html_out = build_equity_vs_buyhold_html(
        df=df_100k,
        trades=[
            {
                "entry_time": "2020-01-03 10:00:00",
                "exit_time": "2020-01-03 14:30:00",
                "entry_price": 4000.0,
                "exit_price": 4010.0,
                "qty": 1,
                "side": "Long",
                "net_pnl": 446.0,
            }
        ],
        metrics={"net_profit": 446.0, "max_drawdown": 0.0, "ret_dd": 99.99, "sharpe": 1.0, "win_rate": 100.0, "profit_factor": 99.99, "trades_count": 1},
        symbol="ES",
        title="ES 1m Compact Chart",
    )
    assert len(html_out.encode("utf-8")) < 200_000, f"Chart HTML too large: {len(html_out)} bytes"

    # 4. Verify round-robin signal pair coverage across all 6 pairs of 4 signals
    from stratgen_skill.engine.discovery import generate_candidate_rule_sets
    csets = generate_candidate_rule_sets(["ChoppinessIndex", "VWAP", "RSI", "VROC"], price_source="Low", entry_rule_count=2, max_rule_combinations=12)
    pairs_seen = {tuple(c["signals_used"]) for c in csets}
    assert len(pairs_seen) == 6


