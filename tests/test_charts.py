"""Tests for zero-CDN CSP-safe animated HTML5 Canvas chart generation."""

from pathlib import Path

from stratgen_skill.router import StratGenRouter


def test_generate_all_three_interactive_charts(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # Run WFO + OOS Monte Carlo on built-in ES sample
    wfo = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "ES",
            "years": 6.0,
            "windows": 4,
            "reserve_blind_holdout_months": 0,
            "long_entry_expression": "ZSCORE(20) < -1.2",
            "long_exit_expression": "ZSCORE(20) >= 0.2",
            "sl_grid": [1.5, 2.0],
            "pt_grid": [2.5, 3.5],
        },
    )
    assert wfo["status"] == "success"
    assert wfo["oos_metrics"]["trades_count"] > 0

    mc = router.dispatch("run_monte_carlo_analysis", {"simulations": 250, "oos_only": True})
    assert mc["status"] == "success"
    assert "chart_data" in mc
    assert len(mc["chart_data"]["sample_paths"]) > 0
    assert len(mc["chart_data"]["median_path"]) == mc["trades_sampled"] + 1

    # 1. Animated Equity vs Buy & Hold (Zero-CDN HiDPI Canvas)
    eq_res = router.dispatch("generate_equity_chart", {"source": "walkforward", "include_html": True})
    assert eq_res["status"] == "success"
    assert eq_res["zero_cdn"] is True
    assert "html" in eq_res
    eq_path = Path(eq_res["path"])
    assert eq_path.exists()
    eq_html = eq_path.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in eq_html
    assert "<canvas" in eq_html
    assert "requestAnimationFrame" in eq_html
    assert "Marked To Market" in eq_html
    for label in (
        "Closed-Trade Max DD",
        "Open-Trade Max DD",
        "Trading Costs",
        "Long vs. Short Profit",
        "Sortino",
        "CAGR / Calmar",
        "DD Recovery Time",
        "Consecutive Streaks",
        "Biggest Win Trade",
        "Biggest Loss Trade",
        "Biggest Win Day",
        "Biggest Loss Day",
        "Biggest Win Month",
        "Biggest Loss Month",
    ):
        assert label in eq_html, f"Missing '{label}' in equity chart HTML"
    assert "open_trade_max_drawdown" in eq_res["metrics_displayed"]
    assert "sortino" in eq_res["metrics_displayed"]
    assert "calmar" in eq_res["metrics_displayed"]

    # 2. Interactive OHLCV Visual Trades (Zero-CDN HiDPI Canvas)
    tr_res = router.dispatch("generate_trades_chart", {"source": "walkforward", "include_html": True})
    assert tr_res["status"] == "success"
    assert tr_res["zero_cdn"] is True
    assert "html" in tr_res
    tr_path = Path(tr_res["path"])
    assert tr_path.exists()
    tr_html = tr_path.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in tr_html
    assert "<canvas" in tr_html
    assert "Trade Ledger" in tr_html
    for label in ("Closed DD:", "Open DD:", "Costs:", "Long/Short:", "Sortino:", "CAGR:", "Calmar:", "DD Recovery:", "Streaks:"):
        assert label in tr_html, f"Missing '{label}' in trades chart HTML"

    # 3. Animated Monte Carlo Fan Chart (Zero-CDN HiDPI Canvas)
    mc_res = router.dispatch("generate_monte_carlo_chart", {"include_html": True})
    assert mc_res["status"] == "success"
    assert mc_res["zero_cdn"] is True
    assert "html" in mc_res
    mc_path = Path(mc_res["path"])
    assert mc_path.exists()
    mc_html = mc_path.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in mc_html
    assert "<canvas" in mc_html
    assert "requestAnimationFrame" in mc_html
    assert "Original OOS" in mc_html
    assert "Replay" in mc_html


def test_mtm_accumulates_overlapping_trades_and_skips_mismatched_symbols():
    import pandas as pd
    from stratgen_skill.engine.charts import _compute_mtm_and_buyhold

    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    # RB prices around $2.00/gal (point_value = $42,000)
    closes = [2.00, 2.05, 2.10, 2.15, 2.10, 2.05]
    df = pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": closes,
        "Low": closes,
        "Close": closes,
        "Volume": [1000.0] * 6,
    })

    # Two overlapping RB Long trades + one mismatched CL Short trade (entry $70.00)
    trades = [
        {
            "symbol": "RB",
            "side": "Long",
            "entry_time": "2024-01-02",
            "exit_time": "2024-01-08",
            "entry_price": 2.00,
            "exit_price": 2.10,
            "qty": 1,
            "net_pnl": 4200.0,
        },
        {
            "symbol": "RB",
            "side": "Long",
            "entry_time": "2024-01-03",
            "exit_time": "2024-01-08",
            "entry_price": 2.05,
            "exit_price": 2.10,
            "qty": 1,
            "net_pnl": 2100.0,
        },
        {
            "symbol": "CL",
            "side": "Short",
            "entry_time": "2024-01-02",
            "exit_time": "2024-01-08",
            "entry_price": 70.00,
            "exit_price": 69.00,
            "qty": 1,
            "net_pnl": 1000.0,
        },
    ]

    series = _compute_mtm_and_buyhold(df, trades, symbol="RB", starting_equity=100_000.0, contracts=1)
    # On bar 2 (2024-01-04, close=2.10):
    # Trade 1 unreal = (2.10 - 2.00) * 42000 = +4200
    # Trade 2 unreal = (2.10 - 2.05) * 42000 = +2100
    # CL trade MUST NOT be marked against RB close (which would add (70 - 2.10) * 42000 = +2.85M)
    assert series["mtm"][2] == 106_300.0
    assert max(series["mtm"]) < 120_000.0
