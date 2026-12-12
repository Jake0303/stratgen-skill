"""Tests for interactive animated HTML chart generation (ECharts 5 + TradingView Lightweight Charts v4)."""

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

    # 1. Animated Equity vs Buy & Hold (Apache ECharts 5)
    eq_res = router.dispatch("generate_equity_chart", {"source": "walkforward"})
    assert eq_res["status"] == "success"
    assert eq_res["library"] == "Apache ECharts 5"
    eq_path = Path(eq_res["path"])
    assert eq_path.exists()
    eq_html = eq_path.read_text(encoding="utf-8")
    assert "echarts.min.js" in eq_html
    assert "Buy & Hold" in eq_html
    assert "Marked To Market" in eq_html

    # 2. Interactive OHLCV Visual Trades (TradingView Lightweight Charts v4)
    tr_res = router.dispatch("generate_trades_chart", {"source": "walkforward"})
    assert tr_res["status"] == "success"
    assert tr_res["library"] == "TradingView Lightweight Charts v4"
    tr_path = Path(tr_res["path"])
    assert tr_path.exists()
    tr_html = tr_path.read_text(encoding="utf-8")
    assert "lightweight-charts" in tr_html
    assert "addCandlestickSeries" in tr_html
    assert "setMarkers" in tr_html

    # 3. Animated Monte Carlo Fan Chart (Apache ECharts 5)
    mc_res = router.dispatch("generate_monte_carlo_chart", {})
    assert mc_res["status"] == "success"
    assert mc_res["library"] == "Apache ECharts 5"
    mc_path = Path(mc_res["path"])
    assert mc_path.exists()
    mc_html = mc_path.read_text(encoding="utf-8")
    assert "echarts.min.js" in mc_html
    assert "Median Path" in mc_html
    assert "Original OOS" in mc_html
    assert "Replay" in mc_html
