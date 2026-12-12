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
