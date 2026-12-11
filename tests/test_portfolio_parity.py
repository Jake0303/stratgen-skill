"""Verification suite for all 12 StratGenV3 Desktop Portfolio Lab operations & codegen."""

from pathlib import Path

from stratgen_skill.router import StratGenRouter


def test_all_twelve_desktop_portfolio_operations(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # 1. Run Long strategy on ES and add to portfolio
    router.dispatch(
        "run_backtest",
        {
            "symbol": "ES",
            "years": 3.0,
            "long_entry_expression": "ZSCORE(20) < -1.2",
            "long_exit_expression": "ZSCORE(20) >= 0.2",
        },
    )
    add_long = router.dispatch("manage_portfolio", {"action": "add", "strategy_name": "ES_Long_MR", "added_on": "2025-01-01"})
    assert add_long["status"] == "success"
    assert add_long["side"] == "Long"

    # 2. Run Short strategy on ES and add to portfolio
    router.dispatch(
        "run_backtest",
        {
            "symbol": "ES",
            "years": 3.0,
            "short_entry_expression": "ZSCORE(20) > 1.2",
            "short_exit_expression": "ZSCORE(20) <= -0.2",
        },
    )
    add_short = router.dispatch("manage_portfolio", {"action": "add", "strategy_name": "ES_Short_MR", "added_on": "2025-01-01"})
    assert add_short["status"] == "success"
    assert add_short["side"] == "Short"

    # 3. Rename strategy (Desktop 'Rename')
    ren = router.dispatch("manage_portfolio", {"action": "rename", "strategy_name": "ES_Short_MR", "new_name": "ES_Short_ZScore"})
    assert ren["status"] == "success"
    assert ren["new_name"] == "ES_Short_ZScore"

    # 4. Combine L+S (Desktop 'Combine L+S')
    comb = router.dispatch(
        "combine_portfolio_long_short",
        {"long_strategy": "ES_Long_MR", "short_strategy": "ES_Short_ZScore", "combined_name": "ES_Combined_LS"},
    )
    assert comb["status"] == "success"
    assert comb["combined_strategy"]["side"] == "L+S"

    # 5. Correlation Matrix (Desktop 'Correlation')
    corr = router.dispatch("run_correlation_analysis", {"metric": "DailyPnL"})
    assert corr["status"] == "success"
    assert len(corr["strategies"]) == 3

    # 6. Portfolio Equity Curve + HTML report (Desktop 'Equity')
    eq = router.dispatch("get_portfolio_equity_curve", {"export_html": True})
    assert eq["status"] == "success"
    assert eq["equity_points"] > 0
    assert Path(eq["html_report_path"]).exists()

    # 7. Portfolio Monte Carlo (Desktop 'Monte Carlo')
    pmc = router.dispatch("run_monte_carlo_analysis", {"scope": "portfolio", "simulations": 500})
    assert pmc["status"] == "success"
    assert pmc["scope"] == "portfolio"

    # 8. Check PnL / Incubation (Desktop 'Check PnL')
    inc = router.dispatch("check_portfolio_incubation")
    assert inc["status"] == "success"
    assert inc["checked_count"] == 3

    # 9. Parameter Heatmap (Desktop 'Param Heatmap')
    hm = router.dispatch(
        "get_parameter_heatmap",
        {"strategy_name": "ES_Long_MR", "x_values": [1.0, 2.0], "y_values": [2.0, 3.0], "metric": "Ret/DD"},
    )
    assert hm["status"] == "success"
    assert hm["best_cell"] is not None

    # 10. Multi-platform Code Export (NT8, TradeStation, MultiCharts, QuantConnect Python)
    nt8 = router.dispatch("generate_ninjatrader_code", {"strategy_name": "ES_Combined_LS"})
    ts = router.dispatch("generate_tradestation_code", {"strategy_name": "ES_Combined_LS"})
    mc = router.dispatch("generate_multicharts_code", {"strategy_name": "ES_Combined_LS"})
    py = router.dispatch("generate_python_code", {"strategy_name": "ES_Combined_LS"})
    assert nt8["status"] == "success" and "Calculate = Calculate.OnBarClose;" in nt8["code"]
    assert ts["status"] == "success" and "MarketPosition" in ts["code"]
    assert mc["status"] == "success" and "[IntrabarOrderGeneration = false];" in mc["code"]
    assert py["status"] == "success" and f"class {py['strategy_name']}(QCAlgorithm):" in py["code"]

    # 11. Export Trades CSV
    exp = router.dispatch("export_trades", {"format": "csv", "strategy_name": "ES_Combined_LS"})
    assert exp["status"] == "success"
    assert Path(exp["path"]).exists()

    # 12. Save, Clear, Load, Remove
    sv = router.dispatch("manage_portfolio", {"action": "save", "portfolio_file": "backup.json"})
    assert sv["status"] == "success"
    router.dispatch("manage_portfolio", {"action": "clear"})
    assert router.dispatch("get_portfolio_summary")["strategy_count"] == 0
    ld = router.dispatch("manage_portfolio", {"action": "load", "portfolio_file": "backup.json"})
    assert ld["status"] == "success" and ld["count"] == 3
    rm = router.dispatch("manage_portfolio", {"action": "remove", "strategy_name": "ES_Combined_LS"})
    assert rm["status"] == "success" and rm["remaining"] == 2
