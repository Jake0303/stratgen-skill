"""Tests for zero-placeholder 4-platform Backtest & Walk-Forward AST transpiler."""

import ast
from pathlib import Path

from stratgen_skill.engine.codegen import transpile_rule_for_platform
from stratgen_skill.router import StratGenRouter


def test_ast_transpiler_all_four_platforms():
    expr = "ZSCORE(20) < -1.5 && Close > SMA(200) && RSI(14) < 35"

    nt_cs = transpile_rule_for_platform(expr, "ninjatrader")
    assert "StdDev(20)[0]" in nt_cs
    assert "SMA(200)[0]" in nt_cs
    assert "RSI(14, 1)[0]" in nt_cs
    assert "&&" in nt_cs
    assert "Replace with" not in nt_cs

    qc_py = transpile_rule_for_platform(expr, "quantconnect")
    assert 'self._ind("ZSCORE", 20)' in qc_py
    assert 'self._ind("SMA", 200)' in qc_py
    assert 'self._ind("RSI", 14)' in qc_py
    assert "bar.Close" in qc_py

    ts_el = transpile_rule_for_platform(expr, "tradestation")
    assert "StdDev(Close, 20, 1)" in ts_el
    assert "Average(Close, 200)" in ts_el
    assert "RSI(Close, 14)" in ts_el

    mc_pl = transpile_rule_for_platform(expr, "multicharts")
    assert "StdDev(Close, 20, 1)" in mc_pl
    assert "Average(Close, 200)" in mc_pl


def test_backtest_and_walkforward_codegen_four_platforms(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # Run Pillar 3 Walk-Forward on NQ Daily
    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "NQ",
            "years": 6.0,
            "windows": 4,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "ZSCORE(20) < -1.5 && Close > SMA(100)",
            "long_exit_expression": "ZSCORE(20) >= 0.0",
            "short_entry_expression": "ZSCORE(20) > 1.8 && RSI(14) > 70",
            "short_exit_expression": "ZSCORE(20) <= 0.0",
            "sl_grid": [1.0, 2.0],
            "pt_grid": [2.0, 3.5],
        },
    )
    assert wf["status"] == "success"
    win_count = wf["windows_completed"]
    assert win_count >= 2

    # 1. NinjaTrader 8 Walk-Forward code (StratGenV3 Desktop canonical format)
    import re

    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    assert nt["mode"] == "walkforward"
    assert nt["walkforward_windows_embedded"] == win_count
    assert re.match(r"^nq1440LS_\d{8}_\d{6}_\d{3}_[0-9a-f]{6}\.cs$", nt["filename"])
    assert "Boundary Mode : HalfOpen" in nt["code"]
    assert "UseWalkForwardSchedule = true;" in nt["code"]
    assert "OverrideAfterDate = 0;" in nt["code"]
    assert "LongMonthProfitTarget" in nt["code"]
    assert "ShortMonthStopLoss" in nt["code"]
    assert "MaximumBarsLookBack = MaximumBarsLookBack.Infinite;" in nt["code"]
    assert "IncludeTradeHistoryInBacktest = true;" in nt["code"]
    assert "Slippage = 2.0;" in nt["code"]
    assert "ResolveWindowIndex" in nt["code"]
    assert "StdDev(20)[0]" in nt["code"]
    assert "SMA(100)[0]" in nt["code"]
    assert "Replace with" not in nt["code"]

    # 2. QuantConnect LEAN Python Walk-Forward code (must parse as valid Python syntax!)
    qc = router.dispatch("generate_python_code", {"strategy_name": "NQ_MR_WF", "mode": "walkforward"})
    assert qc["status"] == "success"
    assert qc["mode"] == "walkforward"
    assert qc["walkforward_windows_embedded"] == win_count
    assert f"class {qc['strategy_name']}(QCAlgorithm):" in qc["code"]
    assert "self.wf_schedule" in qc["code"]
    assert 'self._ind("ZSCORE", 20)' in qc["code"]
    ast.parse(qc["code"])  # Guarantee syntactically valid Python!

    # 3. TradeStation EasyLanguage Walk-Forward code
    ts = router.dispatch("generate_tradestation_code", {"strategy_name": "NQ_MR_WF", "mode": "walkforward"})
    assert ts["status"] == "success"
    assert ts["mode"] == "walkforward"
    assert ts["walkforward_windows_embedded"] == win_count
    assert "If Date >=" in ts["code"]
    assert "Average(Close, 100)" in ts["code"]
    assert "RSI(Close, 14)" in ts["code"]

    # 4. MultiCharts PowerLanguage Walk-Forward code
    mc = router.dispatch("generate_multicharts_code", {"strategy_name": "NQ_MR_WF", "mode": "walkforward"})
    assert mc["status"] == "success"
    assert mc["mode"] == "walkforward"
    assert mc["walkforward_windows_embedded"] == win_count
    assert "[IntrabarOrderGeneration = false];" in mc["code"]
    assert "If Date >=" in mc["code"]
    assert mc["filename"].startswith("NQ_MR_WF_") and mc["filename"].endswith(".pla")

    # Explicit Backtest mode sets UseWalkForwardSchedule = false
    nt_bt = router.dispatch("generate_ninjatrader_code", {"strategy_name": "NQ_MR_BT", "mode": "backtest"})
    assert nt_bt["mode"] == "backtest"
    assert nt_bt["walkforward_windows_embedded"] == 0
    assert "UseWalkForwardSchedule = false;" in nt_bt["code"]


def test_wfo_p1_p2_and_dollar_grids_exact_nq1440ls_parity(tmp_path: Path):
    import re

    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "NQ",
            "years": 6.0,
            "windows": 3,
            "in_sample_ratio": 0.50,
            "reserve_blind_holdout_months": 0,
            "long_entry_expression": "Open > EMA({p1}) + {p2} * ATR({p1})",
            "short_entry_expression": "High > EMA({p1}) + {p2} * ATR({p1})",
            "p1_grid": [10, 20, 30],
            "p2_grid": [0.5, 1.5],
            "sl_dollars_grid": [3000, 4000, 5000],
            "pt_dollars_grid": [3000, 4000, 5000],
        },
    )
    assert wf["status"] == "success"
    assert wf["risk_mode"] == "currency"
    assert wf["windows"][0]["selected_p1"] in (10, 20, 30)
    assert wf["windows"][0]["selected_p2"] in (0.5, 1.5)
    assert wf["windows"][0]["selected_stop_loss_dollars"] in (3000.0, 4000.0, 5000.0)
    assert "{p1}" not in wf["windows"][0]["selected_long_entry"]

    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    assert re.match(r"^nq1440LS_\d{8}_\d{6}_\d{3}_[0-9a-f]{6}\.cs$", nt["filename"])
    assert "private const bool usePerc = false;" in nt["code"]
    assert "private const bool useCurrency = true;" in nt["code"]
    assert "switch (_activeLong)" in nt["code"]
    assert "switch (_activeShort)" in nt["code"]
    assert "Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0])" in nt["code"]
    assert "case 0:" in nt["code"] and "case 1:" in nt["code"]


def test_keltner_crossover_calendar_wfo_and_auto_mirror_v060(tmp_path: Path):
    from stratgen_skill.engine.indicators import mirror_rule_to_short

    # 1. Verify directional mirror parity with StratGenV3 Desktop
    mirrored = mirror_rule_to_short("Open > KeltnerUpper(30, 2.5) && PrevOpen1 < KeltnerUpper(30, 2.5)")
    assert mirrored == "Open < KeltnerLower(30, 2.5) && PrevOpen1 > KeltnerLower(30, 2.5)"

    # 2. Verify 4-platform transpilation of KeltnerUpper, PrevOpen1, and CrossAbove (NT8/Desktop KeltnerChannel parity)
    nt_cs = transpile_rule_for_platform("Open > KeltnerUpper(30, 2.5) && PrevOpen1 < KeltnerUpper(30, 2.5)", "ninjatrader")
    assert "Open[0]" in nt_cs and "Open[1]" in nt_cs and "KeltnerChannel(2.5, 30).Upper[0]" in nt_cs
    el_cross = transpile_rule_for_platform("CrossAbove(Open, KeltnerUpper(30, 2.5))", "tradestation")
    assert "crosses above" in el_cross and "Average((High + Low + Close) / 3, 30)" in el_cross

    # 3. Verify calendar-day 365d IS / 365d OOS WFO from 2019-01-01 + auto_mirror_short=True
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "NQ",
            "start_date": "2019-01-01",
            "is_days": 365,
            "oos_days": 365,
            "reserve_blind_holdout_months": 0,
            "long_entry_expression": "Open > KeltnerUpper({p1}, {p2}) && PrevOpen1 < KeltnerUpper({p1}, {p2})",
            "auto_mirror_short": True,
            "p1_grid": [20, 30],
            "p2_grid": [1.5, 2.5],
            "sl_dollars_grid": [3000, 4000, 5000],
            "pt_dollars_grid": [3000, 4000, 5000],
        },
    )
    assert wf["status"] == "success"
    assert wf["windows_completed"] == 7
    assert wf["windows"][0]["is_start"].startswith("2019-01")
    assert wf["windows"][0]["oos_start"].startswith("2020-01")
    assert "KeltnerLower" in wf["windows"][0]["selected_short_entry"]

    # 4. Verify exported NinjaTrader & QuantConnect Python code parse cleanly with mirrored L+S
    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    assert "Side : Both (WalkForward windows)" in nt["code"]
    assert "Open[1]" in nt["code"] and "switch (_activeShort)" in nt["code"]

    qc = router.dispatch("generate_python_code", {"mode": "walkforward"})
    assert qc["status"] == "success"
    assert "KELTNER_UPPER" in qc["code"] and "KELTNER_LOWER" in qc["code"]
    ast.parse(qc["code"])


def test_separate_long_short_walkforward_and_independent_nt8_arrays_v070(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    res = router.dispatch(
        "run_separate_long_short_walkforward",
        {
            "symbol": "NQ",
            "strategy_name": "NQ_Keltner_Sep",
            "start_date": "2019-01-01",
            "is_days": 365,
            "oos_days": 365,
            "reserve_blind_holdout_months": 0,
            "long_entry_expression": "Open > KeltnerUpper({p1}, {p2}) && PrevOpen1 < KeltnerUpper({p1}, {p2})",
            "auto_mirror_short": True,
            "add_to_portfolio": True,
            "p1_grid": [20, 30],
            "p2_grid": [1.5, 2.5],
            "sl_dollars_grid": [3000, 5000],
            "pt_dollars_grid": [3000, 5000],
        },
    )
    assert res["status"] == "success"
    assert res["mode"] == "separate_long_short_combined"
    assert len(res["long_windows"]) == 7
    assert len(res["short_windows"]) == 7
    assert res["portfolio_entries"]["long_strategy"] == "NQ_Keltner_Sep_Long"
    assert res["portfolio_entries"]["short_strategy"] == "NQ_Keltner_Sep_Short"
    assert res["portfolio_entries"]["combined_strategy"] == "NQ_Keltner_Sep_Combined_LS"
    assert router.dispatch("get_portfolio_summary")["strategy_count"] == 3

    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    assert "Side : Both (WalkForward windows)" in nt["code"]
    assert "/* Walk-Forward Windows (Long):" in nt["code"]
    assert "* Walk-Forward Windows (Short):" in nt["code"]
    assert "[L0]" in nt["code"] and "[S0]" in nt["code"]
    assert "switch (_activeLong)" in nt["code"] and "switch (_activeShort)" in nt["code"]
