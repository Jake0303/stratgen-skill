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
