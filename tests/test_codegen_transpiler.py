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
    # Strategies without ZLEMA/SuperTrend/PSAR should not emit unused parity classes
    assert "ParityZlemaState" not in nt["code"]
    assert "ParitySuperTrendState" not in nt["code"]
    assert "ParityPsarState" not in nt["code"]


def test_nt8_exact_parity_series_for_zlema_supertrend_and_psar():
    from stratgen_skill.config import StratGenSettings
    from stratgen_skill.engine.codegen import generate_ninjatrader8_code, generate_python_code

    rules = {
        "long_entry": "CrossAbove(Close, ZLEMA(20))",
        "short_entry": "Close < SuperTrend(14, 3.0) && Close < PSAR(0.02, 0.20)",
        "long_exit": None,
        "short_exit": None,
    }
    wfo_long = [
        {
            "is_start": "2013-01-01",
            "oos_start": "2016-01-01",
            "oos_end": "2017-01-01",
            "selected_long_entry": "CrossAbove(Close, ZLEMA(10))",
            "selected_stop_loss_dollars": 4000.0,
            "selected_profit_target_dollars": 8000.0,
            "risk_mode": "currency",
        },
        {
            "is_start": "2014-01-01",
            "oos_start": "2017-01-01",
            "oos_end": "2018-01-01",
            "selected_long_entry": "CrossAbove(Close, ZLEMA(30))",
            "selected_stop_loss_dollars": 4000.0,
            "selected_profit_target_dollars": 8000.0,
            "risk_mode": "currency",
        },
    ]
    wfo_short = [
        {
            "is_start": "2013-01-01",
            "oos_start": "2016-01-01",
            "oos_end": "2017-01-01",
            "selected_short_entry": "Close < SuperTrend(10, 3.0) && Close < PSAR(0.02, 0.20)",
            "selected_stop_loss_dollars": 4000.0,
            "selected_profit_target_dollars": 8000.0,
            "risk_mode": "currency",
        },
        {
            "is_start": "2014-01-01",
            "oos_start": "2017-01-01",
            "oos_end": "2018-01-01",
            "selected_short_entry": "Close < SuperTrend(20, 3.0) && Close < PSAR(0.02, 0.20)",
            "selected_stop_loss_dollars": 4000.0,
            "selected_profit_target_dollars": 8000.0,
            "risk_mode": "currency",
        },
    ]

    nt = generate_ninjatrader8_code(
        strategy_name="GCTRParityTest",
        symbol="GC",
        rules=rules,
        settings=StratGenSettings(stop_loss_dollars=4000.0, profit_target_dollars=8000.0),
        mode="walkforward",
        wfo_windows_long=wfo_long,
        wfo_windows_short=wfo_short,
        timeframe="Daily",
    )
    cs = nt["code"]
    body_cs = cs.split("namespace NinjaTrader.NinjaScript.Strategies", 1)[1]

    # 1. Exact ZLEMA floor-lag parity (never NT8 built-in ZLEMA ceiling lag in code body)
    assert "ParityZlemaState" in body_cs
    assert "Lag = Math.Max(1, (Period - 1) / 2);" in body_cs
    assert "ZLEMA(" not in body_cs
    assert "_sgZlema_Close_10 = new ParityZlemaState(this, 10);" in cs
    assert "_sgZlema_Close_20 = new ParityZlemaState(this, 20);" in cs
    assert "_sgZlema_Close_30 = new ParityZlemaState(this, 30);" in cs
    # CrossAbove shifts [0] -> [1] cleanly on parity series
    assert "_sgZlema_Close_10.Values[0]" in cs and "_sgZlema_Close_10.Values[1]" in cs

    # 2. Exact recursive Wilder-ATR SuperTrend parity (never broken 1-bar stateless ternary)
    assert "ParitySuperTrendState" in cs
    assert "double alpha = 1.0 / Period;" in cs
    assert "if (_isUp && c < finalLower) _isUp = false;" in cs
    assert "_sgSuperTrend_10_3 = new ParitySuperTrendState(this, 10, 3);" in cs
    assert "_sgSuperTrend_14_3 = new ParitySuperTrendState(this, 14, 3);" in cs
    assert "_sgSuperTrend_20_3 = new ParitySuperTrendState(this, 20, 3);" in cs
    assert "((Close[0] >= ((High[0] + Low[0]) * 0.5 -" not in cs

    # 3. Exact PSAR parity
    assert "ParityPsarState" in cs
    assert "_sgPsar_0p02_0p2 = new ParityPsarState(this, 0.02, 0.2);" in cs
    assert "ParabolicSAR(" not in cs

    # 4. Initialized in State.DataLoaded and updated before BarsRequiredToTrade guard
    assert "else if (State == State.DataLoaded)" in cs
    update_pos = cs.index("UpdateParityIndicators();")
    guard_pos = cs.index("if (CurrentBar < BarsRequiredToTrade) return;")
    assert update_pos < guard_pos

    # 5. QuantConnect Python code also supports SUPERTREND and PSAR and parses cleanly
    qc = generate_python_code(
        strategy_name="GCTRParityQC",
        symbol="GC",
        rules=rules,
        settings=StratGenSettings(),
        mode="backtest",
        timeframe="Daily",
    )
    assert 'if kind == "SUPERTREND":' in qc["code"]
    assert 'if kind == "PSAR":' in qc["code"]
    ast.parse(qc["code"])


def test_nt8_wfo_trailing_stop_dollars_currency_math_and_open_final_window(tmp_path: Path):
    """Regression test for three NT8 WFO codegen bugs:
    1. trailing_stop_dollars serialized into _trL[i], _trS[i], LongTrailStop, ShortTrailStop.
    2. useCurrency-aware dollar pullback math for trailDd on both Long and Short sides.
    3. Final WFO window _endL[last] / _endS[last] emitted as DateTime(9999, 12, 31) so holdout/live trades aren't flattened.
    """
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    upd = router.dispatch("update_stratgen_settings", {"trailing_stop_dollars": 3500.0})
    assert upd["status"] == "success"

    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "NQ",
            "years": 6.0,
            "windows": 3,
            "in_sample_ratio": 0.50,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "Close > SMA({p1})",
            "short_entry_expression": "Close < SMA({p1})",
            "p1_grid": [20, 50],
            "sl_dollars_grid": [3000, 4000],
            "pt_dollars_grid": [4000, 6000],
        },
    )
    assert wf["status"] == "success"
    win_count = wf["windows_completed"]
    assert win_count >= 2
    assert wf["locked_final_params"]["trailing_stop_dollars"] == 3500.0
    assert wf["windows"][0]["selected_trailing_stop_dollars"] == 3500.0

    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    cs = nt["code"]

    # 1. trailing_stop_dollars serialized into _trL, _trS, LongTrailStop, ShortTrailStop, and header comment
    assert "private const bool useCurrency = true;" in cs
    assert "LongTrailStop = 3500.0;" in cs
    assert "ShortTrailStop = 3500.0;" in cs
    assert "TR:3500 " in cs
    for idx in range(win_count):
        assert f"_trL[{idx}] = 3500.0;" in cs
        assert f"_trS[{idx}] = 3500.0;" in cs

    # 2. Dollar trail-stop pullback math guarded by useCurrency for both Long and Short
    assert "(_peakFavPrice - Close[0]) * Instrument.MasterInstrument.PointValue * Math.Abs(Position.Quantity)" in cs
    assert "(Close[0] - _peakFavPrice) * Instrument.MasterInstrument.PointValue * Math.Abs(Position.Quantity)" in cs
    assert "(_peakFavPrice - Close[0]) / _peakFavPrice * 100.0" in cs
    assert "(Close[0] - _peakFavPrice) / _peakFavPrice * 100.0" in cs

    # 3. Final WFO window end date is open (9999-12-31), while earlier windows keep their historical oos_end
    last_idx = win_count - 1
    assert f"_endL[{last_idx}] = new DateTime(9999, 12, 31);" in cs
    assert f"_endS[{last_idx}] = new DateTime(9999, 12, 31);" in cs
    assert "_endL[0] = new DateTime(9999, 12, 31);" not in cs
    assert "_endS[0] = new DateTime(9999, 12, 31);" not in cs

    # Also verify backtest mode serializes trailing_stop_dollars properly
    nt_bt = router.dispatch("generate_ninjatrader_code", {"mode": "backtest"})
    assert nt_bt["status"] == "success"
    assert "LongTrailStop = 3500.0;" in nt_bt["code"]
    assert "ShortTrailStop = 3500.0;" in nt_bt["code"]
    assert "_trL[0] = 3500.0;" in nt_bt["code"]
    assert "_trS[0] = 3500.0;" in nt_bt["code"]
    assert "_endL[0] = new DateTime(9999, 12, 31);" in nt_bt["code"]

