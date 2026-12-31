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


def test_rsi_wilder_nt8_parity_and_nbars_profit_exact_bar_offset(tmp_path: Path):
    """Regression test for v0.14.2 NT8 parity fixes:
    1. rsi() matches exact NinjaTrader 8 @RSI.cs Wilder smoothing (SMA seed + 1/p recursion + avg_loss==0 -> 100.0).
    2. NT8 codegen wires max_hold_bars_in_profit (_nbpL/_nbpS, LongNBarsProfit/ShortNBarsProfit, actNbpL/actNbpS),
       tracks _entryBarIndex on the fill bar, and checks barsHeld >= actNb - 1 / barsHeld >= actNbp - 1.
    3. QuantConnect Python codegen uses Wilder's RSI instead of simple rolling mean.
    4. WFO uses 250-bar warmup so SMA(100) is active on day 1 of OOS windows and persists max_hold_bars_in_profit.
    """
    import numpy as np
    from stratgen_skill.engine.indicators import rsi

    # 1. Exact NT8 @RSI.cs parity on a V-shaped rebound and monotonic rally (avg_loss == 0 -> 100.0)
    rally = np.linspace(100.0, 120.0, 20)
    r_rally = rsi(rally, 5)
    assert r_rally[-1] == 100.0, f"Expected 100.0 on pure rally, got {r_rally[-1]}"

    v_prices = np.array(
        [100.0, 98.0, 95.0, 91.0, 86.0, 82.0, 85.0, 89.0, 94.0, 99.0, 103.0, 106.0, 104.0, 108.0, 112.0],
        dtype=np.float64,
    )
    period = 5
    got = rsi(v_prices, period)
    # Reference NinjaTrader 8 @RSI.cs loop
    up = np.zeros_like(v_prices)
    dn = np.zeros_like(v_prices)
    for i in range(1, len(v_prices)):
        diff = v_prices[i] - v_prices[i - 1]
        up[i] = max(diff, 0.0)
        dn[i] = max(-diff, 0.0)
    avg_u = float(np.mean(up[:period]))
    avg_d = float(np.mean(dn[:period]))
    expected = np.full_like(v_prices, 50.0)
    expected[period - 1] = 100.0 if avg_d == 0.0 else 100.0 - 100.0 / (1.0 + avg_u / avg_d)
    for i in range(period, len(v_prices)):
        avg_u = (avg_u * (period - 1) + up[i]) / period
        avg_d = (avg_d * (period - 1) + dn[i]) / period
        expected[i] = 100.0 if avg_d == 0.0 else 100.0 - 100.0 / (1.0 + avg_u / avg_d)
    assert np.allclose(got, expected, atol=1e-12)

    # 2. NT8 WFO + Backtest NBarsProfit wiring and exact fill-bar _entryBarIndex with >= actNb - 1 / actNbp - 1
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    upd = router.dispatch(
        "update_stratgen_settings",
        {"max_hold_bars": 20, "max_hold_bars_in_profit": 10},
    )
    assert upd["status"] == "success"

    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "ES",
            "years": 6.0,
            "windows": 3,
            "in_sample_ratio": 0.50,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "Close > SMA(100) && RSI(10) < 40",
            "short_entry_expression": "Close < SMA(100) && RSI(10) > 60",
            "sl_dollars_grid": [2000, 3000],
            "pt_dollars_grid": [3000, 4000],
        },
    )
    assert wf["status"] == "success"
    assert wf["windows"][0]["selected_max_hold_bars"] == 20
    assert wf["windows"][0]["selected_max_hold_bars_in_profit"] == 10

    nt = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt["status"] == "success"
    cs = nt["code"]
    assert "private int _entryBarIndex = -1;" in cs
    assert "if (Position.MarketPosition == MarketPosition.Flat)" in cs
    assert "else if (_entryBarIndex < 0)" in cs
    assert "LongNBars = 20;" in cs
    assert "LongNBarsProfit = 10;" in cs
    assert "ShortNBars = 20;" in cs
    assert "ShortNBarsProfit = 10;" in cs
    assert "_nbL[0] = 20; _nbpL[0] = 10;" in cs
    assert "_nbS[0] = 20; _nbpS[0] = 10;" in cs
    assert "NBars:20 NBarsProfit:10" in cs
    assert "int actNbpL = useLiveOverride ? LongNBarsProfit : (_activeLong >= 0 ? _nbpL[_activeLong] : 0);" in cs
    assert "int actNbpS = useLiveOverride ? ShortNBarsProfit : (_activeShort >= 0 ? _nbpS[_activeShort] : 0);" in cs
    assert 'if (actNbL > 0 && barsHeld >= actNbL - 1) { ExitLong("NBars_BarClose", "SG_Long"); return; }' in cs
    assert 'if (actNbpL > 0 && curPnl > 0 && barsHeld >= actNbpL - 1) { ExitLong("NBarsProfit_BarClose", "SG_Long"); return; }' in cs
    assert 'if (actNbS > 0 && barsHeld >= actNbS - 1) { ExitShort("NBars_BarClose", "SG_Short"); return; }' in cs
    assert 'if (actNbpS > 0 && curPnl > 0 && barsHeld >= actNbpS - 1) { ExitShort("NBarsProfit_BarClose", "SG_Short"); return; }' in cs

    # 3. QuantConnect Python exporter uses Wilder's recursive RSI (not simple np.mean)
    qc = router.dispatch("generate_python_code", {"mode": "walkforward"})
    assert qc["status"] == "success"
    assert "avg_u = (avg_u * pm1 + up[idx_r]) * inv_p" in qc["code"]
    ast.parse(qc["code"])


def test_ninjatrader_daily_stop_loss_and_profit_target_parity(tmp_path: Path):
    """Verify NT8 C# codegen emits bar-close DailyStopLoss & DailyProfitTarget parity with session lockout."""
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # 1. Backtest with per-call daily_stop_loss_dollars=1500, daily_profit_target_dollars=3000, max_hold_bars=120
    bt = router.dispatch(
        "run_backtest",
        {
            "symbol": "NQ",
            "years": 3.0,
            "long_entry_expression": "Close > SMA(50) && RSI(14) < 45",
            "stop_loss_pct": 0.0,
            "profit_target_pct": 0.0,
            "max_hold_bars": 120,
            "daily_stop_loss_dollars": 1500.0,
            "daily_profit_target_dollars": 3000.0,
            "exit_on_session_close": True,
            "session_close_time": "15:30",
        },
    )
    assert bt["status"] == "success"

    nt_bt = router.dispatch("generate_ninjatrader_code", {"strategy_name": "NQTR2", "mode": "backtest"})
    assert nt_bt["status"] == "success"
    assert nt_bt["global_rules_embedded"]["daily_stop_loss_dollars"] == 1500.0
    assert nt_bt["global_rules_embedded"]["daily_profit_target_dollars"] == 3000.0
    cs = nt_bt["code"]
    assert 'GroupName = "Exits (Daily Risk)"' in cs
    assert "public double DailyProfitTarget { get; set; }" in cs
    assert "public double DailyStopLoss { get; set; }" in cs
    assert "DailyProfitTarget = 3000.0;" in cs
    assert "DailyStopLoss = 1500.0;" in cs
    assert "LongNBars = 120;" in cs
    assert "ShortNBars = 120;" in cs
    assert "int dayKey = Time[0].Year * 10000 + Time[0].Month * 100 + Time[0].Day;" in cs
    assert "double totalDayPnlL = _dailyRealized + curPnl;" in cs
    assert "double totalDayPnlS = _dailyRealized + curPnl;" in cs
    assert 'if (actDpt > 0 && totalDayPnlL >= actDpt) { _dailyLocked = true; ExitLong("DailyPT_BarClose", "SG_Long"); return; }' in cs
    assert 'if (actDsl > 0 && totalDayPnlL <= -actDsl) { _dailyLocked = true; ExitLong("DailySL_BarClose", "SG_Long"); return; }' in cs
    assert 'if (actDpt > 0 && totalDayPnlS >= actDpt) { _dailyLocked = true; ExitShort("DailyPT_BarClose", "SG_Short"); return; }' in cs
    assert 'if (actDsl > 0 && totalDayPnlS <= -actDsl) { _dailyLocked = true; ExitShort("DailySL_BarClose", "SG_Short"); return; }' in cs
    assert "&& !_periodLockedLong && !_dailyLocked;" in cs
    assert "&& !_periodLockedShort && !_dailyLocked;" in cs

    # 2. Walk-Forward with daily_stop_loss_dollars=1500 propagates into generated NT8 code
    wf = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "NQ",
            "years": 6.0,
            "windows": 3,
            "in_sample_ratio": 0.50,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "Close > SMA(100) && RSI(14) < 45",
            "sl_dollars_grid": [2000, 3000],
            "pt_dollars_grid": [3000, 4000],
            "daily_stop_loss_dollars": 1500.0,
            "max_hold_bars": 120,
        },
    )
    assert wf["status"] == "success"
    assert wf["windows"][0]["selected_daily_stop_loss_dollars"] == 1500.0
    nt_wf = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt_wf["status"] == "success"
    assert "DailyStopLoss = 1500.0;" in nt_wf["code"]
    assert nt_wf["global_rules_embedded"]["daily_stop_loss_dollars"] == 1500.0

    # 3. Periodic percent mode with periodic_risk_period="Daily" resolves to dollar DailyStopLoss
    nt_pct = router.dispatch(
        "generate_ninjatrader_code",
        {
            "mode": "backtest",
            "daily_stop_loss_dollars": 0.0,
            "daily_profit_target_dollars": 0.0,
        },
    )
    assert nt_pct["status"] == "success"
    assert "DailyStopLoss = 0.0;" in nt_pct["code"]


def test_time_hhmm_and_prior_day_gap_signals_nt8_parity():
    """Verify exact 09:45 EST time (TimeHHMM, Hour, Minute) and prior-day gap
    (PrevDayClose, DayOpen, SessionGapPct, GapFromPrevDayPct, DayGapDown, DayGapUp)
    signals in Python and 1-for-1 NinjaTrader 8 C# parity."""
    import numpy as np
    import pandas as pd
    from stratgen_skill.config import StratGenSettings
    from stratgen_skill.engine.codegen import generate_ninjatrader8_code
    from stratgen_skill.engine.indicators import (
        day_gap_down,
        day_gap_up,
        day_open,
        evaluate_rule,
        gap_from_prev_day_pct,
        mirror_rule_to_short,
        prev_day_close,
        session_gap_pct,
    )

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2025-01-02 09:30:00",
                    "2025-01-02 09:45:00",
                    "2025-01-02 15:45:00",
                    "2025-01-03 09:30:00",
                    "2025-01-03 09:45:00",
                    "2025-01-03 15:45:00",
                    "2025-01-06 09:30:00",
                    "2025-01-06 09:45:00",
                ]
            ),
            "Open": [100.0, 101.0, 102.0, 99.0, 99.5, 100.5, 102.0, 102.5],
            "High": [101.5, 102.0, 103.0, 99.8, 100.2, 101.2, 102.8, 103.0],
            "Low": [99.5, 100.5, 101.5, 98.5, 99.0, 100.0, 101.5, 102.0],
            "Close": [101.0, 101.5, 100.0, 99.4, 99.2, 100.0, 102.2, 102.8],
            "Volume": [1000.0] * 8,
        }
    )

    pdc = prev_day_close(df["Date"], df["Close"].to_numpy())
    do = day_open(df["Date"], df["Open"].to_numpy())
    sgap = session_gap_pct(df["Date"], df["Open"].to_numpy(), df["Close"].to_numpy())
    cgap = gap_from_prev_day_pct(df["Date"], df["Close"].to_numpy())
    gdn = day_gap_down(df["Date"], df["Open"].to_numpy(), df["Close"].to_numpy(), 0.5)
    gup = day_gap_up(df["Date"], df["Open"].to_numpy(), df["Close"].to_numpy(), 0.5)

    # Day 0: no prior day -> PrevDayClose is NaN, gaps are 0.0
    assert np.all(np.isnan(pdc[:3]))
    assert np.allclose(do[:3], 100.0)
    assert np.allclose(sgap[:3], 0.0)
    assert np.allclose(cgap[:3], 0.0)
    assert np.allclose(gdn[:3], 0.0)
    assert np.allclose(gup[:3], 0.0)

    # Day 1 (2025-01-03): PrevDayClose=100.0, DayOpen=99.0 -> SessionGapPct = -1.0%
    assert np.allclose(pdc[3:6], 100.0)
    assert np.allclose(do[3:6], 99.0)
    assert np.allclose(sgap[3:6], -1.0)
    assert np.isclose(cgap[4], -0.8)
    assert np.allclose(gdn[3:6], 1.0)
    assert np.allclose(gup[3:6], 0.0)

    # Day 2 (2025-01-06): PrevDayClose=100.0, DayOpen=102.0 -> SessionGapPct = +2.0%
    assert np.allclose(pdc[6:], 100.0)
    assert np.allclose(do[6:], 102.0)
    assert np.allclose(sgap[6:], 2.0)
    assert np.isclose(cgap[7], 2.8)
    assert np.allclose(gdn[6:], 0.0)
    assert np.allclose(gup[6:], 1.0)

    # Exact 09:45 EST rule evaluation
    long_mask = evaluate_rule(
        df,
        "TimeHHMM == 945 && Hour == 9 && Minute == 45 && DayGapDown(0.5) == 1 && SessionGapPct <= -0.5 && GapFromPrevDayPct < 0 && Close < PrevDayClose && Close > DayOpen",
    )
    assert long_mask.tolist() == [False, False, False, False, True, False, False, False]

    short_mask = evaluate_rule(
        df,
        "TimeHHMM == 945 && DayGapUp(0.5) == 1 && SessionGapPct >= 0.5 && GapFromPrevDayPct > 0 && Close > PrevDayClose && Close > DayOpen",
    )
    assert short_mask.tolist() == [False, False, False, False, False, False, False, True]

    # Auto-mirror support
    assert "DayGapDown" in mirror_rule_to_short("DayGapUp(0.5) == 1")
    assert "DayGapUp" in mirror_rule_to_short("DayGapDown(0.5) == 1")

    # Transpiler & NinjaTrader 8 C# parity
    expr = "TimeHHMM == 945 && Hour == 9 && Minute == 45 && DayGapDown(0.25) == 1 && SessionGapPct <= -0.25 && GapFromPrevDayPct < 0 && Close < PrevDayClose && Close < DayOpen"
    nt_expr = transpile_rule_for_platform(expr, "ninjatrader")
    assert "(Time[0].Hour * 100 + Time[0].Minute)" in nt_expr
    assert "Time[0].Hour" in nt_expr
    assert "Time[0].Minute" in nt_expr
    assert "CalcSessionGapPct()" in nt_expr
    assert "CalcGapFromPrevDayPct()" in nt_expr
    assert "CalcPrevDayClose()" in nt_expr
    assert "CalcDayOpen()" in nt_expr

    nt = generate_ninjatrader8_code(
        "GapTimeParity",
        "NQ",
        {
            "long_entry": expr,
            "short_entry": "TimeHHMM == 945 && DayGapUp(0.25) == 1",
            "long_exit": "TimeHHMM >= 1530",
            "short_exit": "TimeHHMM >= 1530",
        },
        StratGenSettings(),
        mode="backtest",
        timeframe="15m",
    )
    assert nt["status"] == "success"
    cs = nt["code"]
    assert "UpdateSessionDayState();" in cs
    assert "private void UpdateSessionDayState()" in cs
    assert "private double CalcPrevDayClose()" in cs
    assert "private double CalcDayOpen()" in cs
    assert "private double CalcSessionGapPct()" in cs
    assert "private double CalcGapFromPrevDayPct()" in cs
    assert "((CalcSessionGapPct() <= -0.25) ? 1.0 : 0.0)" in cs
    assert "((CalcSessionGapPct() >= 0.25) ? 1.0 : 0.0)" in cs


def test_nt8_native_wfo_p1_p2_ninjascript_properties_joint_and_separate(tmp_path: Path):
    """Verify native NT8 WFO exposes raw numeric p1 & p2 [NinjaScriptProperty] inputs
    (both default Param1/Param2 and custom names like GapThresholdPct/IndicatorPeriod,
    plus LongParam1/ShortParam1 for separate L+S WFO) with if (useLiveOverride) evaluation."""
    from stratgen_skill.config import StratGenSettings
    from stratgen_skill.engine.codegen import generate_ninjatrader8_code

    # 1. Exact NQFaderV3 pattern: p1 = double threshold (0.2..0.5), p2 = int indicator period (14, 20)
    tpls = {
        "long_entry": "TimeHHMM == 945 && GapFromPrevDayPct <= -{p1} && Close > KeltnerLower({p2}, 1.5)",
        "short_entry": "TimeHHMM == 945 && GapFromPrevDayPct >= {p1} && VROC({p2}) > 0",
        "long_exit": None,
        "short_exit": None,
    }
    wfo_wins = [
        {
            "is_start": "2015-01-02",
            "oos_start": "2016-01-04",
            "oos_end": "2016-12-30",
            "risk_mode": "currency",
            "selected_profit_target_dollars": 3000.0,
            "selected_stop_loss_dollars": 2000.0,
            "selected_p1": 0.3,
            "selected_p2": 20,
            "selected_long_entry": "TimeHHMM == 945 && GapFromPrevDayPct <= -0.3 && Close > KeltnerLower(20, 1.5)",
            "selected_short_entry": "TimeHHMM == 945 && GapFromPrevDayPct >= 0.3 && VROC(20) > 0",
        },
        {
            "is_start": "2016-01-04",
            "oos_start": "2017-01-03",
            "oos_end": "2017-12-29",
            "risk_mode": "currency",
            "selected_profit_target_dollars": 2000.0,
            "selected_stop_loss_dollars": 2000.0,
            "selected_p1": 0.5,
            "selected_p2": 14,
            "selected_long_entry": "TimeHHMM == 945 && GapFromPrevDayPct <= -0.5 && Close > KeltnerLower(14, 1.5)",
            "selected_short_entry": "TimeHHMM == 945 && GapFromPrevDayPct >= 0.5 && VROC(14) > 0",
        },
    ]

    # Custom names matching NQFaderV3.cs reference
    nt_custom = generate_ninjatrader8_code(
        strategy_name="NQFaderV3Test",
        symbol="NQ",
        rules={
            "long_entry": wfo_wins[-1]["selected_long_entry"],
            "short_entry": wfo_wins[-1]["selected_short_entry"],
            "long_exit": None,
            "short_exit": None,
        },
        settings=StratGenSettings(stop_loss_dollars=2000.0, profit_target_dollars=2000.0, exit_on_session_close=True, session_close_time="13:58"),
        mode="walkforward",
        wfo_windows=wfo_wins,
        timeframe="15m",
        rule_templates=tpls,
        p1_name="GapThresholdPct",
        p2_name="IndicatorPeriod",
        p1_grid=[0.2, 0.3, 0.4, 0.5],
        p2_grid=[14, 20],
    )
    cs = nt_custom["code"]
    assert nt_custom["optimizable_entry_params"] == [
        {"name": "GapThresholdPct", "type": "double", "default": 0.5},
        {"name": "IndicatorPeriod", "type": "int", "default": 14},
    ]
    assert 'GroupName = "Entry (Optimizable)", Order = 5' in cs
    assert "public double GapThresholdPct { get; set; }" in cs
    assert 'GroupName = "Entry (Optimizable)", Order = 6' in cs
    assert "public int IndicatorPeriod { get; set; }" in cs
    assert "GapThresholdPct = 0.5;" in cs
    assert "IndicatorPeriod = 14;" in cs
    assert "if (useLiveOverride)" in cs
    assert "(CalcGapFromPrevDayPct() <= (-GapThresholdPct)) && (Close[0] > KeltnerChannel(1.5, IndicatorPeriod).Lower[0])" in cs
    assert "(CalcGapFromPrevDayPct() >= GapThresholdPct) && (VROC(IndicatorPeriod, 1)[0] > 0)" in cs
    assert "switch (_activeLong)" in cs and "switch (_activeShort)" in cs
    assert "KeltnerChannel(1.5, 20).Lower[0]" in cs and "VROC(14, 1)[0] > 0" in cs

    # 2. Router end-to-end Joint WFO automatically persists rule_templates and emits Param1 / Param2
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
            "short_entry_expression": "Close < EMA({p1}) - {p2} * ATR({p1})",
            "p1_grid": [10, 20],
            "p2_grid": [0.5, 1.5],
            "sl_dollars_grid": [3000, 4000],
            "pt_dollars_grid": [4000, 5000],
        },
    )
    assert wf["status"] == "success"
    nt_joint = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt_joint["status"] == "success"
    cs_j = nt_joint["code"]
    assert "public int Param1 { get; set; }" in cs_j
    assert "public double Param2 { get; set; }" in cs_j
    assert "if (useLiveOverride)" in cs_j
    assert "EMA(Param1)[0]" in cs_j and "ATR(Param1)[0]" in cs_j and "Param2" in cs_j

    # 3. Separate Long/Short WFO emits independent LongParam1/LongParam2 & ShortParam1/ShortParam2
    sep = router.dispatch(
        "run_separate_long_short_walkforward",
        {
            "symbol": "NQ",
            "strategy_name": "NQ_Sep_NativeWFO",
            "start_date": "2019-01-01",
            "is_days": 365,
            "oos_days": 365,
            "reserve_blind_holdout_months": 0,
            "long_entry_expression": "Open > KeltnerUpper({p1}, {p2}) && PrevOpen1 < KeltnerUpper({p1}, {p2})",
            "auto_mirror_short": True,
            "add_to_portfolio": False,
            "p1_grid": [20, 30],
            "p2_grid": [1.5, 2.5],
            "sl_dollars_grid": [3000, 5000],
            "pt_dollars_grid": [3000, 5000],
        },
    )
    assert sep["status"] == "success"
    nt_sep = router.dispatch("generate_ninjatrader_code", {"mode": "walkforward"})
    assert nt_sep["status"] == "success"
    cs_s = nt_sep["code"]
    assert "public int LongParam1 { get; set; }" in cs_s
    assert "public double LongParam2 { get; set; }" in cs_s
    assert "public int ShortParam1 { get; set; }" in cs_s
    assert "public double ShortParam2 { get; set; }" in cs_s
    assert "KeltnerChannel(LongParam2, LongParam1).Upper[0]" in cs_s
    assert "KeltnerChannel(ShortParam2, ShortParam1).Lower[0]" in cs_s

    # 4. Stateful parity indicators (ZLEMA / SuperTrend) work with dynamic p1/p2 properties
    nt_parity = generate_ninjatrader8_code(
        strategy_name="DynamicParityTest",
        symbol="GC",
        rules={"long_entry": "Close > ZLEMA(20)", "short_entry": "Close < SuperTrend(14, 3.0)", "long_exit": None, "short_exit": None},
        settings=StratGenSettings(),
        mode="backtest",
        rule_templates={"long_entry": "Close > ZLEMA({p1})", "short_entry": "Close < SuperTrend({p1}, {p2})", "long_exit": None, "short_exit": None},
        p1_grid=[10, 20],
        p2_grid=[2.0, 3.0],
    )
    cs_p = nt_parity["code"]
    assert "public int Param1 { get; set; }" in cs_p
    assert "public double Param2 { get; set; }" in cs_p
    assert "_sgZlema_Close_Param1 = new ParityZlemaState(this, Param1);" in cs_p
    assert "_sgSuperTrend_Param1_Param2 = new ParitySuperTrendState(this, Param1, Param2);" in cs_p

    # 5. Walk-forward reference file matches native NT8 WFO p1/p2 pattern
    ref_path = Path(__file__).resolve().parents[1] / "walkforwardcodereference.txt"
    ref_text = ref_path.read_text(encoding="utf-8")
    assert "public double GapThresholdPct { get; set; }" in ref_text
    assert "public int IndicatorPeriod { get; set; }" in ref_text
    assert "if (useLiveOverride)" in ref_text





