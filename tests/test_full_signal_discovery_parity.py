"""Regression tests verifying full StratGenV3 entry & exit signal catalog and discovery parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.data import generate_synthetic_ohlcv
from stratgen_skill.engine.discovery import (
    build_atomic_signal_rules,
    discover_strategies,
    generate_candidate_rule_sets,
)
from stratgen_skill.engine.indicators import (
    SIGNAL_CATALOG,
    evaluate_rule,
    mirror_rule_to_short,
)


def test_all_new_stratgenv3_signals_cataloged_and_evaluable():
    df = generate_synthetic_ohlcv("ES", years=2, seed=42, timeframe="Daily")
    catalog_names = {item["name"] for items in SIGNAL_CATALOG.values() for item in items}

    expected_expressions = {
        "BarRangePercent": "BarRangePercent() > 0.5",
        "BullishBodyPercent": "BullishBodyPercent() > 0.25",
        "BearishBodyPercent": "BearishBodyPercent() > 0.25",
        "UpperWickPercent": "UpperWickPercent() > 0.2",
        "LowerWickPercent": "LowerWickPercent() > 0.2",
        "OHLC": "Close > OHLC",
        "ElliottWaveBullishRetrace382": "Close > ElliottWaveBullishRetrace382(20)",
        "ElliottWaveBullishRetrace500": "Close > ElliottWaveBullishRetrace500(20)",
        "ElliottWaveBullishRetrace618": "Close > ElliottWaveBullishRetrace618(20)",
        "ElliottWaveBearishRetrace382": "Close < ElliottWaveBearishRetrace382(20)",
        "ElliottWaveBearishRetrace500": "Close < ElliottWaveBearishRetrace500(20)",
        "ElliottWaveBearishRetrace618": "Close < ElliottWaveBearishRetrace618(20)",
        "ElliottWaveImpulseExpansion": "ElliottWaveImpulseExpansion(20) > 0",
        "ElliottWaveCorrectiveCompression": "ElliottWaveCorrectiveCompression(20) > 0",
        "Support": "Close > Support(20)",
        "Resistance": "Close < Resistance(20)",
        "Doji": "Doji() > 0",
        "Hammer": "Hammer() > 0",
        "InvertedHammer": "InvertedHammer() > 0",
        "HangingMan": "HangingMan() > 0",
        "ShootingStar": "ShootingStar() > 0",
        "MorningStar": "MorningStar() > 0",
        "EveningStar": "EveningStar() > 0",
        "DarkCloudCover": "DarkCloudCover() > 0",
        "PiercingLine": "PiercingLine() > 0",
        "ThreeWhiteSoldiers": "ThreeWhiteSoldiers() > 0",
        "ThreeBlackCrows": "ThreeBlackCrows() > 0",
        "StickSandwich": "StickSandwich() > 0",
        "UpsideGapTwoCrows": "UpsideGapTwoCrows() > 0",
        "BreakawayGap": "BreakawayGap() > 0",
        "Consolidation": "Consolidation(10) > 0",
        "FlatBase": "FlatBase(15) > 0",
        "DoubleBottom": "DoubleBottom(20) > 0",
        "CupAndHandle": "CupAndHandle(30) > 0",
        "HeadAndShoulders": "HeadAndShoulders(20) > 0",
        "YTD": "YTD() > 0",
        "QTD": "QTD() > 0",
        "MTD": "MTD() > 0",
        "DayOfWeek": "DayOfWeek == Monday",
        "Month": "Month == January",
        "Quarter": "Quarter == 1",
        "Hour": "Hour >= 0",
        "IsOPEXReport": "IsOPEXReport() > 0",
        "IsJobs": "IsJobs() > 0",
        "IsOilEIACrudeReport": "IsOilEIACrudeReport() > 0",
        "IsNatGasEIAStorageReport": "IsNatGasEIAStorageReport() > 0",
        "IsCPI": "IsCPI() > 0",
        "IsPPI": "IsPPI() > 0",
        "IsISM": "IsISM() > 0",
        "IsHousing": "IsHousing() > 0",
        "IsHoliday": "IsHoliday() > 0",
    }

    for name, expr in expected_expressions.items():
        assert name in catalog_names, f"{name} missing from SIGNAL_CATALOG"
        res = evaluate_rule(df, expr)
        assert res.shape == (len(df),)
        assert res.dtype == bool


def test_bar_geometry_candlestick_and_ytd_exact_math():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]),
            "Open": [100.0, 100.0, 105.0, 110.0, 115.0],
            "High": [105.0, 105.0, 111.0, 116.0, 121.0],
            "Low": [95.0, 99.5, 104.0, 109.0, 114.0],
            "Close": [100.2, 104.0, 110.0, 115.0, 120.0],
            "Volume": [1000.0, 1200.0, 1500.0, 1600.0, 1800.0],
        }
    )
    # Bar 0: range = (105-95)/100 = 10%, body = 0.2% -> Doji!
    assert bool(evaluate_rule(df, "BarRangePercent() > 9.5")[0]) is True
    assert bool(evaluate_rule(df, "Doji() > 0")[0]) is True
    # Bars 2, 3, 4: ThreeWhiteSoldiers (bar 1,2,3 are 3 consecutive bullish higher closes -> idx 3 & 4)
    assert bool(evaluate_rule(df, "ThreeWhiteSoldiers() > 0")[3]) is True
    # YTD on bar 4: (120 - 100.2) / 100.2 = +19.76%
    assert bool(evaluate_rule(df, "YTD() > 19.0")[4]) is True
    # Calendar: 2025-01-06 is Monday, January, Q1
    assert bool(evaluate_rule(df, "DayOfWeek == Monday && Month == January && Quarter == 1")[2]) is True


def test_mirror_rule_covers_new_stratgenv3_pairs():
    assert mirror_rule_to_short("BullishBodyPercent() > 0.5") == "BearishBodyPercent() < 0.5"
    assert mirror_rule_to_short("LowerWickPercent() > 0.5") == "UpperWickPercent() < 0.5"
    assert mirror_rule_to_short("Close > Resistance(20)") == "Close < Support(20)"
    assert mirror_rule_to_short("Close > ElliottWaveBullishRetrace382(20)") == "Close < ElliottWaveBearishRetrace382(20)"
    assert "ShootingStar()" in (mirror_rule_to_short("Hammer() > 0") or "")
    assert "ThreeBlackCrows()" in (mirror_rule_to_short("ThreeWhiteSoldiers() > 0") or "")


@pytest.mark.parametrize(
    "family",
    [
        "ElliottWave",
        "SupportResistance",
        "FibPivot",
        "BarRange",
        "CandleBody",
        "Wick",
        "OHLC",
        "PriceAction",
        "Volume",
        "Candlestick",
        "Doji",
        "Hammer",
        "MorningStar",
        "ThreeWhiteSoldiers",
        "ChartPattern",
        "BreakawayGap",
        "Consolidation",
        "FlatBase",
        "DoubleBottom",
        "CupAndHandle",
        "HeadAndShoulders",
        "YTD",
        "QTD",
        "MTD",
        "DayOfWeek",
        "Month",
        "Quarter",
        "Hour",
        "Macro",
        "IsOPEXReport",
        "IsJobs",
        "IsOilEIACrudeReport",
        "IsNatGasEIAStorageReport",
        "IsCPI",
        "Donchian",
        "BB",
    ],
)
def test_all_new_families_generate_valid_entry_and_exit_discovery_rules(family: str):
    df = generate_synthetic_ohlcv("ES", years=1, seed=7, timeframe="Daily")
    atoms = build_atomic_signal_rules(family, price_source="Close")
    assert len(atoms) >= 1
    for atom in atoms:
        l_mask = evaluate_rule(df, atom["long"])
        s_mask = evaluate_rule(df, atom["short"])
        assert l_mask.shape == (len(df),)
        assert s_mask.shape == (len(df),)

    # Also verify family works as both entry AND exit in generate_candidate_rule_sets
    cands = generate_candidate_rule_sets(
        entry_signals=[family, "EMA"],
        exit_signals=[family],
        entry_rule_count=2,
        exit_rule_count=1,
        max_rule_combinations=4,
    )
    assert len(cands) >= 1
    assert cands[0]["long_exit_expression"] is not None
    assert cands[0]["short_exit_expression"] is not None


def test_discover_strategies_end_to_end_with_elliott_wave_and_bar_geometry_exits():
    df = generate_synthetic_ohlcv("ES", years=2, seed=11, timeframe="Daily")
    res = discover_strategies(
        df=df,
        symbol="ES",
        entry_signals=["ElliottWave", "BarRange", "Donchian"],
        exit_signals=["Wick", "OHLC"],
        entry_rule_count=2,
        exit_rule_count=1,
        settings=StratGenSettings(),
        sl_dollars_grid=[1000.0],
        pt_dollars_grid=[2000.0],
        max_rule_combinations=6,
        top_n=3,
    )
    assert res["rule_combinations_tested"] > 0
    assert res["total_backtests_evaluated"] > 0
    assert len(res["top_strategies"]) > 0
    assert res["top_strategies"][0]["rules"]["long_exit"] is not None
