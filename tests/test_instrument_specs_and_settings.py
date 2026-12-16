"""Regression tests for StratGen Desktop instrument specs, alphanumeric suffix resolution, and settings parity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from stratgen_skill.config import (
    DEFAULT_INSTRUMENTS,
    clear_custom_instruments,
    get_instrument_spec,
    resolve_sector_symbols,
)
from stratgen_skill.engine.data import YAHOO_SYMBOL_ALIASES
from stratgen_skill.router import StratGenRouter


@pytest.fixture(autouse=True)
def _reset_custom_instruments():
    clear_custom_instruments()
    yield
    clear_custom_instruments()


@pytest.mark.parametrize(
    "symbol,expected_pv,expected_tick,expected_margin,expected_class",
    [
        # StratGen Desktop Settings -> Import Data screenshot & full catalog
        ("6B1440", 125000.0, 0.0001, 2200.0, "Futures"),
        ("6E1440", 125000.0, 0.00005, 2860.0, "Futures"),
        ("6A1440", 100000.0, 0.00005, 2000.0, "Futures"),
        ("6C1440", 100000.0, 0.00005, 1500.0, "Futures"),
        ("6J1440", 12500000.0, 0.0000005, 3000.0, "Futures"),
        ("6S1440", 125000.0, 0.00005, 3500.0, "Futures"),
        ("BZ1440", 1000.0, 0.01, 7370.0, "Futures"),
        ("CL1440", 1000.0, 0.01, 5500.0, "Futures"),
        ("ES1440", 50.0, 0.25, 16793.0, "Futures"),
        ("GC1440", 100.0, 0.10, 6750.0, "Futures"),
        ("NG1440", 10000.0, 0.001, 4400.0, "Futures"),
        ("NQ1440", 20.0, 0.25, 24957.0, "Futures"),
        ("RTY1440", 50.0, 0.10, 8888.0, "Futures"),
        ("SI1440", 5000.0, 0.005, 9900.0, "Futures"),
        ("SI1440_SRV", 5000.0, 0.005, 9900.0, "Futures"),
        ("VX1440", 1000.0, 0.05, 6500.0, "Futures"),
        ("YM1440", 5.0, 1.0, 11783.0, "Futures"),
        ("ZB1440", 1000.0, 0.03125, 1980.0, "Futures"),
        ("ZN1440", 1000.0, 0.015625, 1485.0, "Futures"),
        ("ZF1440", 1000.0, 0.0078125, 1400.0, "Futures"),
        ("ZT1440", 2000.0, 0.00390625, 1265.0, "Futures"),
        ("UB1440", 1000.0, 0.03125, 3500.0, "Futures"),
        ("TN1440", 1000.0, 0.015625, 1800.0, "Futures"),
        ("ZS1440", 50.0, 0.25, 2200.0, "Futures"),
        ("ZW1440", 50.0, 0.25, 1925.0, "Futures"),
        ("ZC1440", 50.0, 0.25, 1500.0, "Futures"),
        ("ZM1440", 100.0, 0.10, 2000.0, "Futures"),
        ("ZL1440", 600.0, 0.01, 2000.0, "Futures"),
        ("ZR1440", 2000.0, 0.25, 1.0, "Futures"),
        ("ZO1440", 50.0, 0.25, 1.0, "Futures"),
        ("LB1440", 110.0, 0.50, 2000.0, "Futures"),
        ("FDAX1440", 25.0, 0.50, 2000.0, "Futures"),
        ("FDXS1440", 5.0, 1.0, 2000.0, "Futures"),
        ("FSXE1440", 10.0, 1.0, 2000.0, "Futures"),
        ("2YR1", 10.0, 0.001, 500.0, "Futures"),
        ("2YR720", 10.0, 0.001, 500.0, "Futures"),
        ("2YR1440", 10.0, 0.001, 500.0, "Futures"),
        ("5YR1", 10.0, 0.001, 500.0, "Futures"),
        ("10YR1440", 10.0, 0.001, 500.0, "Futures"),
        ("30YR720", 10.0, 0.001, 500.0, "Futures"),
        # Micros & alphanumeric roots
        ("M2K1440", 5.0, 0.10, 889.0, "Futures"),
        ("MYM1", 0.5, 1.0, 1178.0, "Futures"),
        ("M6A720", 10000.0, 0.0001, 200.0, "Futures"),
        ("M6B1440", 6250.0, 0.0001, 220.0, "Futures"),
        ("M6E1", 12500.0, 0.0001, 286.0, "Futures"),
        ("MCL1440", 100.0, 0.01, 550.0, "Futures"),
        ("MGC1440", 10.0, 0.10, 675.0, "Futures"),
        ("HG1440", 25000.0, 0.0005, 5000.0, "Futures"),
        ("MHG1440", 2500.0, 0.0005, 500.0, "Futures"),
        ("PL1440", 50.0, 0.10, 3000.0, "Futures"),
        # Livestock, Softs, Crypto, Equities
        ("LE1440", 400.0, 0.025, 2000.0, "Futures"),
        ("GF1440", 500.0, 0.025, 3000.0, "Futures"),
        ("HE1440", 400.0, 0.025, 2000.0, "Futures"),
        ("DC1440", 2000.0, 0.01, 1000.0, "Futures"),
        ("CC1440", 10.0, 1.0, 2000.0, "Futures"),
        ("KC1440", 375.0, 0.05, 3000.0, "Futures"),
        ("CT1440", 500.0, 0.01, 2500.0, "Futures"),
        ("SB1440", 1120.0, 0.01, 2000.0, "Futures"),
        ("OJ1440", 150.0, 0.05, 2000.0, "Futures"),
        ("BTC1440", 5.0, 5.0, 50000.0, "Futures"),
        ("MBT1440", 0.1, 5.0, 5000.0, "Futures"),
        ("ETH1440", 50.0, 0.50, 10000.0, "Futures"),
        ("MET1440", 0.5, 0.50, 1000.0, "Futures"),
        ("BTCUSD1440", 1.0, 1.0, 1.0, "Crypto"),
        ("ETHUSD1440", 1.0, 0.01, 1.0, "Crypto"),
        ("SPY1440", 1.0, 0.01, 1.0, "Equities"),
        ("AAPL1440", 1.0, 0.01, 1.0, "Equities"),
        ("NVDA1440", 1.0, 0.01, 1.0, "Equities"),
        ("TRIN1M1440", 1.0, 0.01, 1.0, "Futures"),
    ],
)
def test_desktop_instrument_specs_and_alphanumeric_suffix_resolution(
    symbol: str,
    expected_pv: float,
    expected_tick: float,
    expected_margin: float,
    expected_class: str,
):
    spec = get_instrument_spec(symbol)
    assert spec.point_value == pytest.approx(expected_pv)
    assert spec.tick_size == pytest.approx(expected_tick)
    assert spec.initial_margin == pytest.approx(expected_margin)
    assert spec.asset_class == expected_class


def test_sector_groups_and_yahoo_aliases_cover_new_instruments():
    assert len(DEFAULT_INSTRUMENTS) >= 85
    assert "6E" in resolve_sector_symbols("FX")
    assert "ZC" in resolve_sector_symbols("Grains")
    assert "KC" in resolve_sector_symbols("Softs")
    assert "LE" in resolve_sector_symbols("Livestock")
    assert "2YR" in resolve_sector_symbols("Yields")
    assert "FDAX" in resolve_sector_symbols("European Indices")
    assert "M2K" in resolve_sector_symbols("Micros")

    assert YAHOO_SYMBOL_ALIASES["6E"] == "6E=F"
    assert YAHOO_SYMBOL_ALIASES["ZC"] == "ZC=F"
    assert YAHOO_SYMBOL_ALIASES["HG"] == "HG=F"
    assert YAHOO_SYMBOL_ALIASES["FDAX"] == "^GDAXI"


def test_settings_instrument_overrides_and_desktop_fields(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path)

    # Update desktop settings + inline custom instrument override
    res = router.dispatch(
        "update_stratgen_settings",
        {
            "active_symbol": "FDAX1440",
            "active_timeframe": "1440",
            "selected_side": "Long",
            "strategy_name": "DAX_Trend_V1",
            "start_date": "2018-01-01",
            "end_date": "2024-01-01",
            "wf_execution_mode": "Continuous",
            "backtest_diverse_entries_only": False,
            "instrument_specs": {
                "MYFUT": {
                    "point_value": 250.0,
                    "tick_size": 0.05,
                    "initial_margin": 4200.0,
                    "security_type": "Future",
                }
            },
        },
    )
    assert res["status"] == "success"
    s = res["settings"]
    assert s["active_symbol"] == "FDAX1440"
    assert s["selected_side"] == "Long"
    assert s["strategy_name"] == "DAX_Trend_V1"
    assert s["wf_execution_mode"] == "Continuous"
    assert s["backtest_diverse_entries_only"] is False
    assert s["active_instrument_spec"]["point_value"] == 25.0
    assert s["active_instrument_spec"]["tick_size"] == 0.50
    assert s["active_instrument_spec"]["initial_margin"] == 2000.0
    assert s["known_instrument_count"] == len(DEFAULT_INSTRUMENTS)

    # Custom registered instrument resolves with timeframe suffix too
    custom_spec = get_instrument_spec("MYFUT1440")
    assert custom_spec.point_value == 250.0
    assert custom_spec.tick_size == 0.05
    assert custom_spec.initial_margin == 4200.0
    assert custom_spec.asset_class == "Futures"


def test_import_csv_with_instrument_spec_overrides(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path)
    csv_file = tmp_path / "custom_data.csv"
    pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=5, freq="B"),
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [1000, 1100, 1200, 1300, 1400],
        }
    ).to_csv(csv_file, index=False)

    res = router.dispatch(
        "import_csv_data",
        {
            "csv_path": str(csv_file),
            "symbol": "CUSTOMFUT",
            "timeframe": "Daily",
            "point_value": 150.0,
            "tick_size": 0.10,
            "init_margin": 3300.0,
            "security_type": "Future",
        },
    )
    assert res["status"] == "success"
    assert res["instrument_spec"]["point_value"] == 150.0
    assert res["instrument_spec"]["tick_size"] == 0.10
    assert res["instrument_spec"]["initial_margin"] == 3300.0
    assert res["instrument_spec"]["asset_class"] == "Futures"

    # Listed symbols include instrument spec metadata
    listed = router.dispatch("get_imported_data_symbols")
    match = [row for row in listed["symbols"] if row["symbol"] == "CUSTOMFUT"][0]
    assert match["point_value"] == 150.0
    assert match["tick_size"] == 0.10
    assert match["initial_margin"] == 3300.0
    assert match["asset_class"] == "Futures"
