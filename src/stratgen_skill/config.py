"""Global execution defaults, instrument specs, and 5-Pillar pass thresholds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional


@dataclass
class InstrumentSpec:
    symbol: str
    tick_size: float
    point_value: float
    asset_class: str = "Futures"


DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "ES": InstrumentSpec("ES", tick_size=0.25, point_value=50.0, asset_class="Futures"),
    "MES": InstrumentSpec("MES", tick_size=0.25, point_value=5.0, asset_class="Futures"),
    "NQ": InstrumentSpec("NQ", tick_size=0.25, point_value=20.0, asset_class="Futures"),
    "MNQ": InstrumentSpec("MNQ", tick_size=0.25, point_value=2.0, asset_class="Futures"),
    "YM": InstrumentSpec("YM", tick_size=1.0, point_value=5.0, asset_class="Futures"),
    "RTY": InstrumentSpec("RTY", tick_size=0.10, point_value=50.0, asset_class="Futures"),
    "CL": InstrumentSpec("CL", tick_size=0.01, point_value=1000.0, asset_class="Futures"),
    "GC": InstrumentSpec("GC", tick_size=0.10, point_value=100.0, asset_class="Futures"),
    "SI": InstrumentSpec("SI", tick_size=0.005, point_value=5000.0, asset_class="Futures"),
    "SPY": InstrumentSpec("SPY", tick_size=0.01, point_value=100.0, asset_class="Equities"),
    "QQQ": InstrumentSpec("QQQ", tick_size=0.01, point_value=100.0, asset_class="Equities"),
    "BTCUSD": InstrumentSpec("BTCUSD", tick_size=1.0, point_value=1.0, asset_class="Crypto"),
}


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    key = symbol.strip().upper()
    if key in DEFAULT_INSTRUMENTS:
        return DEFAULT_INSTRUMENTS[key]
    # Support timeframe-suffixed symbols such as NQ1440, ES60, GC15M, CL1D
    m = re.match(r"^([A-Z]+?)\d+[A-Z]*$", key)
    if m and m.group(1) in DEFAULT_INSTRUMENTS:
        base = DEFAULT_INSTRUMENTS[m.group(1)]
        return InstrumentSpec(
            symbol=key,
            tick_size=base.tick_size,
            point_value=base.point_value,
            asset_class=base.asset_class,
        )
    return InstrumentSpec(symbol=key, tick_size=0.01, point_value=1.0, asset_class="Custom")


@dataclass
class StratGenSettings:
    """Global StratGen execution rules & 5-Pillar pass criteria."""

    # Global Execution Rules (enforced by default)
    slippage_ticks: float = 2.0
    round_trip_commission: float = 4.0
    exit_on_bar_close: bool = True

    # Account & Risk Defaults
    principal_account_size: float = 100_000.0
    contracts: int = 1
    stop_loss_pct: Optional[float] = 1.5
    profit_target_pct: Optional[float] = 3.0
    trailing_stop_pct: Optional[float] = None
    stop_loss_dollars: Optional[float] = None
    profit_target_dollars: Optional[float] = None
    max_hold_bars: Optional[int] = None

    # 5-Pillar Default Pass Gates
    min_ret_dd: float = 2.0
    max_dd_pct_of_principal: float = 10.0
    pillar2_years: float = 2.0
    pillar3_years: float = 7.0
    pillar4_mc_simulations: int = 1000
    pillar4_min_median_ret_dd: float = 2.0
    pillar5_holdout_months: int = 6

    # Active Selection
    active_symbol: str = "ES"
    active_timeframe: str = "Daily"
    active_entry_signals: list[str] = field(default_factory=lambda: ["ZSCORE"])
    active_exit_signals: list[str] = field(default_factory=list)

    def max_allowed_dd_dollars(self) -> float:
        return self.principal_account_size * (self.max_dd_pct_of_principal / 100.0)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["max_allowed_dd_dollars"] = self.max_allowed_dd_dollars()
        return d

    def update(self, **kwargs: Any) -> "StratGenSettings":
        for k, v in kwargs.items():
            if v is not None and hasattr(self, k):
                setattr(self, k, v)
        return self
