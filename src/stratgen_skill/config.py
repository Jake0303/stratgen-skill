"""Global execution defaults, instrument specs, and 5-Pillar pass thresholds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional

from stratgen_skill import __author__, __version__

__all__ = [
    "InstrumentSpec",
    "DEFAULT_INSTRUMENTS",
    "SECTOR_SYMBOL_GROUPS",
    "resolve_sector_symbols",
    "get_instrument_spec",
    "StratGenSettings",
]


@dataclass
class InstrumentSpec:
    """Contract specification defining tick granularity, point multiplier, and asset class."""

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
    "NG": InstrumentSpec("NG", tick_size=0.001, point_value=10000.0, asset_class="Futures"),
    "BZ": InstrumentSpec("BZ", tick_size=0.01, point_value=1000.0, asset_class="Futures"),
    "HO": InstrumentSpec("HO", tick_size=0.0001, point_value=42000.0, asset_class="Futures"),
    "RB": InstrumentSpec("RB", tick_size=0.0001, point_value=42000.0, asset_class="Futures"),
    "GC": InstrumentSpec("GC", tick_size=0.10, point_value=100.0, asset_class="Futures"),
    "SI": InstrumentSpec("SI", tick_size=0.005, point_value=5000.0, asset_class="Futures"),
    "ZB": InstrumentSpec("ZB", tick_size=0.03125, point_value=1000.0, asset_class="Futures"),
    "ZN": InstrumentSpec("ZN", tick_size=0.015625, point_value=1000.0, asset_class="Futures"),
    "SPY": InstrumentSpec("SPY", tick_size=0.01, point_value=100.0, asset_class="Equities"),
    "QQQ": InstrumentSpec("QQQ", tick_size=0.01, point_value=100.0, asset_class="Equities"),
    "BTCUSD": InstrumentSpec("BTCUSD", tick_size=1.0, point_value=1.0, asset_class="Crypto"),
}

SECTOR_SYMBOL_GROUPS: Dict[str, list[str]] = {
    "ENERGY": ["CL", "NG", "BZ", "HO", "RB"],
    "ENERGIES": ["CL", "NG", "BZ", "HO", "RB"],
    "METALS": ["GC", "SI"],
    "INDICES": ["ES", "NQ", "YM", "RTY"],
    "EQUITY_INDICES": ["ES", "NQ", "YM", "RTY"],
    "BONDS": ["ZB", "ZN"],
    "RATES": ["ZB", "ZN"],
}


def resolve_sector_symbols(symbol_or_sector: str) -> list[str]:
    """Expand a StratGenV3 sector name (e.g. 'Energy' -> ['CL','NG','BZ','HO','RB']) or return [symbol]."""
    key = (symbol_or_sector or "").strip().upper().replace(" ", "_")
    if key in SECTOR_SYMBOL_GROUPS:
        return list(SECTOR_SYMBOL_GROUPS[key])
    return [symbol_or_sector.strip().upper()]


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    """Look up the tick size and point value for a symbol, handling timeframe-suffixed tickers."""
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
    position_sizing_mode: str = "Fixed Size"  # "Fixed Size" | "Fixed Dollar Risk" | "Percent Equity Risk" | "Fixed Notional"
    fixed_dollar_risk: float = 1_000.0
    percent_equity_risk: float = 1.0
    fixed_notional: float = 10_000.0
    position_entry_mode: str = "Single Entry"  # "Single Entry" | "Pyramiding"
    max_pyramid_entries: int = 3
    pyramiding_exit_mode: str = "Exit All"
    stop_loss_pct: Optional[float] = 1.5
    profit_target_pct: Optional[float] = 3.0
    trailing_stop_pct: Optional[float] = None
    trailing_stop_dollars: Optional[float] = None
    stop_loss_dollars: Optional[float] = None
    profit_target_dollars: Optional[float] = None
    max_hold_bars: Optional[int] = None
    max_hold_bars_in_profit: Optional[int] = None
    monthly_profit_target_dollars: Optional[float] = None
    monthly_stop_loss_dollars: Optional[float] = None
    daily_profit_target_dollars: Optional[float] = None
    daily_stop_loss_dollars: Optional[float] = None
    weekly_profit_target_dollars: Optional[float] = None
    weekly_stop_loss_dollars: Optional[float] = None
    periodic_profit_target_pct: Optional[float] = None
    periodic_stop_loss_pct: Optional[float] = None
    periodic_risk_period: str = "Monthly"  # "Daily" | "Weekly" | "Monthly"

    # Intraday Session & Timezone Controls
    exit_on_session_close: bool = False
    session_close_time: str = "15:30"
    time_zone: str = "America/New_York"

    # 5-Pillar Default Pass Gates & Selectable Goal Metric
    goal_metric: str = "RetDD"  # RetDD | Sharpe | Sortino | NetProfitDollar | NetProfitPercent | Cagr | WinRate | ProfitFactor | DrawdownDollar | DrawdownPercent | Expectancy
    goal_value: Optional[float] = None
    min_ret_dd: float = 2.0
    max_dd_pct_of_principal: float = 10.0
    max_dd_dollars: Optional[float] = None
    num_entry_rules: int = 2
    num_exit_rules: int = 1
    optimization_ceiling_limit: int = 1000
    min_trades: int = 5
    oos_percent: int = 50
    wf_in_sample_days: int = 365
    wf_out_sample_days: int = 365
    wf_start_date: Optional[str] = None
    wf_end_date: Optional[str] = None
    incubation_period_months: int = 9
    ninja_strategies_path: Optional[str] = None
    debug_mode: bool = False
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
        """Compute the maximum allowable drawdown in dollars from explicit or percentage caps."""
        if self.max_dd_dollars is not None and self.max_dd_dollars > 0:
            return float(self.max_dd_dollars)
        return self.principal_account_size * (self.max_dd_pct_of_principal / 100.0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize settings to a dictionary including the derived drawdown dollar limit."""
        d = asdict(self)
        d["max_allowed_dd_dollars"] = self.max_allowed_dd_dollars()
        return d

    def update(self, **kwargs: Any) -> "StratGenSettings":
        """Apply non-None keyword overrides to known settings fields in place and return self."""
        for k, v in kwargs.items():
            if v is not None and hasattr(self, k):
                setattr(self, k, v)
        return self
