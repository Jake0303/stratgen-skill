"""Global execution defaults, instrument specs, and 5-Pillar pass thresholds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional

from stratgen_skill import __author__, __version__

__all__ = [
    "InstrumentSpec",
    "DEFAULT_INSTRUMENTS",
    "CUSTOM_INSTRUMENTS",
    "SECTOR_SYMBOL_GROUPS",
    "normalize_asset_class",
    "register_instrument_spec",
    "clear_custom_instruments",
    "resolve_sector_symbols",
    "get_instrument_spec",
    "StratGenSettings",
]


@dataclass
class InstrumentSpec:
    """Contract specification defining tick granularity, point multiplier, initial margin, and asset class."""

    symbol: str
    tick_size: float
    point_value: float
    asset_class: str = "Futures"
    initial_margin: float = 0.0


def normalize_asset_class(value: Optional[str]) -> str:
    """Normalize StratGen Desktop security types ('Future', 'Stock', 'Crypto') to canonical asset_class."""
    raw = (value or "").strip().lower()
    if raw in ("future", "futures", "fut"):
        return "Futures"
    if raw in ("stock", "stocks", "equity", "equities", "etf"):
        return "Equities"
    if raw in ("crypto", "cryptocurrency"):
        return "Crypto"
    if raw in ("forex", "fx"):
        return "Forex"
    return (value or "Custom").strip() or "Custom"


DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    # --- Equity Index Futures ---
    "ES": InstrumentSpec("ES", tick_size=0.25, point_value=50.0, asset_class="Futures", initial_margin=16793.0),
    "MES": InstrumentSpec("MES", tick_size=0.25, point_value=5.0, asset_class="Futures", initial_margin=1680.0),
    "NQ": InstrumentSpec("NQ", tick_size=0.25, point_value=20.0, asset_class="Futures", initial_margin=24957.0),
    "MNQ": InstrumentSpec("MNQ", tick_size=0.25, point_value=2.0, asset_class="Futures", initial_margin=2496.0),
    "YM": InstrumentSpec("YM", tick_size=1.0, point_value=5.0, asset_class="Futures", initial_margin=11783.0),
    "MYM": InstrumentSpec("MYM", tick_size=1.0, point_value=0.5, asset_class="Futures", initial_margin=1178.0),
    "RTY": InstrumentSpec("RTY", tick_size=0.10, point_value=50.0, asset_class="Futures", initial_margin=8888.0),
    "M2K": InstrumentSpec("M2K", tick_size=0.10, point_value=5.0, asset_class="Futures", initial_margin=889.0),
    "EMD": InstrumentSpec("EMD", tick_size=0.10, point_value=100.0, asset_class="Futures", initial_margin=5000.0),
    "FDAX": InstrumentSpec("FDAX", tick_size=0.50, point_value=25.0, asset_class="Futures", initial_margin=2000.0),
    "FDXS": InstrumentSpec("FDXS", tick_size=1.0, point_value=5.0, asset_class="Futures", initial_margin=2000.0),
    "FSXE": InstrumentSpec("FSXE", tick_size=1.0, point_value=10.0, asset_class="Futures", initial_margin=2000.0),
    "NKD": InstrumentSpec("NKD", tick_size=5.0, point_value=5.0, asset_class="Futures", initial_margin=7000.0),
    "VX": InstrumentSpec("VX", tick_size=0.05, point_value=1000.0, asset_class="Futures", initial_margin=6500.0),
    "SPK": InstrumentSpec("SPK", tick_size=0.01, point_value=20.0, asset_class="Futures", initial_margin=2000.0),
    # --- Energy Futures ---
    "CL": InstrumentSpec("CL", tick_size=0.01, point_value=1000.0, asset_class="Futures", initial_margin=5500.0),
    "MCL": InstrumentSpec("MCL", tick_size=0.01, point_value=100.0, asset_class="Futures", initial_margin=550.0),
    "NG": InstrumentSpec("NG", tick_size=0.001, point_value=10000.0, asset_class="Futures", initial_margin=4400.0),
    "QG": InstrumentSpec("QG", tick_size=0.001, point_value=2500.0, asset_class="Futures", initial_margin=1100.0),
    "MNG": InstrumentSpec("MNG", tick_size=0.001, point_value=1000.0, asset_class="Futures", initial_margin=440.0),
    "BZ": InstrumentSpec("BZ", tick_size=0.01, point_value=1000.0, asset_class="Futures", initial_margin=7370.0),
    "HO": InstrumentSpec("HO", tick_size=0.0001, point_value=42000.0, asset_class="Futures", initial_margin=5500.0),
    "RB": InstrumentSpec("RB", tick_size=0.0001, point_value=42000.0, asset_class="Futures", initial_margin=5500.0),
    # --- Metals Futures ---
    "GC": InstrumentSpec("GC", tick_size=0.10, point_value=100.0, asset_class="Futures", initial_margin=6750.0),
    "MGC": InstrumentSpec("MGC", tick_size=0.10, point_value=10.0, asset_class="Futures", initial_margin=675.0),
    "SI": InstrumentSpec("SI", tick_size=0.005, point_value=5000.0, asset_class="Futures", initial_margin=9900.0),
    "SIL": InstrumentSpec("SIL", tick_size=0.005, point_value=1000.0, asset_class="Futures", initial_margin=1980.0),
    "HG": InstrumentSpec("HG", tick_size=0.0005, point_value=25000.0, asset_class="Futures", initial_margin=5000.0),
    "MHG": InstrumentSpec("MHG", tick_size=0.0005, point_value=2500.0, asset_class="Futures", initial_margin=500.0),
    "PL": InstrumentSpec("PL", tick_size=0.10, point_value=50.0, asset_class="Futures", initial_margin=3000.0),
    "PA": InstrumentSpec("PA", tick_size=0.50, point_value=100.0, asset_class="Futures", initial_margin=6000.0),
    # --- FX / Currency Futures & Micro FX ---
    "6A": InstrumentSpec("6A", tick_size=0.00005, point_value=100000.0, asset_class="Futures", initial_margin=2000.0),
    "6B": InstrumentSpec("6B", tick_size=0.0001, point_value=125000.0, asset_class="Futures", initial_margin=2200.0),
    "6C": InstrumentSpec("6C", tick_size=0.00005, point_value=100000.0, asset_class="Futures", initial_margin=1500.0),
    "6E": InstrumentSpec("6E", tick_size=0.00005, point_value=125000.0, asset_class="Futures", initial_margin=2860.0),
    "6J": InstrumentSpec("6J", tick_size=0.0000005, point_value=12500000.0, asset_class="Futures", initial_margin=3000.0),
    "6N": InstrumentSpec("6N", tick_size=0.00005, point_value=100000.0, asset_class="Futures", initial_margin=1800.0),
    "6S": InstrumentSpec("6S", tick_size=0.00005, point_value=125000.0, asset_class="Futures", initial_margin=3500.0),
    "E7": InstrumentSpec("E7", tick_size=0.0001, point_value=62500.0, asset_class="Futures", initial_margin=1430.0),
    "J7": InstrumentSpec("J7", tick_size=0.000001, point_value=6250000.0, asset_class="Futures", initial_margin=1500.0),
    "M6A": InstrumentSpec("M6A", tick_size=0.0001, point_value=10000.0, asset_class="Futures", initial_margin=200.0),
    "M6B": InstrumentSpec("M6B", tick_size=0.0001, point_value=6250.0, asset_class="Futures", initial_margin=220.0),
    "M6E": InstrumentSpec("M6E", tick_size=0.0001, point_value=12500.0, asset_class="Futures", initial_margin=286.0),
    "MICD": InstrumentSpec("MICD", tick_size=0.0001, point_value=10000.0, asset_class="Futures", initial_margin=150.0),
    "MISF": InstrumentSpec("MISF", tick_size=0.0001, point_value=12500.0, asset_class="Futures", initial_margin=350.0),
    "MSF": InstrumentSpec("MSF", tick_size=0.0001, point_value=12500.0, asset_class="Futures", initial_margin=350.0),
    "MMC": InstrumentSpec("MMC", tick_size=0.000001, point_value=1250000.0, asset_class="Futures", initial_margin=300.0),
    # --- Interest Rates, Bonds & Micro Yields ---
    "ZB": InstrumentSpec("ZB", tick_size=0.03125, point_value=1000.0, asset_class="Futures", initial_margin=1980.0),
    "UB": InstrumentSpec("UB", tick_size=0.03125, point_value=1000.0, asset_class="Futures", initial_margin=3500.0),
    "ZN": InstrumentSpec("ZN", tick_size=0.015625, point_value=1000.0, asset_class="Futures", initial_margin=1485.0),
    "TN": InstrumentSpec("TN", tick_size=0.015625, point_value=1000.0, asset_class="Futures", initial_margin=1800.0),
    "ZF": InstrumentSpec("ZF", tick_size=0.0078125, point_value=1000.0, asset_class="Futures", initial_margin=1400.0),
    "ZT": InstrumentSpec("ZT", tick_size=0.00390625, point_value=2000.0, asset_class="Futures", initial_margin=1265.0),
    "2YR": InstrumentSpec("2YR", tick_size=0.001, point_value=10.0, asset_class="Futures", initial_margin=500.0),
    "5YR": InstrumentSpec("5YR", tick_size=0.001, point_value=10.0, asset_class="Futures", initial_margin=500.0),
    "10YR": InstrumentSpec("10YR", tick_size=0.001, point_value=10.0, asset_class="Futures", initial_margin=500.0),
    "30YR": InstrumentSpec("30YR", tick_size=0.001, point_value=10.0, asset_class="Futures", initial_margin=500.0),
    # --- Grains & Oilseeds ---
    "ZC": InstrumentSpec("ZC", tick_size=0.25, point_value=50.0, asset_class="Futures", initial_margin=1500.0),
    "ZW": InstrumentSpec("ZW", tick_size=0.25, point_value=50.0, asset_class="Futures", initial_margin=1925.0),
    "ZS": InstrumentSpec("ZS", tick_size=0.25, point_value=50.0, asset_class="Futures", initial_margin=2200.0),
    "ZM": InstrumentSpec("ZM", tick_size=0.10, point_value=100.0, asset_class="Futures", initial_margin=2000.0),
    "ZL": InstrumentSpec("ZL", tick_size=0.01, point_value=600.0, asset_class="Futures", initial_margin=2000.0),
    "ZR": InstrumentSpec("ZR", tick_size=0.25, point_value=2000.0, asset_class="Futures", initial_margin=1.0),
    "ZO": InstrumentSpec("ZO", tick_size=0.25, point_value=50.0, asset_class="Futures", initial_margin=1.0),
    # --- Livestock & Dairy ---
    "LE": InstrumentSpec("LE", tick_size=0.025, point_value=400.0, asset_class="Futures", initial_margin=2000.0),
    "GF": InstrumentSpec("GF", tick_size=0.025, point_value=500.0, asset_class="Futures", initial_margin=3000.0),
    "HE": InstrumentSpec("HE", tick_size=0.025, point_value=400.0, asset_class="Futures", initial_margin=2000.0),
    "DC": InstrumentSpec("DC", tick_size=0.01, point_value=2000.0, asset_class="Futures", initial_margin=1000.0),
    # --- Softs & Lumber ---
    "CC": InstrumentSpec("CC", tick_size=1.0, point_value=10.0, asset_class="Futures", initial_margin=2000.0),
    "KC": InstrumentSpec("KC", tick_size=0.05, point_value=375.0, asset_class="Futures", initial_margin=3000.0),
    "CT": InstrumentSpec("CT", tick_size=0.01, point_value=500.0, asset_class="Futures", initial_margin=2500.0),
    "SB": InstrumentSpec("SB", tick_size=0.01, point_value=1120.0, asset_class="Futures", initial_margin=2000.0),
    "OJ": InstrumentSpec("OJ", tick_size=0.05, point_value=150.0, asset_class="Futures", initial_margin=2000.0),
    "LB": InstrumentSpec("LB", tick_size=0.50, point_value=110.0, asset_class="Futures", initial_margin=2000.0),
    # --- Crypto Futures & Spot Crypto ---
    "BTC": InstrumentSpec("BTC", tick_size=5.0, point_value=5.0, asset_class="Futures", initial_margin=50000.0),
    "MBT": InstrumentSpec("MBT", tick_size=5.0, point_value=0.1, asset_class="Futures", initial_margin=5000.0),
    "ETH": InstrumentSpec("ETH", tick_size=0.50, point_value=50.0, asset_class="Futures", initial_margin=10000.0),
    "MET": InstrumentSpec("MET", tick_size=0.50, point_value=0.5, asset_class="Futures", initial_margin=1000.0),
    "BTCUSD": InstrumentSpec("BTCUSD", tick_size=1.0, point_value=1.0, asset_class="Crypto", initial_margin=1.0),
    "ETHUSD": InstrumentSpec("ETHUSD", tick_size=0.01, point_value=1.0, asset_class="Crypto", initial_margin=1.0),
    "SOLUSD": InstrumentSpec("SOLUSD", tick_size=0.01, point_value=1.0, asset_class="Crypto", initial_margin=1.0),
    # --- Other Futures & Market Breadth ---
    "MSC": InstrumentSpec("MSC", tick_size=0.01, point_value=1000.0, asset_class="Futures", initial_margin=1000.0),
    "TRIN": InstrumentSpec("TRIN", tick_size=0.01, point_value=1.0, asset_class="Futures", initial_margin=1.0),
    "TRIN1M": InstrumentSpec("TRIN1M", tick_size=0.01, point_value=1.0, asset_class="Futures", initial_margin=1.0),
    # --- Equities & ETFs ---
    "SPY": InstrumentSpec("SPY", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "QQQ": InstrumentSpec("QQQ", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "AAPL": InstrumentSpec("AAPL", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "AMZN": InstrumentSpec("AMZN", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "GOOGL": InstrumentSpec("GOOGL", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "META": InstrumentSpec("META", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "MSFT": InstrumentSpec("MSFT", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "NVDA": InstrumentSpec("NVDA", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
    "TSLA": InstrumentSpec("TSLA", tick_size=0.01, point_value=1.0, asset_class="Equities", initial_margin=1.0),
}

# Runtime user-configured instrument overrides (populated via update_stratgen_settings or import_csv_data)
CUSTOM_INSTRUMENTS: Dict[str, InstrumentSpec] = {}

SECTOR_SYMBOL_GROUPS: Dict[str, list[str]] = {
    "ENERGY": ["CL", "NG", "BZ", "HO", "RB"],
    "ENERGIES": ["CL", "NG", "BZ", "HO", "RB"],
    "METALS": ["GC", "SI", "HG", "PL", "PA"],
    "INDICES": ["ES", "NQ", "YM", "RTY"],
    "EQUITY_INDICES": ["ES", "NQ", "YM", "RTY"],
    "EUROPEAN_INDICES": ["FDAX", "FDXS", "FSXE"],
    "BONDS": ["ZB", "ZN", "ZF", "ZT", "UB", "TN"],
    "RATES": ["ZB", "ZN", "ZF", "ZT", "UB", "TN"],
    "YIELDS": ["2YR", "5YR", "10YR", "30YR"],
    "CURRENCIES": ["6E", "6B", "6J", "6A", "6C", "6S"],
    "FX": ["6E", "6B", "6J", "6A", "6C", "6S"],
    "GRAINS": ["ZC", "ZW", "ZS", "ZM", "ZL", "ZR", "ZO"],
    "SOFTS": ["CC", "KC", "CT", "SB", "OJ", "LB"],
    "LIVESTOCK": ["LE", "GF", "HE"],
    "MEATS": ["LE", "GF", "HE"],
    "AGRICULTURE": ["ZC", "ZW", "ZS", "ZM", "ZL", "ZR", "ZO", "LE", "GF", "HE", "CC", "KC", "CT", "SB", "OJ"],
    "AGS": ["ZC", "ZW", "ZS", "ZM", "ZL", "ZR", "ZO", "LE", "GF", "HE", "CC", "KC", "CT", "SB", "OJ"],
    "CRYPTO": ["BTC", "ETH", "BTCUSD", "ETHUSD", "SOLUSD"],
    "MICROS": ["MES", "MNQ", "MYM", "M2K", "MCL", "MGC", "MHG", "M6E", "M6B", "M6A", "MBT", "MET"],
}


def register_instrument_spec(
    symbol: str,
    point_value: Optional[float] = None,
    tick_size: Optional[float] = None,
    initial_margin: Optional[float] = None,
    asset_class: Optional[str] = None,
) -> InstrumentSpec:
    """Register or update a custom instrument specification override (takes precedence over defaults)."""
    key = symbol.strip().upper()
    existing = get_instrument_spec(key)
    spec = InstrumentSpec(
        symbol=key,
        tick_size=float(tick_size) if tick_size is not None else existing.tick_size,
        point_value=float(point_value) if point_value is not None else existing.point_value,
        asset_class=normalize_asset_class(asset_class) if asset_class is not None else existing.asset_class,
        initial_margin=float(initial_margin) if initial_margin is not None else existing.initial_margin,
    )
    CUSTOM_INSTRUMENTS[key] = spec
    return spec


def clear_custom_instruments() -> None:
    """Clear all runtime custom instrument overrides."""
    CUSTOM_INSTRUMENTS.clear()


def resolve_sector_symbols(symbol_or_sector: str) -> list[str]:
    """Expand a StratGenV3 sector name (e.g. 'Energy' -> ['CL','NG','BZ','HO','RB']) or return [symbol]."""
    key = (symbol_or_sector or "").strip().upper().replace(" ", "_")
    if key in SECTOR_SYMBOL_GROUPS:
        return list(SECTOR_SYMBOL_GROUPS[key])
    return [symbol_or_sector.strip().upper()]


def _lookup_instrument_root(key: str) -> Optional[InstrumentSpec]:
    """Look up a normalized symbol key in custom overrides first, then default instruments."""
    if key in CUSTOM_INSTRUMENTS:
        return CUSTOM_INSTRUMENTS[key]
    if key in DEFAULT_INSTRUMENTS:
        return DEFAULT_INSTRUMENTS[key]
    return None


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    """Look up tick size, point value, initial margin, and asset class, handling alphanumeric timeframe-suffixed tickers."""
    key = symbol.strip().upper()
    clean = re.sub(r"_SRV$", "", key)

    # 1. Exact match (handles 6B, 2YR, 10YR, M2K, TRIN1M, custom overrides, etc.)
    direct = _lookup_instrument_root(key) or _lookup_instrument_root(clean)
    if direct is not None:
        return InstrumentSpec(
            symbol=key,
            tick_size=direct.tick_size,
            point_value=direct.point_value,
            asset_class=direct.asset_class,
            initial_margin=direct.initial_margin,
        )

    # 2. Alphanumeric root + timeframe suffix (e.g., NQ1440, ES60M, 6B1440, 2YR1, 10YR720, M2K1440, TRIN1M1440)
    m = re.match(r"^([A-Z0-9]+?)(?:_|\s)?(\d+(?:M|MIN|H|HR|D|W|S)?)$", clean)
    if m:
        root = m.group(1)
        base = _lookup_instrument_root(root)
        if base is not None:
            return InstrumentSpec(
                symbol=key,
                tick_size=base.tick_size,
                point_value=base.point_value,
                asset_class=base.asset_class,
                initial_margin=base.initial_margin,
            )

    # 3. Longest-prefix match against known roots when followed purely by a timeframe suffix
    all_roots = sorted(set(CUSTOM_INSTRUMENTS.keys()) | set(DEFAULT_INSTRUMENTS.keys()), key=len, reverse=True)
    for root in all_roots:
        if clean.startswith(root):
            suffix = clean[len(root):]
            if re.fullmatch(r"_?\d+(?:M|MIN|H|HR|D|W|S)?", suffix):
                base = _lookup_instrument_root(root)
                if base is not None:
                    return InstrumentSpec(
                        symbol=key,
                        tick_size=base.tick_size,
                        point_value=base.point_value,
                        asset_class=base.asset_class,
                        initial_margin=base.initial_margin,
                    )

    return InstrumentSpec(symbol=key, tick_size=0.01, point_value=1.0, asset_class="Custom", initial_margin=0.0)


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
    wf_execution_mode: str = "Isolated"  # "Isolated" | "Continuous"
    backtest_diverse_entries_only: bool = True
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    incubation_period_months: int = 9
    ninja_strategies_path: Optional[str] = None
    debug_mode: bool = False
    pillar2_years: float = 2.0
    pillar3_years: float = 7.0
    pillar4_mc_simulations: int = 1000
    pillar4_min_median_ret_dd: float = 2.0
    pillar5_holdout_months: int = 6

    # Active Selection & Custom Instrument Specs
    active_symbol: str = "ES"
    active_timeframe: str = "Daily"
    selected_side: str = "Both"  # "Both" | "Long" | "Short"
    strategy_name: Optional[str] = None
    active_entry_signals: list[str] = field(default_factory=lambda: ["ZSCORE"])
    active_exit_signals: list[str] = field(default_factory=list)
    custom_instruments: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def max_allowed_dd_dollars(self) -> float:
        """Compute the maximum allowable drawdown in dollars from explicit or percentage caps."""
        if self.max_dd_dollars is not None and self.max_dd_dollars > 0:
            return float(self.max_dd_dollars)
        return self.principal_account_size * (self.max_dd_pct_of_principal / 100.0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize settings to a dictionary including the derived drawdown dollar limit and active instrument spec."""
        d = asdict(self)
        d["max_allowed_dd_dollars"] = self.max_allowed_dd_dollars()
        d["active_instrument_spec"] = asdict(get_instrument_spec(self.active_symbol))
        d["known_instrument_count"] = len(DEFAULT_INSTRUMENTS)
        return d

    def update(self, **kwargs: Any) -> "StratGenSettings":
        """Apply non-None keyword overrides to known settings fields and instrument specs in place and return self."""
        aliases = {
            "selected_symbol": "active_symbol",
            "symbol": "active_symbol",
            "timeframe": "active_timeframe",
            "starting_cash": "principal_account_size",
            "slippage": "slippage_ticks",
            "commissions": "round_trip_commission",
            "side": "selected_side",
            "ret_dd_goal": "min_ret_dd",
            "selected_goal_metric": "goal_metric",
        }
        normalized: Dict[str, Any] = {}
        for k, v in kwargs.items():
            if v is None:
                continue
            target_key = aliases.get(k, k)
            normalized[target_key] = v

        # Handle batch custom_instruments / instrument_specs map
        inst_map = normalized.pop("instrument_specs", None)
        if inst_map is None:
            inst_map = normalized.pop("custom_instruments", None)
        if isinstance(inst_map, dict):
            for sym_key, cfg in inst_map.items():
                if not isinstance(cfg, dict):
                    continue
                spec = register_instrument_spec(
                    symbol=sym_key,
                    point_value=cfg.get("point_value", cfg.get("PointValue")),
                    tick_size=cfg.get("tick_size", cfg.get("TickSize")),
                    initial_margin=cfg.get("initial_margin", cfg.get("init_margin", cfg.get("InitMargin"))),
                    asset_class=cfg.get("asset_class", cfg.get("security_type", cfg.get("SelectedSecurityType"))),
                )
                self.custom_instruments[spec.symbol] = asdict(spec)

        # Apply standard settings fields first so active_symbol is up to date for inline spec overrides
        inline_spec_keys = ("point_value", "tick_size", "initial_margin", "init_margin", "asset_class", "security_type")
        inline_spec = {k: normalized.pop(k) for k in inline_spec_keys if k in normalized}

        for k, v in normalized.items():
            if hasattr(self, k):
                setattr(self, k, v)

        # Handle inline single-instrument override (applies to target symbol or active_symbol)
        if inline_spec:
            target_sym = str(kwargs.get("instrument_symbol") or kwargs.get("symbol") or self.active_symbol)
            spec = register_instrument_spec(
                symbol=target_sym,
                point_value=inline_spec.get("point_value"),
                tick_size=inline_spec.get("tick_size"),
                initial_margin=inline_spec.get("initial_margin", inline_spec.get("init_margin")),
                asset_class=inline_spec.get("asset_class", inline_spec.get("security_type")),
            )
            self.custom_instruments[spec.symbol] = asdict(spec)

        return self
