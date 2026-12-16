"""Fast bar-close backtester enforcing StratGen Global Defaults and Pillar 2 pass gates."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.indicators import evaluate_rule

__all__ = [
    "TradeRecord",
    "extract_goal_metric_value",
    "is_lower_better_goal_metric",
    "compute_open_trade_max_drawdown",
    "compute_performance_metrics",
    "prepare_backtest_context",
    "run_bar_close_backtest",
]


_EXIT_REASONS = (
    "",
    "StopLoss_BarClose",
    "StopLossDollars_BarClose",
    "ProfitTarget_BarClose",
    "ProfitTargetDollars_BarClose",
    "TrailingStop_BarClose",
    "MaxHoldBars_BarClose",
    "MaxHoldBarsProfit_BarClose",
    "SignalExit_BarClose",
    "SessionClose_BarClose",
    "EndOfData_BarClose",
    "MonthlyProfitTarget_BarClose",
    "MonthlyStopLoss_BarClose",
    "TrailingStopDollars_BarClose",
    "DailyProfitTarget_BarClose",
    "DailyStopLoss_BarClose",
    "WeeklyProfitTarget_BarClose",
    "WeeklyStopLoss_BarClose",
)


if _HAS_NUMBA:
    @_njit(cache=True)
    def _simulate_bar_close_nb(
        opens: np.ndarray,
        closes: np.ndarray,
        bar_hhmm: np.ndarray,
        bar_day_keys: np.ndarray,
        bar_period_keys: np.ndarray,
        long_entries: np.ndarray,
        short_entries: np.ndarray,
        long_exits: np.ndarray,
        short_exits: np.ndarray,
        use_session_close: bool,
        close_hhmm: int,
        slip_price_delta: float,
        point_val: float,
        qty: int,
        slip_cost_const: float,
        commission_const: float,
        sl_pct: float,
        pt_pct: float,
        sl_usd: float,
        pt_usd: float,
        trail_pct: float,
        trail_usd: float,
        max_hold: int,
        max_hold_profit: int,
        periodic_pt: float,
        periodic_sl: float,
        periodic_mode: int,
        max_trades: int,
        min_entry_idx: int,
    ):
        n = len(opens)
        out_entry_idx = np.empty(max_trades, dtype=np.int64)
        out_exit_idx = np.empty(max_trades, dtype=np.int64)
        out_side = np.empty(max_trades, dtype=np.int8)
        out_entry_px = np.empty(max_trades, dtype=np.float64)
        out_exit_px = np.empty(max_trades, dtype=np.float64)
        out_gross = np.empty(max_trades, dtype=np.float64)
        out_net = np.empty(max_trades, dtype=np.float64)
        out_reason = np.empty(max_trades, dtype=np.int8)
        out_bars_held = np.empty(max_trades, dtype=np.int64)
        t_cnt = 0

        pos = 0
        entry_idx = 0
        raw_entry_price = 0.0
        entry_price = 0.0
        peak_fav_price = 0.0
        pending_entry = 0
        pending_exit_code = 0

        has_periodic = (periodic_pt > 0.0) or (periodic_sl > 0.0)
        cur_period_key = bar_period_keys[0]
        period_realized_pnl = 0.0
        period_locked = False
        pv_qty = point_val * qty
        pt_reason_code = 14 if periodic_mode == 1 else (16 if periodic_mode == 2 else 11)
        sl_reason_code = 15 if periodic_mode == 1 else (17 if periodic_mode == 2 else 12)

        for i in range(1, n):
            o = opens[i]
            c = closes[i]

            if has_periodic:
                p_key = bar_period_keys[i]
                if p_key != cur_period_key:
                    cur_period_key = p_key
                    period_realized_pnl = 0.0
                    period_locked = False

            # 1. Execute orders submitted at prior bar close on current bar Open
            if pending_exit_code != 0 and pos != 0:
                exit_fill = o - slip_price_delta if pos == 1 else o + slip_price_delta
                raw_points = (o - raw_entry_price) if pos == 1 else (raw_entry_price - o)
                gross_pnl = raw_points * pv_qty
                net_pnl = gross_pnl - slip_cost_const - commission_const
                if has_periodic:
                    period_realized_pnl += net_pnl
                    if periodic_pt > 0.0 and period_realized_pnl >= periodic_pt:
                        period_locked = True
                    if periodic_sl > 0.0 and period_realized_pnl <= -periodic_sl:
                        period_locked = True
                if t_cnt < max_trades and entry_idx >= min_entry_idx:
                    out_entry_idx[t_cnt] = entry_idx
                    out_exit_idx[t_cnt] = i
                    out_side[t_cnt] = pos
                    out_entry_px[t_cnt] = entry_price
                    out_exit_px[t_cnt] = exit_fill
                    out_gross[t_cnt] = gross_pnl
                    out_net[t_cnt] = net_pnl
                    out_reason[t_cnt] = pending_exit_code
                    bh = i - entry_idx
                    out_bars_held[t_cnt] = bh if bh > 1 else 1
                    t_cnt += 1
                pos = 0
                pending_exit_code = 0

            if pending_entry != 0 and pos == 0:
                if use_session_close and bar_hhmm[i] >= close_hhmm:
                    pending_entry = 0
                elif period_locked:
                    pending_entry = 0
                else:
                    pos = pending_entry
                    entry_idx = i
                    raw_entry_price = o
                    entry_price = (o + slip_price_delta) if pos == 1 else (o - slip_price_delta)
                    peak_fav_price = entry_price
                    pending_entry = 0

            # 2. Evaluate exits strictly ON BAR CLOSE
            if pos != 0:
                if use_session_close and (
                    bar_hhmm[i] >= close_hhmm or (i < n - 1 and bar_day_keys[i + 1] != bar_day_keys[i])
                ):
                    exit_fill = c - slip_price_delta if pos == 1 else c + slip_price_delta
                    raw_points = (c - raw_entry_price) if pos == 1 else (raw_entry_price - c)
                    gross_pnl = raw_points * pv_qty
                    net_pnl = gross_pnl - slip_cost_const - commission_const
                    if has_periodic:
                        period_realized_pnl += net_pnl
                        if periodic_pt > 0.0 and period_realized_pnl >= periodic_pt:
                            period_locked = True
                        if periodic_sl > 0.0 and period_realized_pnl <= -periodic_sl:
                            period_locked = True
                    if t_cnt < max_trades:
                        out_entry_idx[t_cnt] = entry_idx
                        out_exit_idx[t_cnt] = i
                        out_side[t_cnt] = pos
                        out_entry_px[t_cnt] = entry_price
                        out_exit_px[t_cnt] = exit_fill
                        out_gross[t_cnt] = gross_pnl
                        out_net[t_cnt] = net_pnl
                        out_reason[t_cnt] = 9
                        bh = i - entry_idx
                        out_bars_held[t_cnt] = bh if bh > 1 else 1
                        t_cnt += 1
                    pos = 0
                    continue

                bars_held = (i - entry_idx) + 1
                exit_code = 0

                if pos == 1:
                    if c > peak_fav_price:
                        peak_fav_price = c
                    unrealized_pct = ((c - entry_price) / entry_price) * 100.0
                    unrealized_dollars = (c - entry_price) * pv_qty
                    trail_dd_pct = ((peak_fav_price - c) / peak_fav_price) * 100.0 if peak_fav_price > 0.0 else 0.0
                    trail_dd_dollars = (peak_fav_price - c) * pv_qty
                else:
                    if c < peak_fav_price:
                        peak_fav_price = c
                    unrealized_pct = ((entry_price - c) / entry_price) * 100.0
                    unrealized_dollars = (entry_price - c) * pv_qty
                    trail_dd_pct = ((c - peak_fav_price) / peak_fav_price) * 100.0 if peak_fav_price > 0.0 else 0.0
                    trail_dd_dollars = (c - peak_fav_price) * pv_qty

                if has_periodic and periodic_pt > 0.0 and (period_realized_pnl + unrealized_dollars) >= periodic_pt:
                    exit_code = pt_reason_code
                    period_locked = True
                elif has_periodic and periodic_sl > 0.0 and (period_realized_pnl + unrealized_dollars) <= -periodic_sl:
                    exit_code = sl_reason_code
                    period_locked = True
                elif sl_pct > 0.0 and unrealized_pct <= -sl_pct:
                    exit_code = 1
                elif sl_usd > 0.0 and unrealized_dollars <= -sl_usd:
                    exit_code = 2
                elif pt_pct > 0.0 and unrealized_pct >= pt_pct:
                    exit_code = 3
                elif pt_usd > 0.0 and unrealized_dollars >= pt_usd:
                    exit_code = 4
                elif trail_pct > 0.0 and trail_dd_pct >= trail_pct:
                    exit_code = 5
                elif trail_usd > 0.0 and trail_dd_dollars >= trail_usd:
                    exit_code = 13
                elif max_hold > 0 and bars_held >= max_hold:
                    exit_code = 6
                elif max_hold_profit > 0 and bars_held >= max_hold_profit and unrealized_dollars > 0.0:
                    exit_code = 7
                elif pos == 1 and long_exits[i]:
                    exit_code = 8
                elif pos == -1 and short_exits[i]:
                    exit_code = 8

                if exit_code != 0:
                    if i < n - 1:
                        pending_exit_code = exit_code
                    else:
                        exit_fill = c - slip_price_delta if pos == 1 else c + slip_price_delta
                        raw_points = (c - raw_entry_price) if pos == 1 else (raw_entry_price - c)
                        gross_pnl = raw_points * pv_qty
                        net_pnl = gross_pnl - slip_cost_const - commission_const
                        if t_cnt < max_trades:
                            out_entry_idx[t_cnt] = entry_idx
                            out_exit_idx[t_cnt] = i
                            out_side[t_cnt] = pos
                            out_entry_px[t_cnt] = entry_price
                            out_exit_px[t_cnt] = exit_fill
                            out_gross[t_cnt] = gross_pnl
                            out_net[t_cnt] = net_pnl
                            out_reason[t_cnt] = exit_code
                            bh = i - entry_idx
                            out_bars_held[t_cnt] = bh if bh > 1 else 1
                            t_cnt += 1
                        pos = 0
                    continue

                if i == n - 1:
                    exit_fill = c - slip_price_delta if pos == 1 else c + slip_price_delta
                    raw_points = (c - raw_entry_price) if pos == 1 else (raw_entry_price - c)
                    gross_pnl = raw_points * pv_qty
                    net_pnl = gross_pnl - slip_cost_const - commission_const
                    if t_cnt < max_trades:
                        out_entry_idx[t_cnt] = entry_idx
                        out_exit_idx[t_cnt] = i
                        out_side[t_cnt] = pos
                        out_entry_px[t_cnt] = entry_price
                        out_exit_px[t_cnt] = exit_fill
                        out_gross[t_cnt] = gross_pnl
                        out_net[t_cnt] = net_pnl
                        out_reason[t_cnt] = 10
                        bh = i - entry_idx
                        out_bars_held[t_cnt] = bh if bh > 1 else 1
                        t_cnt += 1
                    pos = 0
                    continue
                continue

            # Flat: evaluate entries on bar close
            if i < n - 1 and not period_locked:
                if use_session_close and (bar_hhmm[i] >= close_hhmm or bar_day_keys[i + 1] != bar_day_keys[i]):
                    continue
                if long_entries[i]:
                    pending_entry = 1
                elif short_entries[i]:
                    pending_entry = -1

        return (
            out_entry_idx[:t_cnt],
            out_exit_idx[:t_cnt],
            out_side[:t_cnt],
            out_entry_px[:t_cnt],
            out_exit_px[:t_cnt],
            out_gross[:t_cnt],
            out_net[:t_cnt],
            out_reason[:t_cnt],
            out_bars_held[:t_cnt],
        )


@dataclass
class TradeRecord:
    """Immutable-style record of a single closed round-trip trade with full cost attribution."""

    symbol: str
    side: str  # "Long" | "Short"
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    qty: int
    gross_pnl: float
    slippage_cost: float
    commission: float
    net_pnl: float
    exit_reason: str
    bars_held: int
    is_oos: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the trade record to a JSON-compatible dictionary."""
        return asdict(self)


def extract_goal_metric_value(metrics: Dict[str, Any], goal_metric: str = "RetDD") -> float:
    """Extract numeric metric value for any StratGenV3 Desktop GoalMetric selection."""
    m = (goal_metric or "RetDD").strip().lower().replace("_", "")
    principal = float(metrics.get("principal_account_size", 100_000.0) or 100_000.0)
    net_p = float(metrics.get("net_profit", 0.0) or 0.0)
    mapping = {
        "retdd": float(metrics.get("ret_dd", 0.0) or 0.0),
        "sharpe": float(metrics.get("sharpe", 0.0) or 0.0),
        "sortino": float(metrics.get("sortino", 0.0) or 0.0),
        "netprofitdollar": net_p,
        "netprofit": net_p,
        "netprofitpercent": (net_p / principal * 100.0) if principal > 0 else 0.0,
        "cagr": float(metrics.get("cagr_pct", 0.0) or 0.0),
        "winrate": float(metrics.get("win_rate", 0.0) or 0.0),
        "lossrate": max(0.0, 100.0 - float(metrics.get("win_rate", 0.0) or 0.0)),
        "profitfactor": float(metrics.get("profit_factor", 0.0) or 0.0),
        "drawdowndollar": float(metrics.get("max_drawdown", 0.0) or 0.0),
        "drawdownpercent": float(metrics.get("max_drawdown_pct", 0.0) or 0.0),
        "expectancy": float(metrics.get("avg_trade", 0.0) or 0.0),
        "avgtrade": float(metrics.get("avg_trade", 0.0) or 0.0),
        "calmar": float(metrics.get("calmar", 0.0) or 0.0),
        "totalfees": float(metrics.get("total_commission", 0.0) or 0.0),
    }
    return mapping.get(m, float(metrics.get("ret_dd", 0.0) or 0.0))


def is_lower_better_goal_metric(goal_metric: str = "RetDD") -> bool:
    """Return True when smaller values of `goal_metric` represent better performance (e.g., drawdown, fees)."""
    m = (goal_metric or "RetDD").strip().lower().replace("_", "")
    return m in ("drawdowndollar", "drawdownpercent", "lossrate", "totalfees")


def _parse_session_close_hhmm(session_close_time: Optional[str]) -> int:
    """Parse 'HH:MM' or 'HH:MM:SS' into integer HHMM (e.g. '15:30' -> 1530)."""
    if not session_close_time:
        return 1530
    parts = str(session_close_time).strip().split(":")
    try:
        hh = int(parts[0])
        mm = int(parts[1]) if len(parts) > 1 else 0
        return hh * 100 + mm
    except Exception:
        return 1530


def compute_open_trade_max_drawdown(
    trades: List[Any],
    df: Optional[pd.DataFrame],
    symbol: Optional[str] = None,
    principal_account_size: float = 100_000.0,
    contracts: int = 1,
) -> Optional[float]:
    """Compute bar-level Marked-to-Market / Open-Trade Max Drawdown in dollars.

    Accounts for unrealized adverse excursion on open positions using bar High/Low/Close
    so open-trade max drawdown is always >= closed-trade max drawdown.
    """
    if not trades or df is None or df.empty:
        return None

    df_s = df.sort_values("Date").reset_index(drop=True)
    ts_arr = pd.to_datetime(df_s["Date"]).to_numpy()
    n = len(ts_arr)
    if n < 1:
        return None

    closes = df_s["Close"].to_numpy(dtype=np.float64)
    highs = df_s["High"].to_numpy(dtype=np.float64) if "High" in df_s.columns else closes
    lows = df_s["Low"].to_numpy(dtype=np.float64) if "Low" in df_s.columns else closes

    target_sym = str(symbol or "").strip().upper()
    default_spec = get_instrument_spec(target_sym) if target_sym else None
    spec_cache: Dict[str, Any] = {}

    parsed = []
    min_e = n - 1
    max_x = 0
    for t in trades:
        if isinstance(t, dict):
            et_str = str(t.get("entry_time", ""))
            xt_str = str(t.get("exit_time", ""))
            side_str = str(t.get("side", "Long"))
            ep = float(t.get("entry_price", 0.0))
            qty = int(t.get("qty", contracts))
            net_pnl = float(t.get("net_pnl", 0.0))
            t_sym = str(t.get("symbol") or target_sym).strip().upper()
        else:
            et_str = str(t.entry_time)
            xt_str = str(t.exit_time)
            side_str = str(t.side)
            ep = float(t.entry_price)
            qty = int(t.qty)
            net_pnl = float(t.net_pnl)
            t_sym = str(t.symbol or target_sym).strip().upper()

        e_idx = int(np.searchsorted(ts_arr, pd.Timestamp(et_str).to_datetime64(), side="left"))
        x_idx = int(np.searchsorted(ts_arr, pd.Timestamp(xt_str).to_datetime64(), side="left"))
        e_idx = min(max(0, e_idx), n - 1)
        x_idx = min(max(e_idx, x_idx), n - 1)
        if e_idx < min_e:
            min_e = e_idx
        if x_idx > max_x:
            max_x = x_idx
        parsed.append((e_idx, x_idx, side_str.lower().startswith("l"), ep, max(1, qty), net_pnl, t_sym))

    span = max_x - min_e + 1
    if span <= 0:
        return None

    sub_closes = closes[min_e : max_x + 1]
    sub_highs = highs[min_e : max_x + 1]
    sub_lows = lows[min_e : max_x + 1]

    realized_delta = np.zeros(span, dtype=np.float64)
    unreal_close = np.zeros(span, dtype=np.float64)
    unreal_worst = np.zeros(span, dtype=np.float64)
    same_bar_worst_deltas: List[tuple] = []

    for e_idx, x_idx, is_long, ep, qty, net_pnl, t_sym in parsed:
        e_rel = e_idx - min_e
        x_rel = x_idx - min_e
        realized_delta[x_rel] += net_pnl

        if target_sym and t_sym and t_sym != target_sym:
            continue
        spec = default_spec
        if spec is None and t_sym:
            spec = spec_cache.get(t_sym)
            if spec is None:
                spec = get_instrument_spec(t_sym)
                spec_cache[t_sym] = spec
        if spec is None:
            continue
        pv_qty = spec.point_value * qty
        side_mult = 1.0 if is_long else -1.0

        if x_rel > e_rel:
            unreal_close[e_rel:x_rel] += (sub_closes[e_rel:x_rel] - ep) * side_mult * pv_qty
            if is_long:
                unreal_worst[e_rel:x_rel] += (sub_lows[e_rel:x_rel] - ep) * pv_qty
            else:
                unreal_worst[e_rel:x_rel] += (ep - sub_highs[e_rel:x_rel]) * pv_qty
        else:
            # Entered and exited on the same bar: check intrabar adverse excursion before exit
            if is_long:
                sb_worst = (sub_lows[e_rel] - ep) * pv_qty
            else:
                sb_worst = (ep - sub_highs[e_rel]) * pv_qty
            same_bar_worst_deltas.append((e_rel, sb_worst))

    realized_eq = principal_account_size + np.cumsum(realized_delta)
    prev_realized = np.concatenate(([principal_account_size], realized_eq[:-1]))

    mtm_close_eq = realized_eq + unreal_close
    mtm_high_eq = np.maximum(mtm_close_eq, realized_eq)
    mtm_low_eq = np.minimum(np.minimum(mtm_close_eq, realized_eq), realized_eq + unreal_worst)

    for e_rel, sb_worst in same_bar_worst_deltas:
        cand_low = prev_realized[e_rel] + sb_worst
        if cand_low < mtm_low_eq[e_rel]:
            mtm_low_eq[e_rel] = cand_low

    running_peak = np.maximum.accumulate(np.concatenate(([principal_account_size], mtm_high_eq)))[1:]
    open_dd = float(np.max(running_peak - mtm_low_eq)) if len(mtm_low_eq) > 0 else 0.0
    return max(0.0, open_dd)


def compute_performance_metrics(
    trades: List[TradeRecord],
    principal_account_size: float = 100_000.0,
    min_ret_dd: float = 2.0,
    max_dd_pct_of_principal: float = 10.0,
    max_dd_dollars: Optional[float] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: Optional[str] = None,
    open_trade_max_drawdown: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute institutional metrics and evaluate StratGen Pillar 2/3 pass gates."""
    use_dollar_dd_gate = max_dd_dollars is not None and float(max_dd_dollars) > 0.0
    max_allowed_dd = (
        float(max_dd_dollars)
        if use_dollar_dd_gate
        else principal_account_size * (max_dd_pct_of_principal / 100.0)
    )

    if not trades:
        return {
            "trades_count": 0,
            "net_profit": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
            "closed_trade_max_drawdown": 0.0,
            "closed_trade_max_drawdown_pct": 0.0,
            "open_trade_max_drawdown": 0.0,
            "open_trade_max_drawdown_pct": 0.0,
            "total_commission": 0.0,
            "total_slippage": 0.0,
            "total_trading_costs": 0.0,
            "long_profit": 0.0,
            "short_profit": 0.0,
            "long_trades_count": 0,
            "short_trades_count": 0,
            "ret_dd": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "cagr_pct": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_trade": 0.0,
            "biggest_winning_trade": 0.0,
            "biggest_winning_trade_date": "",
            "biggest_losing_trade": 0.0,
            "biggest_losing_trade_date": "",
            "biggest_winning_day": 0.0,
            "biggest_winning_day_date": "",
            "biggest_losing_day": 0.0,
            "biggest_losing_day_date": "",
            "biggest_winning_month": 0.0,
            "biggest_winning_month_date": "",
            "biggest_losing_month": 0.0,
            "biggest_losing_month_date": "",
            "dd_recovery_days": 0,
            "dd_recovery_recovered": True,
            "dd_recovery_time": "0 days",
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
            "principal_account_size": principal_account_size,
            "max_allowed_dd_dollars": max_allowed_dd,
            "passed_gate": False,
            "gate_reasons": ["No trades generated."],
            "equity_curve": [],
            "daily_pnl": {},
        }

    pnls = np.array([t.net_pnl for t in trades], dtype=np.float64)
    cum_pnl = np.cumsum(pnls)
    equity = principal_account_size + cum_pnl
    running_peak = np.maximum.accumulate(np.concatenate(([principal_account_size], equity)))[1:]
    drawdowns = running_peak - equity
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    max_dd_pct = (max_dd / principal_account_size) * 100.0 if principal_account_size > 0 else 0.0
    net_profit = float(cum_pnl[-1])
    ret_dd = float(net_profit / max_dd) if max_dd > 1e-9 else (float("inf") if net_profit > 0 else 0.0)
    if np.isinf(ret_dd):
        ret_dd = 99.99

    # Open-trade (Marked-to-Market / Intra-trade) Max Drawdown
    if open_trade_max_drawdown is not None:
        open_dd = max(max_dd, float(open_trade_max_drawdown))
    elif df is not None and not df.empty:
        calc_open_dd = compute_open_trade_max_drawdown(
            trades=trades,
            df=df,
            symbol=symbol or trades[0].symbol,
            principal_account_size=principal_account_size,
            contracts=trades[0].qty,
        )
        open_dd = max(max_dd, float(calc_open_dd)) if calc_open_dd is not None else max_dd
    else:
        open_dd = max_dd
    open_dd_pct = (open_dd / principal_account_size) * 100.0 if principal_account_size > 0 else 0.0

    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = float(len(wins) / len(pnls) * 100.0)
    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (99.99 if gross_profit > 0 else 0.0)

    # Commissions, slippage, and Long vs. Short breakdown
    total_commission = float(sum(t.commission for t in trades))
    total_slippage = float(sum(t.slippage_cost for t in trades))
    total_trading_costs = total_commission + total_slippage
    long_trades = [t for t in trades if str(t.side).lower().startswith("l")]
    short_trades = [t for t in trades if not str(t.side).lower().startswith("l")]
    long_profit = float(sum(t.net_pnl for t in long_trades))
    short_profit = float(sum(t.net_pnl for t in short_trades))

    # Biggest winning / losing trade
    best_trade_val = 0.0
    best_trade_date = ""
    worst_trade_val = 0.0
    worst_trade_date = ""
    for t in trades:
        if t.net_pnl > best_trade_val:
            best_trade_val = float(t.net_pnl)
            best_trade_date = t.exit_time[:10]
        if t.net_pnl < worst_trade_val:
            worst_trade_val = float(t.net_pnl)
            worst_trade_date = t.exit_time[:10]

    # Aggregate daily & monthly PnL for Sharpe, Sortino, extremes & portfolio correlation
    daily_map: Dict[str, float] = {}
    monthly_map: Dict[str, float] = {}
    for t in trades:
        day = t.exit_time[:10]
        month = t.exit_time[:7]
        daily_map[day] = daily_map.get(day, 0.0) + t.net_pnl
        monthly_map[month] = monthly_map.get(month, 0.0) + t.net_pnl

    best_day_val = 0.0
    best_day_date = ""
    worst_day_val = 0.0
    worst_day_date = ""
    for day, val in daily_map.items():
        if val > best_day_val:
            best_day_val = float(val)
            best_day_date = day
        if val < worst_day_val:
            worst_day_val = float(val)
            worst_day_date = day

    best_month_val = 0.0
    best_month_date = ""
    worst_month_val = 0.0
    worst_month_date = ""
    for month, val in monthly_map.items():
        if val > best_month_val:
            best_month_val = float(val)
            best_month_date = month
        if val < worst_month_val:
            worst_month_val = float(val)
            worst_month_date = month

    daily_vals = np.array(list(daily_map.values()), dtype=np.float64)
    if len(daily_vals) > 1 and np.std(daily_vals, ddof=1) > 1e-9:
        sharpe = float((np.mean(daily_vals) / np.std(daily_vals, ddof=1)) * np.sqrt(252.0))
    else:
        sharpe = 0.0

    # Sortino ratio (annualized using downside deviation below 0)
    if len(daily_vals) > 1:
        downside = np.minimum(daily_vals, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside ** 2)))
        if downside_dev > 1e-9:
            sortino = float((np.mean(daily_vals) / downside_dev) * np.sqrt(252.0))
        elif np.mean(daily_vals) > 0:
            sortino = 99.99
        else:
            sortino = 0.0
    else:
        sortino = 0.0

    # CAGR (%) and Calmar Ratio
    try:
        first_dt = pd.Timestamp(min(t.entry_time for t in trades))
        last_dt = pd.Timestamp(max(t.exit_time for t in trades))
        days_span = max(1.0, (last_dt - first_dt).total_seconds() / 86400.0)
    except Exception:
        days_span = 365.25
    years_span = days_span / 365.25
    end_equity = principal_account_size + net_profit
    if principal_account_size > 0 and years_span > 0:
        if end_equity <= 0:
            cagr_pct = -100.0
        else:
            raw_cagr = ((end_equity / principal_account_size) ** (1.0 / years_span) - 1.0) * 100.0
            cagr_pct = float(max(-100.0, min(9999.99, raw_cagr)))
    else:
        cagr_pct = 0.0

    if max_dd_pct > 1e-9:
        calmar = float(cagr_pct / max_dd_pct)
    elif cagr_pct > 0:
        calmar = 99.99
    else:
        calmar = 0.0

    # Max Drawdown Recovery Time (longest peak-to-recovery duration in calendar days)
    max_rec_days = 0
    max_rec_recovered = True
    try:
        peak_val = principal_account_size
        peak_dt = pd.Timestamp(trades[0].entry_time)
        in_dd = False
        for t, eq_val in zip(trades, equity):
            cur_dt = pd.Timestamp(t.exit_time)
            if eq_val >= peak_val:
                if in_dd:
                    dur_days = max(0, int((cur_dt - peak_dt).days))
                    if dur_days > max_rec_days:
                        max_rec_days = dur_days
                        max_rec_recovered = True
                peak_val = float(eq_val)
                peak_dt = cur_dt
                in_dd = False
            else:
                in_dd = True
        if in_dd:
            end_dt = pd.Timestamp(trades[-1].exit_time)
            dur_days = max(0, int((end_dt - peak_dt).days))
            if dur_days >= max_rec_days:
                max_rec_days = dur_days
                max_rec_recovered = False
    except Exception:
        max_rec_days = 0
        max_rec_recovered = True

    dd_recovery_time = (
        f"{max_rec_days} days" if max_rec_recovered else f"{max_rec_days} days (ongoing)"
    )

    # Consecutive winning & losing streaks
    max_consec_wins = 0
    max_consec_losses = 0
    cur_wins = 0
    cur_losses = 0
    for pnl in pnls:
        if pnl > 0:
            cur_wins += 1
            cur_losses = 0
            if cur_wins > max_consec_wins:
                max_consec_wins = cur_wins
        else:
            cur_losses += 1
            cur_wins = 0
            if cur_losses > max_consec_losses:
                max_consec_losses = cur_losses

    gate_reasons: List[str] = []
    if ret_dd <= min_ret_dd:
        gate_reasons.append(f"Ret/DD {ret_dd:.2f} <= required {min_ret_dd:.2f}")
    if use_dollar_dd_gate:
        if max_dd >= max_allowed_dd:
            gate_reasons.append(
                f"Max DD ${max_dd:,.2f} >= allowed ${max_allowed_dd:,.2f}"
            )
    else:
        if max_dd_pct > max_dd_pct_of_principal:
            gate_reasons.append(
                f"Max DD {max_dd_pct:.2f}% (${max_dd:,.2f}) > allowed {max_dd_pct_of_principal:.2f}% (${max_allowed_dd:,.2f})"
            )

    passed = len(gate_reasons) == 0
    if passed:
        if use_dollar_dd_gate:
            gate_reasons.append(
                f"PASSED: Ret/DD {ret_dd:.2f} > {min_ret_dd:.2f} and Max DD ${max_dd:,.2f} < ${max_allowed_dd:,.2f}"
            )
        else:
            gate_reasons.append(
                f"PASSED: Ret/DD {ret_dd:.2f} > {min_ret_dd:.2f} and Max DD {max_dd_pct:.2f}% <= {max_dd_pct_of_principal:.2f}%"
            )

    equity_curve = [
        {"time": t.exit_time, "equity": round(float(eq), 2), "drawdown": round(float(dd), 2)}
        for t, eq, dd in zip(trades, equity, drawdowns)
    ]

    return {
        "trades_count": len(trades),
        "net_profit": round(net_profit, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "closed_trade_max_drawdown": round(max_dd, 2),
        "closed_trade_max_drawdown_pct": round(max_dd_pct, 2),
        "open_trade_max_drawdown": round(open_dd, 2),
        "open_trade_max_drawdown_pct": round(open_dd_pct, 2),
        "total_commission": round(total_commission, 2),
        "total_slippage": round(total_slippage, 2),
        "total_trading_costs": round(total_trading_costs, 2),
        "long_profit": round(long_profit, 2),
        "short_profit": round(short_profit, 2),
        "long_trades_count": len(long_trades),
        "short_trades_count": len(short_trades),
        "ret_dd": round(ret_dd, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "cagr_pct": round(cagr_pct, 2),
        "calmar": round(calmar, 3),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_trade": round(float(np.mean(pnls)), 2),
        "biggest_winning_trade": round(best_trade_val, 2),
        "biggest_winning_trade_date": best_trade_date,
        "biggest_losing_trade": round(worst_trade_val, 2),
        "biggest_losing_trade_date": worst_trade_date,
        "biggest_winning_day": round(best_day_val, 2),
        "biggest_winning_day_date": best_day_date,
        "biggest_losing_day": round(worst_day_val, 2),
        "biggest_losing_day_date": worst_day_date,
        "biggest_winning_month": round(best_month_val, 2),
        "biggest_winning_month_date": best_month_date,
        "biggest_losing_month": round(worst_month_val, 2),
        "biggest_losing_month_date": worst_month_date,
        "dd_recovery_days": int(max_rec_days),
        "dd_recovery_recovered": bool(max_rec_recovered),
        "dd_recovery_time": dd_recovery_time,
        "max_consecutive_wins": int(max_consec_wins),
        "max_consecutive_losses": int(max_consec_losses),
        "principal_account_size": principal_account_size,
        "max_allowed_dd_dollars": round(max_allowed_dd, 2),
        "passed_gate": passed,
        "gate_reasons": gate_reasons,
        "equity_curve": equity_curve,
        "daily_pnl": {k: round(v, 2) for k, v in sorted(daily_map.items())},
    }


def prepare_backtest_context(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Precompute NumPy OHLC and integer timestamp arrays once per DataFrame slice.
    Eliminates millions of per-bar Python string allocations during SL/PT sweeps and WFO.
    """
    dt_series = pd.to_datetime(df["Date"])
    raw_ts = dt_series.to_numpy()
    hours = dt_series.dt.hour.to_numpy(dtype=np.int32)
    minutes = dt_series.dt.minute.to_numpy(dtype=np.int32)
    years = dt_series.dt.year.to_numpy(dtype=np.int32)
    months = dt_series.dt.month.to_numpy(dtype=np.int32)
    days = dt_series.dt.day.to_numpy(dtype=np.int32)
    bar_hhmm = (hours * 100) + minutes
    bar_day_keys = (years * 10000) + (months * 100) + days
    bar_months = (years * 100) + months
    iso = dt_series.dt.isocalendar()
    bar_weeks = (iso["year"].to_numpy(dtype=np.int32) * 100) + iso["week"].to_numpy(dtype=np.int32)
    return {
        "n": len(df),
        "raw_ts": raw_ts,
        "bar_hhmm": bar_hhmm,
        "bar_day_keys": bar_day_keys,
        "bar_months": bar_months,
        "bar_weeks": bar_weeks,
        "has_intraday_times": bool(np.any(bar_hhmm != 0)),
        "opens": df["Open"].to_numpy(dtype=np.float64),
        "closes": df["Close"].to_numpy(dtype=np.float64),
        "start_date_str": pd.Timestamp(raw_ts[0]).strftime("%Y-%m-%d") if len(raw_ts) else "",
        "end_date_str": pd.Timestamp(raw_ts[-1]).strftime("%Y-%m-%d") if len(raw_ts) else "",
    }


def run_bar_close_backtest(
    df: pd.DataFrame,
    symbol: str,
    long_entry_expr: Optional[str] = None,
    short_entry_expr: Optional[str] = None,
    long_exit_expr: Optional[str] = None,
    short_exit_expr: Optional[str] = None,
    settings: Optional[StratGenSettings] = None,
    custom_signals: Optional[Dict[str, str]] = None,
    is_oos: bool = False,
    min_ret_dd_override: Optional[float] = None,
    max_dd_pct_override: Optional[float] = None,
    max_dd_dollars_override: Optional[float] = None,
    precomputed_signals: Optional[Dict[str, np.ndarray]] = None,
    precomputed_context: Optional[Dict[str, Any]] = None,
    metrics_only: bool = False,
    min_entry_idx: int = 0,
) -> Dict[str, Any]:
    """
    Execute a deterministic bar-close backtest enforcing Global Execution Rules:
    - Default 2 ticks slippage per side
    - Default $4.00 round-trip commission
    - Exit on bar close for PT, SL, Trail, max_hold_bars, max_hold_bars_in_profit,
      monthly PT/SL lockout, intraday session close, and signal exits
    """
    cfg = settings or StratGenSettings()
    spec = get_instrument_spec(symbol)
    ctx = precomputed_context if precomputed_context is not None else prepare_backtest_context(df)
    n = int(ctx["n"])
    if n < 30:
        raise ValueError(f"Insufficient bars ({n}) for backtest on {symbol}.")

    if precomputed_signals is not None:
        long_entries = precomputed_signals.get("long_entries", np.zeros(n, dtype=bool))
        short_entries = precomputed_signals.get("short_entries", np.zeros(n, dtype=bool))
        long_exits = precomputed_signals.get("long_exits", np.zeros(n, dtype=bool))
        short_exits = precomputed_signals.get("short_exits", np.zeros(n, dtype=bool))
    else:
        long_entries = evaluate_rule(df, long_entry_expr, custom_signals) if long_entry_expr else np.zeros(n, dtype=bool)
        short_entries = evaluate_rule(df, short_entry_expr, custom_signals) if short_entry_expr else np.zeros(n, dtype=bool)
        long_exits = evaluate_rule(df, long_exit_expr, custom_signals) if long_exit_expr else np.zeros(n, dtype=bool)
        short_exits = evaluate_rule(df, short_exit_expr, custom_signals) if short_exit_expr else np.zeros(n, dtype=bool)

    raw_ts = ctx["raw_ts"]
    bar_hhmm = ctx["bar_hhmm"]
    bar_day_keys = ctx["bar_day_keys"]
    bar_months = ctx["bar_months"]
    bar_weeks = ctx.get("bar_weeks", bar_months)
    has_intraday_times = bool(ctx["has_intraday_times"])
    exit_on_session_close = bool(getattr(cfg, "exit_on_session_close", False))
    session_close_time = getattr(cfg, "session_close_time", "15:30")
    use_session_close = bool(exit_on_session_close and has_intraday_times)
    close_hhmm = _parse_session_close_hhmm(session_close_time)

    opens = ctx["opens"]
    closes = ctx["closes"]

    slip_price_delta = cfg.slippage_ticks * spec.tick_size
    qty = max(1, int(cfg.contracts))
    point_val = spec.point_value
    slip_cost_const = (2.0 * slip_price_delta) * point_val * qty
    commission_const = cfg.round_trip_commission * qty

    sl_pct_raw = getattr(cfg, "stop_loss_pct", None)
    pt_pct_raw = getattr(cfg, "profit_target_pct", None)
    sl_usd_raw = getattr(cfg, "stop_loss_dollars", None)
    pt_usd_raw = getattr(cfg, "profit_target_dollars", None)
    trail_pct_raw = getattr(cfg, "trailing_stop_pct", None)
    trail_usd_raw = getattr(cfg, "trailing_stop_dollars", None)
    max_hold_raw = getattr(cfg, "max_hold_bars", None)
    max_hold_profit_raw = getattr(cfg, "max_hold_bars_in_profit", None)
    monthly_pt_raw = getattr(cfg, "monthly_profit_target_dollars", None)
    monthly_sl_raw = getattr(cfg, "monthly_stop_loss_dollars", None)
    daily_pt_raw = getattr(cfg, "daily_profit_target_dollars", None)
    daily_sl_raw = getattr(cfg, "daily_stop_loss_dollars", None)
    weekly_pt_raw = getattr(cfg, "weekly_profit_target_dollars", None)
    weekly_sl_raw = getattr(cfg, "weekly_stop_loss_dollars", None)
    periodic_period_str = str(getattr(cfg, "periodic_risk_period", "Monthly") or "Monthly").strip().lower()

    sl_pct = abs(float(sl_pct_raw)) if (sl_pct_raw is not None and sl_pct_raw > 0) else None
    pt_pct = abs(float(pt_pct_raw)) if (pt_pct_raw is not None and pt_pct_raw > 0) else None
    sl_usd = abs(float(sl_usd_raw)) if (sl_usd_raw is not None and sl_usd_raw > 0) else None
    pt_usd = abs(float(pt_usd_raw)) if (pt_usd_raw is not None and pt_usd_raw > 0) else None
    trail_pct = abs(float(trail_pct_raw)) if (trail_pct_raw is not None and trail_pct_raw > 0) else None
    trail_usd = abs(float(trail_usd_raw)) if (trail_usd_raw is not None and trail_usd_raw > 0) else None
    max_hold = int(max_hold_raw) if (max_hold_raw is not None and max_hold_raw > 0) else None
    max_hold_profit = int(max_hold_profit_raw) if (max_hold_profit_raw is not None and max_hold_profit_raw > 0) else None

    # Resolve periodic risk governor (Daily / Weekly / Monthly — Desktop PeriodicRiskPeriod parity, $ or %)
    daily_pt = float(daily_pt_raw) if (daily_pt_raw is not None and daily_pt_raw > 0) else None
    daily_sl = float(daily_sl_raw) if (daily_sl_raw is not None and daily_sl_raw > 0) else None
    weekly_pt = float(weekly_pt_raw) if (weekly_pt_raw is not None and weekly_pt_raw > 0) else None
    weekly_sl = float(weekly_sl_raw) if (weekly_sl_raw is not None and weekly_sl_raw > 0) else None
    monthly_pt = float(monthly_pt_raw) if (monthly_pt_raw is not None and monthly_pt_raw > 0) else None
    monthly_sl = float(monthly_sl_raw) if (monthly_sl_raw is not None and monthly_sl_raw > 0) else None
    per_pt_pct_raw = getattr(cfg, "periodic_profit_target_pct", None)
    per_sl_pct_raw = getattr(cfg, "periodic_stop_loss_pct", None)
    per_pt_from_pct = (
        float(cfg.principal_account_size) * (abs(float(per_pt_pct_raw)) / 100.0)
        if (per_pt_pct_raw is not None and float(per_pt_pct_raw) > 0)
        else None
    )
    per_sl_from_pct = (
        float(cfg.principal_account_size) * (abs(float(per_sl_pct_raw)) / 100.0)
        if (per_sl_pct_raw is not None and float(per_sl_pct_raw) > 0)
        else None
    )

    if daily_pt is not None or daily_sl is not None:
        periodic_mode = 1
        periodic_pt = daily_pt if daily_pt is not None else per_pt_from_pct
        periodic_sl = daily_sl if daily_sl is not None else per_sl_from_pct
        bar_period_keys = bar_day_keys
    elif weekly_pt is not None or weekly_sl is not None:
        periodic_mode = 2
        periodic_pt = weekly_pt if weekly_pt is not None else per_pt_from_pct
        periodic_sl = weekly_sl if weekly_sl is not None else per_sl_from_pct
        bar_period_keys = bar_weeks
    else:
        periodic_mode = 1 if periodic_period_str == "daily" else (2 if periodic_period_str == "weekly" else 0)
        periodic_pt = monthly_pt if monthly_pt is not None else per_pt_from_pct
        periodic_sl = monthly_sl if monthly_sl is not None else per_sl_from_pct
        bar_period_keys = bar_day_keys if periodic_mode == 1 else (bar_weeks if periodic_mode == 2 else bar_months)

    sizing_mode = str(getattr(cfg, "position_sizing_mode", "Fixed Size") or "Fixed Size").strip().lower()
    entry_mode = str(getattr(cfg, "position_entry_mode", "Single Entry") or "Single Entry").strip().lower()
    max_pyramids = max(1, int(getattr(cfg, "max_pyramid_entries", 3) or 1)) if entry_mode == "pyramiding" else 1
    use_dynamic_sizing = sizing_mode in ("fixed dollar risk", "percent equity risk", "fixed notional")
    use_pyramiding = max_pyramids > 1
    fixed_dollar_risk = max(0.0, float(getattr(cfg, "fixed_dollar_risk", 1000.0) or 1000.0))
    percent_equity_risk = max(0.0, float(getattr(cfg, "percent_equity_risk", 1.0) or 1.0))
    fixed_notional = max(0.0, float(getattr(cfg, "fixed_notional", 10000.0) or 10000.0))

    if _HAS_NUMBA and not use_dynamic_sizing and not use_pyramiding:
        max_tr = max(64, int(np.count_nonzero(np.logical_or(long_entries, short_entries))) + 4)
        (
            e_idx_a,
            x_idx_a,
            side_a,
            e_px_a,
            x_px_a,
            gross_a,
            net_a,
            reason_a,
            bh_a,
        ) = _simulate_bar_close_nb(
            opens,
            closes,
            bar_hhmm,
            bar_day_keys,
            bar_period_keys,
            np.asarray(long_entries, dtype=np.bool_),
            np.asarray(short_entries, dtype=np.bool_),
            np.asarray(long_exits, dtype=np.bool_),
            np.asarray(short_exits, dtype=np.bool_),
            use_session_close,
            int(close_hhmm),
            float(slip_price_delta),
            float(point_val),
            int(qty),
            float(slip_cost_const),
            float(commission_const),
            float(sl_pct) if sl_pct is not None else -1.0,
            float(pt_pct) if pt_pct is not None else -1.0,
            float(sl_usd) if sl_usd is not None else -1.0,
            float(pt_usd) if pt_usd is not None else -1.0,
            float(trail_pct) if trail_pct is not None else -1.0,
            float(trail_usd) if trail_usd is not None else -1.0,
            int(max_hold) if max_hold is not None else -1,
            int(max_hold_profit) if max_hold_profit is not None else -1,
            float(periodic_pt) if periodic_pt is not None else -1.0,
            float(periodic_sl) if periodic_sl is not None else -1.0,
            int(periodic_mode),
            max_tr,
            int(min_entry_idx),
        )

        if metrics_only:
            min_r = min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd
            max_dd_p = max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
            max_dd_d = max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None)
            use_d_gate = max_dd_d is not None and float(max_dd_d) > 0.0
            max_allowed = float(max_dd_d) if use_d_gate else cfg.principal_account_size * (max_dd_p / 100.0)
            n_tr = len(net_a)
            if n_tr == 0:
                fast_m = compute_performance_metrics([], cfg.principal_account_size, min_r, max_dd_p, max_dd_d)
            else:
                pnls = np.round(net_a, 2)
                cum = np.cumsum(pnls)
                eq = cfg.principal_account_size + cum
                peak = np.maximum.accumulate(np.concatenate(([cfg.principal_account_size], eq)))[1:]
                dd = peak - eq
                max_dd_v = float(np.max(dd)) if len(dd) else 0.0
                max_dd_pct_v = (max_dd_v / cfg.principal_account_size) * 100.0 if cfg.principal_account_size > 0 else 0.0
                net_p = float(cum[-1])
                ret_dd_v = float(net_p / max_dd_v) if max_dd_v > 1e-9 else (99.99 if net_p > 0 else 0.0)
                wins = pnls[pnls > 0]
                losses = pnls[pnls <= 0]
                gp = float(np.sum(wins)) if len(wins) else 0.0
                gl = float(abs(np.sum(losses))) if len(losses) else 0.0
                pf = float(gp / gl) if gl > 1e-9 else (99.99 if gp > 0 else 0.0)
                passed = (ret_dd_v > min_r) and ((max_dd_v < max_allowed) if use_d_gate else (max_dd_pct_v <= max_dd_p))
                fast_m = {
                    "trades_count": n_tr,
                    "net_profit": round(net_p, 2),
                    "gross_profit": round(gp, 2),
                    "gross_loss": round(gl, 2),
                    "max_drawdown": round(max_dd_v, 2),
                    "max_drawdown_pct": round(max_dd_pct_v, 2),
                    "ret_dd": round(ret_dd_v, 3),
                    "sharpe": 0.0,
                    "win_rate": round(float(len(wins) / n_tr * 100.0), 2),
                    "profit_factor": round(pf, 3),
                    "avg_trade": round(float(np.mean(pnls)), 2),
                    "principal_account_size": cfg.principal_account_size,
                    "max_allowed_dd_dollars": round(max_allowed, 2),
                    "passed_gate": passed,
                    "gate_reasons": [],
                    "equity_curve": [],
                    "daily_pnl": {},
                }
            return {
                "symbol": spec.symbol,
                "start_date": ctx["start_date_str"],
                "end_date": ctx["end_date_str"],
                "bars": n,
                "global_rules_applied": {
                    "slippage_ticks": cfg.slippage_ticks,
                    "round_trip_commission": cfg.round_trip_commission,
                    "exit_on_bar_close": cfg.exit_on_bar_close,
                    "exit_on_session_close": exit_on_session_close,
                    "session_close_time": session_close_time if exit_on_session_close else None,
                },
                "rules": {
                    "long_entry": long_entry_expr,
                    "short_entry": short_entry_expr,
                    "long_exit": long_exit_expr,
                    "short_exit": short_exit_expr,
                },
                "metrics": fast_m,
                "trades": [],
            }

        trades = [
            TradeRecord(
                symbol=spec.symbol,
                side="Long" if int(side_a[k]) == 1 else "Short",
                entry_time=pd.Timestamp(raw_ts[int(e_idx_a[k])]).strftime("%Y-%m-%d %H:%M:%S"),
                exit_time=pd.Timestamp(raw_ts[int(x_idx_a[k])]).strftime("%Y-%m-%d %H:%M:%S"),
                entry_price=round(float(e_px_a[k]), 6),
                exit_price=round(float(x_px_a[k]), 6),
                qty=qty,
                gross_pnl=round(float(gross_a[k]), 2),
                slippage_cost=round(slip_cost_const, 2),
                commission=round(commission_const, 2),
                net_pnl=round(float(net_a[k]), 2),
                exit_reason=_EXIT_REASONS[int(reason_a[k])],
                bars_held=int(bh_a[k]),
                is_oos=is_oos,
            )
            for k in range(len(net_a))
        ]
        metrics = compute_performance_metrics(
            trades=trades,
            principal_account_size=cfg.principal_account_size,
            min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
            max_dd_pct_of_principal=(
                max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
            ),
            max_dd_dollars=max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None),
            df=df,
            symbol=spec.symbol,
        )
        return {
            "symbol": spec.symbol,
            "start_date": ctx["start_date_str"],
            "end_date": ctx["end_date_str"],
            "bars": n,
            "global_rules_applied": {
                "slippage_ticks": cfg.slippage_ticks,
                "round_trip_commission": cfg.round_trip_commission,
                "exit_on_bar_close": cfg.exit_on_bar_close,
                "exit_on_session_close": exit_on_session_close,
                "session_close_time": session_close_time if exit_on_session_close else None,
            },
            "rules": {
                "long_entry": long_entry_expr,
                "short_entry": short_entry_expr,
                "long_exit": long_exit_expr,
                "short_exit": short_exit_expr,
            },
            "metrics": metrics,
            "trades": [t.to_dict() for t in trades],
        }

    # Precompute flat-bar entry index array for O(log N) fast-forwarding across inactive 1-minute bars
    entry_mask = np.logical_or(long_entries, short_entries)
    if use_session_close:
        same_day_next = np.empty(n, dtype=bool)
        same_day_next[:-1] = bar_day_keys[:-1] == bar_day_keys[1:]
        same_day_next[-1] = False
        entry_mask = entry_mask & (bar_hhmm < close_hhmm) & same_day_next
    entry_mask[0] = False
    entry_mask[-1] = False
    entry_indices = np.flatnonzero(entry_mask)
    n_entry_idx = len(entry_indices)

    trades: List[TradeRecord] = []
    pos = 0  # 0 flat, 1 long, -1 short
    pos_qty = 0
    current_entries = 0
    entry_idx = 0
    raw_entry_price = 0.0
    entry_price = 0.0
    peak_fav_price = 0.0
    pending_entry = 0  # 0 none, 1 long, -1 short (submitted on bar i-1 close, fills on bar i open)
    pending_add = 0    # pyramiding same-direction add queued on bar close, fills at next bar Open
    pending_exit_reason: Optional[str] = None
    running_equity = float(cfg.principal_account_size)
    cur_period_key = int(bar_period_keys[0])
    period_realized_pnl = 0.0
    period_locked = False
    has_periodic_limits = (periodic_pt is not None) or (periodic_sl is not None)
    periodic_pt_reason = "DailyProfitTarget_BarClose" if periodic_mode == 1 else ("WeeklyProfitTarget_BarClose" if periodic_mode == 2 else "MonthlyProfitTarget_BarClose")
    periodic_sl_reason = "DailyStopLoss_BarClose" if periodic_mode == 1 else ("WeeklyStopLoss_BarClose" if periodic_mode == 2 else "MonthlyStopLoss_BarClose")

    def _resolve_entry_qty(raw_px: float) -> int:
        if not use_dynamic_sizing:
            return qty
        px_safe = max(abs(float(raw_px)), spec.tick_size, 1e-6)
        if sizing_mode == "fixed notional":
            est = fixed_notional / px_safe
            return max(1, int(round(est)))
        # Fixed Dollar Risk or Percent Equity Risk
        if sl_usd is not None and sl_usd > 0.0:
            per_contract_risk = sl_usd
        elif sl_pct is not None and sl_pct > 0.0:
            per_contract_risk = px_safe * (sl_pct / 100.0) * point_val
        else:
            per_contract_risk = px_safe * 0.01 * point_val
        if per_contract_risk <= 1e-9:
            return qty
        budget = fixed_dollar_risk if sizing_mode == "fixed dollar risk" else max(0.0, running_equity * (percent_equity_risk / 100.0))
        return max(1, int(round(budget / per_contract_risk))) if budget > 0.0 else 1

    def _record_exit(exit_bar_idx: int, raw_exit_price: float, reason: str) -> None:
        nonlocal period_realized_pnl, period_locked, running_equity
        eff_qty = max(1, pos_qty)
        exit_fill = raw_exit_price - slip_price_delta if pos == 1 else raw_exit_price + slip_price_delta
        raw_points = (raw_exit_price - raw_entry_price) if pos == 1 else (raw_entry_price - raw_exit_price)
        gross_pnl = raw_points * point_val * eff_qty
        slip_cost = (2.0 * slip_price_delta) * point_val * eff_qty
        comm_cost = cfg.round_trip_commission * eff_qty
        net_pnl = gross_pnl - slip_cost - comm_cost
        running_equity += net_pnl

        if has_periodic_limits:
            period_realized_pnl += net_pnl
            if periodic_pt is not None and period_realized_pnl >= periodic_pt:
                period_locked = True
            if periodic_sl is not None and period_realized_pnl <= -periodic_sl:
                period_locked = True

        if entry_idx >= min_entry_idx:
            trades.append(
                TradeRecord(
                    symbol=spec.symbol,
                    side="Long" if pos == 1 else "Short",
                    entry_time=pd.Timestamp(raw_ts[entry_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                    exit_time=pd.Timestamp(raw_ts[exit_bar_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                    entry_price=round(entry_price, 6),
                    exit_price=round(exit_fill, 6),
                    qty=eff_qty,
                    gross_pnl=round(gross_pnl, 2),
                    slippage_cost=round(slip_cost, 2),
                    commission=round(comm_cost, 2),
                    net_pnl=round(net_pnl, 2),
                    exit_reason=reason,
                    bars_held=max(1, exit_bar_idx - entry_idx),
                    is_oos=is_oos,
                )
            )

    i = 1
    e_ptr = 0
    while i < n:
        # Fast-forward across flat bars straight to the next candidate entry bar
        if pos == 0 and pending_entry == 0:
            if e_ptr >= n_entry_idx:
                break
            if entry_indices[e_ptr] < i:
                e_ptr = int(np.searchsorted(entry_indices, i))
                if e_ptr >= n_entry_idx:
                    break
            i = int(entry_indices[e_ptr])
            e_ptr += 1

            if has_periodic_limits:
                p_key = int(bar_period_keys[i])
                if p_key != cur_period_key:
                    cur_period_key = p_key
                    period_realized_pnl = 0.0
                    period_locked = False
                if period_locked:
                    i += 1
                    continue

            if long_entries[i]:
                pending_entry = 1
            elif short_entries[i]:
                pending_entry = -1
            i += 1
            continue

        o = opens[i]
        c = closes[i]

        if has_periodic_limits:
            p_key = int(bar_period_keys[i])
            if p_key != cur_period_key:
                cur_period_key = p_key
                period_realized_pnl = 0.0
                period_locked = False

        # 1. Execute market orders submitted at prior bar close on current bar Open (NT8 Calculate.OnBarClose parity)
        if pending_exit_reason is not None and pos != 0:
            _record_exit(i, o, pending_exit_reason)
            pos = 0
            pos_qty = 0
            current_entries = 0
            pending_add = 0
            pending_exit_reason = None

        if pending_add != 0 and pos == pending_add and current_entries < max_pyramids:
            if not (use_session_close and bar_hhmm[i] >= close_hhmm) and not period_locked:
                add_qty = _resolve_entry_qty(o)
                add_fill = (o + slip_price_delta) if pos == 1 else (o - slip_price_delta)
                new_total = pos_qty + add_qty
                raw_entry_price = ((raw_entry_price * pos_qty) + (o * add_qty)) / new_total
                entry_price = ((entry_price * pos_qty) + (add_fill * add_qty)) / new_total
                pos_qty = new_total
                current_entries += 1
            pending_add = 0

        if pending_entry != 0 and pos == 0:
            if use_session_close and bar_hhmm[i] >= close_hhmm:
                pending_entry = 0
            elif period_locked:
                pending_entry = 0
            else:
                pos = pending_entry
                pos_qty = _resolve_entry_qty(o)
                current_entries = 1
                entry_idx = i
                raw_entry_price = o
                entry_price = (o + slip_price_delta) if pos == 1 else (o - slip_price_delta)
                peak_fav_price = entry_price
                pending_entry = 0

        # 2. Evaluate exits / entries strictly ON BAR CLOSE (orders fill at next bar Open)
        if pos != 0:
            # Intraday session close flattening (at or after session_close_time, or final bar of day)
            if use_session_close and (
                bar_hhmm[i] >= close_hhmm or (i < n - 1 and bar_day_keys[i + 1] != bar_day_keys[i])
            ):
                _record_exit(i, c, "SessionClose_BarClose")
                pos = 0
                i += 1
                continue

            bars_held = (i - entry_idx) + 1
            exit_reason: Optional[str] = None

            # Update favorable extreme on bar close (strictly bar-close execution rule)
            eff_q = max(1, pos_qty)
            if pos == 1:
                if c > peak_fav_price:
                    peak_fav_price = c
                unrealized_pct = ((c - entry_price) / entry_price) * 100.0
                unrealized_dollars = (c - entry_price) * point_val * eff_q
                trail_dd_pct = ((peak_fav_price - c) / peak_fav_price) * 100.0 if peak_fav_price > 0 else 0.0
                trail_dd_dollars = (peak_fav_price - c) * point_val * eff_q
            else:
                if c < peak_fav_price:
                    peak_fav_price = c
                unrealized_pct = ((entry_price - c) / entry_price) * 100.0
                unrealized_dollars = (entry_price - c) * point_val * eff_q
                trail_dd_pct = ((c - peak_fav_price) / peak_fav_price) * 100.0 if peak_fav_price > 0 else 0.0
                trail_dd_dollars = (c - peak_fav_price) * point_val * eff_q

            # Evaluate Periodic PT/SL, PT, SL, Trail, MaxHold, MaxHoldInProfit, and Signal Exits strictly ON BAR CLOSE
            if has_periodic_limits and periodic_pt is not None and (period_realized_pnl + unrealized_dollars) >= periodic_pt:
                exit_reason = periodic_pt_reason
                period_locked = True
            elif has_periodic_limits and periodic_sl is not None and (period_realized_pnl + unrealized_dollars) <= -periodic_sl:
                exit_reason = periodic_sl_reason
                period_locked = True
            elif sl_pct is not None and unrealized_pct <= -sl_pct:
                exit_reason = "StopLoss_BarClose"
            elif sl_usd is not None and unrealized_dollars <= -sl_usd:
                exit_reason = "StopLossDollars_BarClose"
            elif pt_pct is not None and unrealized_pct >= pt_pct:
                exit_reason = "ProfitTarget_BarClose"
            elif pt_usd is not None and unrealized_dollars >= pt_usd:
                exit_reason = "ProfitTargetDollars_BarClose"
            elif trail_pct is not None and trail_dd_pct >= trail_pct:
                exit_reason = "TrailingStop_BarClose"
            elif trail_usd is not None and trail_dd_dollars >= trail_usd:
                exit_reason = "TrailingStopDollars_BarClose"
            elif max_hold is not None and bars_held >= max_hold:
                exit_reason = "MaxHoldBars_BarClose"
            elif max_hold_profit is not None and bars_held >= max_hold_profit and unrealized_dollars > 0.0:
                exit_reason = "MaxHoldBarsProfit_BarClose"
            elif pos == 1 and long_exits[i]:
                exit_reason = "SignalExit_BarClose"
            elif pos == -1 and short_exits[i]:
                exit_reason = "SignalExit_BarClose"

            if exit_reason is not None:
                if i < n - 1:
                    pending_exit_reason = exit_reason
                else:
                    _record_exit(i, c, exit_reason)
                    pos = 0
                i += 1
                continue

            if i == n - 1:
                _record_exit(i, c, "EndOfData_BarClose")
                pos = 0
                pos_qty = 0
                current_entries = 0
                i += 1
                continue

            # Pyramiding: if no exit triggered and under max_pyramids, queue same-direction add
            if use_pyramiding and current_entries < max_pyramids and i < n - 1 and not period_locked:
                if not (use_session_close and (bar_hhmm[i] >= close_hhmm or bar_day_keys[i + 1] != bar_day_keys[i])):
                    if (pos == 1 and long_entries[i]) or (pos == -1 and short_entries[i]):
                        pending_add = pos

            i += 1
            continue

        # Flat on the same bar an exit filled at Open: evaluate entries on bar close
        if pos == 0 and i < n - 1 and not period_locked:
            if not (use_session_close and (bar_hhmm[i] >= close_hhmm or bar_day_keys[i + 1] != bar_day_keys[i])):
                if long_entries[i]:
                    pending_entry = 1
                elif short_entries[i]:
                    pending_entry = -1
        i += 1

    metrics = compute_performance_metrics(
        trades=trades,
        principal_account_size=cfg.principal_account_size,
        min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
        max_dd_pct_of_principal=(
            max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
        ),
        max_dd_dollars=max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None),
        df=df,
        symbol=spec.symbol,
    )

    return {
        "symbol": spec.symbol,
        "start_date": ctx["start_date_str"],
        "end_date": ctx["end_date_str"],
        "bars": n,
        "global_rules_applied": {
            "slippage_ticks": cfg.slippage_ticks,
            "round_trip_commission": cfg.round_trip_commission,
            "exit_on_bar_close": cfg.exit_on_bar_close,
            "exit_on_session_close": exit_on_session_close,
            "session_close_time": session_close_time if exit_on_session_close else None,
        },
        "rules": {
            "long_entry": long_entry_expr,
            "short_entry": short_entry_expr,
            "long_exit": long_exit_expr,
            "short_exit": short_exit_expr,
        },
        "metrics": metrics,
        "trades": [t.to_dict() for t in trades],
    }
