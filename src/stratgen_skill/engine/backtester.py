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

from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.indicators import evaluate_rule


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
)


if _HAS_NUMBA:
    @_njit(cache=True)
    def _simulate_bar_close_nb(
        opens: np.ndarray,
        closes: np.ndarray,
        bar_hhmm: np.ndarray,
        bar_day_keys: np.ndarray,
        bar_months: np.ndarray,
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
        max_hold: int,
        max_hold_profit: int,
        monthly_pt: float,
        monthly_sl: float,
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

        has_monthly = (monthly_pt > 0.0) or (monthly_sl > 0.0)
        cur_month_key = bar_months[0]
        month_realized_pnl = 0.0
        month_locked = False
        pv_qty = point_val * qty

        for i in range(1, n):
            o = opens[i]
            c = closes[i]

            if has_monthly:
                m_key = bar_months[i]
                if m_key != cur_month_key:
                    cur_month_key = m_key
                    month_realized_pnl = 0.0
                    month_locked = False

            # 1. Execute orders submitted at prior bar close on current bar Open
            if pending_exit_code != 0 and pos != 0:
                exit_fill = o - slip_price_delta if pos == 1 else o + slip_price_delta
                raw_points = (o - raw_entry_price) if pos == 1 else (raw_entry_price - o)
                gross_pnl = raw_points * pv_qty
                net_pnl = gross_pnl - slip_cost_const - commission_const
                if has_monthly:
                    month_realized_pnl += net_pnl
                    if monthly_pt > 0.0 and month_realized_pnl >= monthly_pt:
                        month_locked = True
                    if monthly_sl > 0.0 and month_realized_pnl <= -monthly_sl:
                        month_locked = True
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
                elif month_locked:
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
                    if has_monthly:
                        month_realized_pnl += net_pnl
                        if monthly_pt > 0.0 and month_realized_pnl >= monthly_pt:
                            month_locked = True
                        if monthly_sl > 0.0 and month_realized_pnl <= -monthly_sl:
                            month_locked = True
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
                else:
                    if c < peak_fav_price:
                        peak_fav_price = c
                    unrealized_pct = ((entry_price - c) / entry_price) * 100.0
                    unrealized_dollars = (entry_price - c) * pv_qty
                    trail_dd_pct = ((c - peak_fav_price) / peak_fav_price) * 100.0 if peak_fav_price > 0.0 else 0.0

                if has_monthly and monthly_pt > 0.0 and (month_realized_pnl + unrealized_dollars) >= monthly_pt:
                    exit_code = 11
                    month_locked = True
                elif has_monthly and monthly_sl > 0.0 and (month_realized_pnl + unrealized_dollars) <= -monthly_sl:
                    exit_code = 12
                    month_locked = True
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
            if i < n - 1 and not month_locked:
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
        return asdict(self)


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


def compute_performance_metrics(
    trades: List[TradeRecord],
    principal_account_size: float = 100_000.0,
    min_ret_dd: float = 2.0,
    max_dd_pct_of_principal: float = 10.0,
    max_dd_dollars: Optional[float] = None,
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
            "ret_dd": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_trade": 0.0,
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

    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = float(len(wins) / len(pnls) * 100.0)
    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (99.99 if gross_profit > 0 else 0.0)

    # Aggregate daily PnL for Sharpe & portfolio correlation
    daily_map: Dict[str, float] = {}
    for t in trades:
        day = t.exit_time[:10]
        daily_map[day] = daily_map.get(day, 0.0) + t.net_pnl

    daily_vals = np.array(list(daily_map.values()), dtype=np.float64)
    if len(daily_vals) > 1 and np.std(daily_vals, ddof=1) > 1e-9:
        sharpe = float((np.mean(daily_vals) / np.std(daily_vals, ddof=1)) * np.sqrt(252.0))
    else:
        sharpe = 0.0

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
        "ret_dd": round(ret_dd, 3),
        "sharpe": round(sharpe, 3),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_trade": round(float(np.mean(pnls)), 2),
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
    return {
        "n": len(df),
        "raw_ts": raw_ts,
        "bar_hhmm": bar_hhmm,
        "bar_day_keys": bar_day_keys,
        "bar_months": bar_months,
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
    max_hold_raw = getattr(cfg, "max_hold_bars", None)
    max_hold_profit_raw = getattr(cfg, "max_hold_bars_in_profit", None)
    monthly_pt_raw = getattr(cfg, "monthly_profit_target_dollars", None)
    monthly_sl_raw = getattr(cfg, "monthly_stop_loss_dollars", None)

    sl_pct = abs(float(sl_pct_raw)) if (sl_pct_raw is not None and sl_pct_raw > 0) else None
    pt_pct = abs(float(pt_pct_raw)) if (pt_pct_raw is not None and pt_pct_raw > 0) else None
    sl_usd = abs(float(sl_usd_raw)) if (sl_usd_raw is not None and sl_usd_raw > 0) else None
    pt_usd = abs(float(pt_usd_raw)) if (pt_usd_raw is not None and pt_usd_raw > 0) else None
    trail_pct = abs(float(trail_pct_raw)) if (trail_pct_raw is not None and trail_pct_raw > 0) else None
    max_hold = int(max_hold_raw) if (max_hold_raw is not None and max_hold_raw > 0) else None
    max_hold_profit = int(max_hold_profit_raw) if (max_hold_profit_raw is not None and max_hold_profit_raw > 0) else None
    monthly_pt = float(monthly_pt_raw) if (monthly_pt_raw is not None and monthly_pt_raw > 0) else None
    monthly_sl = float(monthly_sl_raw) if (monthly_sl_raw is not None and monthly_sl_raw > 0) else None

    if _HAS_NUMBA:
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
            bar_months,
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
            int(max_hold) if max_hold is not None else -1,
            int(max_hold_profit) if max_hold_profit is not None else -1,
            float(monthly_pt) if monthly_pt is not None else -1.0,
            float(monthly_sl) if monthly_sl is not None else -1.0,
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
    entry_idx = 0
    raw_entry_price = 0.0
    entry_price = 0.0
    peak_fav_price = 0.0
    pending_entry = 0  # 0 none, 1 long, -1 short (submitted on bar i-1 close, fills on bar i open)
    pending_exit_reason: Optional[str] = None
    cur_month_key = int(bar_months[0])
    month_realized_pnl = 0.0
    month_locked = False
    has_monthly_limits = (monthly_pt is not None) or (monthly_sl is not None)

    def _record_exit(exit_bar_idx: int, raw_exit_price: float, reason: str) -> None:
        nonlocal month_realized_pnl, month_locked
        exit_fill = raw_exit_price - slip_price_delta if pos == 1 else raw_exit_price + slip_price_delta
        raw_points = (raw_exit_price - raw_entry_price) if pos == 1 else (raw_entry_price - raw_exit_price)
        gross_pnl = raw_points * point_val * qty
        net_pnl = gross_pnl - slip_cost_const - commission_const

        if has_monthly_limits:
            month_realized_pnl += net_pnl
            if monthly_pt is not None and month_realized_pnl >= monthly_pt:
                month_locked = True
            if monthly_sl is not None and month_realized_pnl <= -monthly_sl:
                month_locked = True

        trades.append(
            TradeRecord(
                symbol=spec.symbol,
                side="Long" if pos == 1 else "Short",
                entry_time=pd.Timestamp(raw_ts[entry_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                exit_time=pd.Timestamp(raw_ts[exit_bar_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                entry_price=round(entry_price, 6),
                exit_price=round(exit_fill, 6),
                qty=qty,
                gross_pnl=round(gross_pnl, 2),
                slippage_cost=round(slip_cost_const, 2),
                commission=round(commission_const, 2),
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

            if has_monthly_limits:
                m_key = int(bar_months[i])
                if m_key != cur_month_key:
                    cur_month_key = m_key
                    month_realized_pnl = 0.0
                    month_locked = False
                if month_locked:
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

        if has_monthly_limits:
            m_key = int(bar_months[i])
            if m_key != cur_month_key:
                cur_month_key = m_key
                month_realized_pnl = 0.0
                month_locked = False

        # 1. Execute market orders submitted at prior bar close on current bar Open (NT8 Calculate.OnBarClose parity)
        if pending_exit_reason is not None and pos != 0:
            _record_exit(i, o, pending_exit_reason)
            pos = 0
            pending_exit_reason = None

        if pending_entry != 0 and pos == 0:
            if use_session_close and bar_hhmm[i] >= close_hhmm:
                pending_entry = 0
            elif month_locked:
                pending_entry = 0
            else:
                pos = pending_entry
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
            if pos == 1:
                if c > peak_fav_price:
                    peak_fav_price = c
                unrealized_pct = ((c - entry_price) / entry_price) * 100.0
                unrealized_dollars = (c - entry_price) * point_val * qty
                trail_dd_pct = ((peak_fav_price - c) / peak_fav_price) * 100.0 if peak_fav_price > 0 else 0.0
            else:
                if c < peak_fav_price:
                    peak_fav_price = c
                unrealized_pct = ((entry_price - c) / entry_price) * 100.0
                unrealized_dollars = (entry_price - c) * point_val * qty
                trail_dd_pct = ((c - peak_fav_price) / peak_fav_price) * 100.0 if peak_fav_price > 0 else 0.0

            # Evaluate Monthly PT/SL, PT, SL, Trail, MaxHold, MaxHoldInProfit, and Signal Exits strictly ON BAR CLOSE
            if has_monthly_limits and monthly_pt is not None and (month_realized_pnl + unrealized_dollars) >= monthly_pt:
                exit_reason = "MonthlyProfitTarget_BarClose"
                month_locked = True
            elif has_monthly_limits and monthly_sl is not None and (month_realized_pnl + unrealized_dollars) <= -monthly_sl:
                exit_reason = "MonthlyStopLoss_BarClose"
                month_locked = True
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
                i += 1
                continue

            i += 1
            continue

        # Flat on the same bar an exit filled at Open: evaluate entries on bar close
        if pos == 0 and i < n - 1 and not month_locked:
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
