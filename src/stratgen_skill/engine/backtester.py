"""Fast bar-close backtester enforcing StratGen Global Defaults and Pillar 2 pass gates."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.indicators import evaluate_rule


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


def compute_performance_metrics(
    trades: List[TradeRecord],
    principal_account_size: float = 100_000.0,
    min_ret_dd: float = 2.0,
    max_dd_pct_of_principal: float = 10.0,
) -> Dict[str, Any]:
    """Compute institutional metrics and evaluate StratGen Pillar 2/3 pass gates."""
    max_allowed_dd = principal_account_size * (max_dd_pct_of_principal / 100.0)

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
    if max_dd_pct > max_dd_pct_of_principal:
        gate_reasons.append(
            f"Max DD {max_dd_pct:.2f}% (${max_dd:,.2f}) > allowed {max_dd_pct_of_principal:.2f}% (${max_allowed_dd:,.2f})"
        )

    passed = len(gate_reasons) == 0
    if passed:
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
) -> Dict[str, Any]:
    """
    Execute a deterministic bar-close backtest enforcing Global Execution Rules:
    - Default 2 ticks slippage per side
    - Default $4.00 round-trip commission
    - Exit on bar close for PT, SL, Trail, max_hold_bars, and signal exits
    """
    cfg = settings or StratGenSettings()
    spec = get_instrument_spec(symbol)
    n = len(df)
    if n < 30:
        raise ValueError(f"Insufficient bars ({n}) for backtest on {symbol}.")

    long_entries = evaluate_rule(df, long_entry_expr, custom_signals) if long_entry_expr else np.zeros(n, dtype=bool)
    short_entries = evaluate_rule(df, short_entry_expr, custom_signals) if short_entry_expr else np.zeros(n, dtype=bool)
    long_exits = evaluate_rule(df, long_exit_expr, custom_signals) if long_exit_expr else np.zeros(n, dtype=bool)
    short_exits = evaluate_rule(df, short_exit_expr, custom_signals) if short_exit_expr else np.zeros(n, dtype=bool)

    dates = df["Date"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    opens = df["Open"].to_numpy(dtype=np.float64)
    closes = df["Close"].to_numpy(dtype=np.float64)

    slip_price_delta = cfg.slippage_ticks * spec.tick_size
    qty = max(1, int(cfg.contracts))
    point_val = spec.point_value

    trades: List[TradeRecord] = []
    pos = 0  # 0 flat, 1 long, -1 short
    entry_idx = 0
    raw_entry_price = 0.0
    entry_price = 0.0
    peak_fav_price = 0.0
    pending_entry = 0  # 0 none, 1 long, -1 short (submitted on bar i-1 close, fills on bar i open)
    pending_exit_reason: Optional[str] = None

    def _record_exit(exit_bar_idx: int, raw_exit_price: float, reason: str) -> None:
        exit_fill = raw_exit_price - slip_price_delta if pos == 1 else raw_exit_price + slip_price_delta
        raw_points = (raw_exit_price - raw_entry_price) if pos == 1 else (raw_entry_price - raw_exit_price)
        gross_pnl = raw_points * point_val * qty
        # Total slippage = entry slippage + exit slippage (cfg.slippage_ticks per side, NOT double-counted)
        slip_cost = (2.0 * slip_price_delta) * point_val * qty
        commission = cfg.round_trip_commission * qty
        net_pnl = gross_pnl - slip_cost - commission

        trades.append(
            TradeRecord(
                symbol=spec.symbol,
                side="Long" if pos == 1 else "Short",
                entry_time=str(dates[entry_idx]),
                exit_time=str(dates[exit_bar_idx]),
                entry_price=round(entry_price, 6),
                exit_price=round(exit_fill, 6),
                qty=qty,
                gross_pnl=round(gross_pnl, 2),
                slippage_cost=round(slip_cost, 2),
                commission=round(commission, 2),
                net_pnl=round(net_pnl, 2),
                exit_reason=reason,
                bars_held=max(1, exit_bar_idx - entry_idx),
                is_oos=is_oos,
            )
        )

    for i in range(1, n):
        o = opens[i]
        c = closes[i]

        # 1. Execute market orders submitted at prior bar close on current bar Open (NT8 Calculate.OnBarClose parity)
        if pending_exit_reason is not None and pos != 0:
            _record_exit(i, o, pending_exit_reason)
            pos = 0
            pending_exit_reason = None

        if pending_entry != 0 and pos == 0:
            pos = pending_entry
            entry_idx = i
            raw_entry_price = o
            entry_price = (o + slip_price_delta) if pos == 1 else (o - slip_price_delta)
            peak_fav_price = entry_price
            pending_entry = 0

        # 2. Evaluate exits / entries strictly ON BAR CLOSE (orders fill at next bar Open)
        if pos != 0:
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

            # Evaluate PT, SL, Trail, MaxHold, and Signal Exits strictly ON BAR CLOSE
            if cfg.stop_loss_pct is not None and unrealized_pct <= -abs(cfg.stop_loss_pct):
                exit_reason = "StopLoss_BarClose"
            elif cfg.stop_loss_dollars is not None and unrealized_dollars <= -abs(cfg.stop_loss_dollars):
                exit_reason = "StopLossDollars_BarClose"
            elif cfg.profit_target_pct is not None and unrealized_pct >= abs(cfg.profit_target_pct):
                exit_reason = "ProfitTarget_BarClose"
            elif cfg.profit_target_dollars is not None and unrealized_dollars >= abs(cfg.profit_target_dollars):
                exit_reason = "ProfitTargetDollars_BarClose"
            elif cfg.trailing_stop_pct is not None and trail_dd_pct >= abs(cfg.trailing_stop_pct):
                exit_reason = "TrailingStop_BarClose"
            elif cfg.max_hold_bars is not None and bars_held >= cfg.max_hold_bars:
                exit_reason = "MaxHoldBars_BarClose"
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
                continue

            if i == n - 1:
                _record_exit(i, c, "EndOfData_BarClose")
                pos = 0
                continue

        # Flat: evaluate entries on bar close (fills at next bar Open)
        if pos == 0 and i < n - 1:
            if long_entries[i]:
                pending_entry = 1
            elif short_entries[i]:
                pending_entry = -1

    metrics = compute_performance_metrics(
        trades=trades,
        principal_account_size=cfg.principal_account_size,
        min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
        max_dd_pct_of_principal=(
            max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
        ),
    )

    return {
        "symbol": spec.symbol,
        "start_date": str(dates[0])[:10],
        "end_date": str(dates[-1])[:10],
        "bars": n,
        "global_rules_applied": {
            "slippage_ticks": cfg.slippage_ticks,
            "round_trip_commission": cfg.round_trip_commission,
            "exit_on_bar_close": cfg.exit_on_bar_close,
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
