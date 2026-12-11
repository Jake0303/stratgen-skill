"""Pillar 3 Rolling Walk-Forward Analysis (6-8 yrs) & Pillar 5B Anti-Leakage Blind 6-Month Holdout."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd

from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import (
    TradeRecord,
    compute_performance_metrics,
    run_bar_close_backtest,
)


def run_walkforward(
    df: pd.DataFrame,
    symbol: str,
    long_entry_expr: Optional[str],
    short_entry_expr: Optional[str] = None,
    long_exit_expr: Optional[str] = None,
    short_exit_expr: Optional[str] = None,
    settings: Optional[StratGenSettings] = None,
    custom_signals: Optional[Dict[str, str]] = None,
    windows: int = 6,
    in_sample_ratio: float = 0.70,
    reserve_blind_holdout_months: int = 6,
    sl_grid: Optional[List[float]] = None,
    pt_grid: Optional[List[float]] = None,
    min_ret_dd_override: Optional[float] = None,
    max_dd_pct_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Execute Pillar 3 rolling Walk-Forward Analysis over 6-8 years.
    When `reserve_blind_holdout_months > 0` (default 6), strictly excludes the final
    N months from WFO so Pillar 5B can run a clean one-shot blind holdout test.
    """
    cfg = deepcopy(settings or StratGenSettings())
    df_sorted = df.sort_values("Date").reset_index(drop=True)
    latest_date = pd.Timestamp(df_sorted["Date"].iloc[-1])

    holdout_info: Dict[str, Any] = {
        "reserved": False,
        "months": 0,
        "holdout_start_date": None,
        "holdout_end_date": None,
    }

    if reserve_blind_holdout_months > 0:
        holdout_cutoff = latest_date - pd.DateOffset(months=int(reserve_blind_holdout_months))
        wfo_df = df_sorted[df_sorted["Date"] < holdout_cutoff].reset_index(drop=True)
        holdout_info = {
            "reserved": True,
            "months": int(reserve_blind_holdout_months),
            "holdout_start_date": holdout_cutoff.strftime("%Y-%m-%d"),
            "holdout_end_date": latest_date.strftime("%Y-%m-%d"),
        }
    else:
        wfo_df = df_sorted

    n = len(wfo_df)
    if n < 200:
        raise ValueError(f"Insufficient bars ({n}) for Walk-Forward Analysis after holdout split.")

    windows = max(2, int(windows))
    sl_candidates = sl_grid or [1.0, 1.5, 2.0]
    pt_candidates = pt_grid or [2.0, 3.0, 4.0]

    # Anchored/rolling window sizing so OOS spans seamlessly across windows
    oos_len = max(40, int((n * (1.0 - in_sample_ratio)) / windows))
    is_len = max(100, int(oos_len * (in_sample_ratio / max(0.05, 1.0 - in_sample_ratio))))
    if is_len + oos_len * windows > n:
        step = max(30, (n - 100) // windows)
        oos_len = step
        is_len = max(80, n - oos_len * windows)

    all_oos_trades: List[TradeRecord] = []
    window_summaries: List[Dict[str, Any]] = []
    last_best_params: Tuple[float, float] = (
        cfg.stop_loss_pct or 1.5,
        cfg.profit_target_pct or 3.0,
    )

    for w in range(windows):
        oos_end = n - (windows - 1 - w) * oos_len
        oos_start = max(is_len, oos_end - oos_len)
        is_start = max(0, oos_start - is_len)
        if oos_end - oos_start < 20 or oos_start - is_start < 40:
            continue

        is_slice = wfo_df.iloc[is_start:oos_start].reset_index(drop=True)
        # Include warmup bars before OOS start so indicators are warm, then filter trades to OOS dates
        warmup_start = max(0, oos_start - 60)
        oos_slice_with_warmup = wfo_df.iloc[warmup_start:oos_end].reset_index(drop=True)
        oos_start_dt = pd.Timestamp(wfo_df["Date"].iloc[oos_start])

        best_score = -1e9
        best_pair = last_best_params

        for sl in sl_candidates:
            for pt in pt_candidates:
                trial_cfg = deepcopy(cfg)
                trial_cfg.stop_loss_pct = sl
                trial_cfg.profit_target_pct = pt
                res = run_bar_close_backtest(
                    df=is_slice,
                    symbol=symbol,
                    long_entry_expr=long_entry_expr,
                    short_entry_expr=short_entry_expr,
                    long_exit_expr=long_exit_expr,
                    short_exit_expr=short_exit_expr,
                    settings=trial_cfg,
                    custom_signals=custom_signals,
                    is_oos=False,
                )
                m = res["metrics"]
                # Favor positive Ret/DD with sufficient trade count
                score = m["ret_dd"] if m["trades_count"] >= 3 else -999.0
                if score > best_score:
                    best_score = score
                    best_pair = (sl, pt)

        last_best_params = best_pair
        oos_cfg = deepcopy(cfg)
        oos_cfg.stop_loss_pct = best_pair[0]
        oos_cfg.profit_target_pct = best_pair[1]
        oos_res = run_bar_close_backtest(
            df=oos_slice_with_warmup,
            symbol=symbol,
            long_entry_expr=long_entry_expr,
            short_entry_expr=short_entry_expr,
            long_exit_expr=long_exit_expr,
            short_exit_expr=short_exit_expr,
            settings=oos_cfg,
            custom_signals=custom_signals,
            is_oos=True,
        )

        # Keep only trades that entered inside the true OOS period
        win_oos_trades = [
            TradeRecord(**t)
            for t in oos_res["trades"]
            if pd.Timestamp(t["entry_time"]) >= oos_start_dt
        ]
        all_oos_trades.extend(win_oos_trades)

        win_metrics = compute_performance_metrics(
            trades=win_oos_trades,
            principal_account_size=cfg.principal_account_size,
            min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
            max_dd_pct_of_principal=(
                max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
            ),
        )
        window_summaries.append(
            {
                "window": w + 1,
                "is_start": str(wfo_df["Date"].iloc[is_start])[:10],
                "is_end": str(wfo_df["Date"].iloc[oos_start - 1])[:10],
                "oos_start": oos_start_dt.strftime("%Y-%m-%d"),
                "oos_end": str(wfo_df["Date"].iloc[oos_end - 1])[:10],
                "selected_stop_loss_pct": best_pair[0],
                "selected_profit_target_pct": best_pair[1],
                "oos_trades": win_metrics["trades_count"],
                "oos_net_profit": win_metrics["net_profit"],
                "oos_ret_dd": win_metrics["ret_dd"],
            }
        )

    stitched_metrics = compute_performance_metrics(
        trades=all_oos_trades,
        principal_account_size=cfg.principal_account_size,
        min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
        max_dd_pct_of_principal=(
            max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
        ),
    )

    return {
        "symbol": symbol.upper(),
        "pillar": 3,
        "wfo_start_date": str(wfo_df["Date"].iloc[0])[:10],
        "wfo_end_date": str(wfo_df["Date"].iloc[-1])[:10],
        "windows_completed": len(window_summaries),
        "blind_holdout": holdout_info,
        "locked_final_params": {
            "stop_loss_pct": last_best_params[0],
            "profit_target_pct": last_best_params[1],
        },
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
        "oos_metrics": stitched_metrics,
        "windows": window_summaries,
        "oos_trades": [t.to_dict() for t in all_oos_trades],
    }
