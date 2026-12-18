"""Pillar 3 Rolling Walk-Forward Analysis (6-8 yrs) with p1/p2 entry & %/$ SL/PT optimization + Pillar 5B Anti-Leakage Holdout."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import (
    TradeRecord,
    compute_performance_metrics,
    prepare_backtest_context,
    run_bar_close_backtest,
)
from stratgen_skill.engine.indicators import evaluate_rule, mirror_rule_to_short

__all__ = ["run_walkforward"]


def _format_rule_template(expr: Optional[str], p1: Optional[Any], p2: Optional[Any]) -> Optional[str]:
    """Substitute `{p1}` and `{p2}` placeholders in a rule template (safe no-op if absent)."""
    if not expr:
        return expr
    out = expr
    if p1 is not None:
        out = out.replace("{p1}", str(p1))
    if p2 is not None:
        out = out.replace("{p2}", str(p2))
    return out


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
    is_days: Optional[int] = None,
    oos_days: Optional[int] = None,
    start_date: Optional[str] = None,
    auto_mirror_short: bool = False,
    reserve_blind_holdout_months: int = 6,
    sl_grid: Optional[List[float]] = None,
    pt_grid: Optional[List[float]] = None,
    sl_dollars_grid: Optional[List[float]] = None,
    pt_dollars_grid: Optional[List[float]] = None,
    monthly_sl_dollars_grid: Optional[List[float]] = None,
    monthly_pt_dollars_grid: Optional[List[float]] = None,
    disable_regular_sl: bool = False,
    disable_regular_pt: bool = False,
    p1_grid: Optional[List[Any]] = None,
    p2_grid: Optional[List[Any]] = None,
    min_ret_dd_override: Optional[float] = None,
    max_dd_pct_override: Optional[float] = None,
    max_dd_dollars_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Execute Pillar 3 rolling Walk-Forward Analysis.
    Supports:
      - Entry indicator parameter ranges `p1_grid` and `p2_grid` (substituting `{p1}` / `{p2}` per IS window)
      - Dollar Stop Loss / Profit Target grids (`sl_dollars_grid`, `pt_dollars_grid`) OR Percent grids (`sl_grid`, `pt_grid`)
      - Pillar 5B Anti-Leakage Blind 6-Month Holdout reservation (`reserve_blind_holdout_months`)
    """
    cfg = deepcopy(settings or StratGenSettings())
    if auto_mirror_short and not short_entry_expr and long_entry_expr:
        short_entry_expr = mirror_rule_to_short(long_entry_expr)
    if auto_mirror_short and not short_exit_expr and long_exit_expr:
        short_exit_expr = mirror_rule_to_short(long_exit_expr)

    df_sorted = df.sort_values("Date").reset_index(drop=True)
    if start_date:
        # Keep 60 warmup bars before start_date so indicators are warm on day 1
        start_ts = pd.Timestamp(start_date)
        mask = df_sorted["Date"] >= start_ts
        if mask.any():
            first_idx = int(mask.idxmax())
            df_sorted = df_sorted.iloc[max(0, first_idx - 60):].reset_index(drop=True)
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
    use_monthly_grid = bool(monthly_sl_dollars_grid or monthly_pt_dollars_grid)
    has_explicit_regular = bool(sl_dollars_grid or pt_dollars_grid or sl_grid or pt_grid)
    eff_disable_sl = bool(disable_regular_sl or (use_monthly_grid and not has_explicit_regular))
    eff_disable_pt = bool(disable_regular_pt or (use_monthly_grid and not has_explicit_regular))

    use_currency = bool(
        sl_dollars_grid
        or pt_dollars_grid
        or ((use_monthly_grid or bool(getattr(cfg, "trailing_stop_dollars", None))) and eff_disable_sl and eff_disable_pt)
    )
    if eff_disable_sl:
        sl_candidates: List[Optional[float]] = [None]
    elif use_currency:
        sl_candidates = [float(x) for x in (sl_dollars_grid or [3000.0, 4000.0, 5000.0])]
    else:
        sl_candidates = [float(x) for x in (sl_grid or [1.0, 1.5, 2.0])]

    if eff_disable_pt:
        pt_candidates: List[Optional[float]] = [None]
    elif use_currency:
        pt_candidates = [float(x) for x in (pt_dollars_grid or [3000.0, 4000.0, 5000.0])]
    else:
        pt_candidates = [float(x) for x in (pt_grid or [2.0, 3.0, 4.0])]

    msl_candidates: List[Optional[float]] = (
        [float(x) for x in monthly_sl_dollars_grid]
        if monthly_sl_dollars_grid
        else [getattr(cfg, "monthly_stop_loss_dollars", None)]
    )
    mpt_candidates: List[Optional[float]] = (
        [float(x) for x in monthly_pt_dollars_grid]
        if monthly_pt_dollars_grid
        else [getattr(cfg, "monthly_profit_target_dollars", None)]
    )

    p1_candidates: List[Any] = list(p1_grid) if p1_grid else [None]
    p2_candidates: List[Any] = list(p2_grid) if p2_grid else [None]

    # Build window index tuples: (is_start_idx, oos_start_idx, oos_end_idx)
    window_bounds: List[Tuple[int, int, int]] = []
    if is_days and oos_days:
        wfo_first_dt = pd.Timestamp(start_date) if start_date else pd.Timestamp(wfo_df["Date"].iloc[0])
        wfo_last_dt = pd.Timestamp(wfo_df["Date"].iloc[-1])
        cur_is_start = wfo_first_dt
        while True:
            cur_oos_start = cur_is_start + pd.Timedelta(days=int(is_days))
            if cur_oos_start >= wfo_last_dt:
                break
            cur_oos_end = min(cur_oos_start + pd.Timedelta(days=int(oos_days)), wfo_last_dt)
            is_mask = wfo_df["Date"] >= cur_is_start
            oos_mask = wfo_df["Date"] >= cur_oos_start
            end_mask = wfo_df["Date"] <= cur_oos_end
            if not is_mask.any() or not oos_mask.any() or not end_mask.any():
                break
            is_s_i = int(is_mask.idxmax())
            oos_s_i = int(oos_mask.idxmax())
            oos_e_i = int(end_mask[end_mask].index[-1]) + 1
            if oos_s_i - is_s_i >= 30 and oos_e_i - oos_s_i >= 10:
                window_bounds.append((is_s_i, oos_s_i, oos_e_i))
            cur_is_start = cur_is_start + pd.Timedelta(days=int(oos_days))
    else:
        # Bar-count rolling window sizing
        oos_len = max(40, int((n * (1.0 - in_sample_ratio)) / windows))
        is_len = max(100, int(oos_len * (in_sample_ratio / max(0.05, 1.0 - in_sample_ratio))))
        if is_len + oos_len * windows > n:
            step = max(30, (n - 100) // windows)
            oos_len = step
            is_len = max(80, n - oos_len * windows)
        for w in range(windows):
            oos_end = n - (windows - 1 - w) * oos_len
            oos_start = max(is_len, oos_end - oos_len)
            is_start = max(0, oos_start - is_len)
            if oos_end - oos_start >= 20 and oos_start - is_start >= 40:
                window_bounds.append((is_start, oos_start, oos_end))

    all_oos_trades: List[TradeRecord] = []
    window_summaries: List[Dict[str, Any]] = []
    last_best: Tuple[Optional[float], Optional[float], Any, Any, Optional[float], Optional[float]] = (
        sl_candidates[0],
        pt_candidates[0],
        p1_candidates[0],
        p2_candidates[0],
        msl_candidates[0],
        mpt_candidates[0],
    )

    for w, (is_start, oos_start, oos_end) in enumerate(window_bounds):
        is_warmup_start = max(0, is_start - 250)
        is_slice = wfo_df.iloc[is_warmup_start:oos_start].reset_index(drop=True)
        is_min_entry_idx = is_start - is_warmup_start
        is_start_dt = pd.Timestamp(wfo_df["Date"].iloc[is_start])
        warmup_start = max(0, oos_start - 250)
        oos_slice_with_warmup = wfo_df.iloc[warmup_start:oos_end].reset_index(drop=True)
        oos_start_dt = pd.Timestamp(wfo_df["Date"].iloc[oos_start])

        best_score = (-1e9, -1e9)
        best_tuple = last_best

        eff_max_dd_dollars = max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None)
        n_is = len(is_slice)
        is_ctx = prepare_backtest_context(is_slice)

        for p1 in p1_candidates:
            for p2 in p2_candidates:
                l_ent = _format_rule_template(long_entry_expr, p1, p2)
                s_ent = _format_rule_template(short_entry_expr, p1, p2)
                l_ext = _format_rule_template(long_exit_expr, p1, p2)
                s_ext = _format_rule_template(short_exit_expr, p1, p2)

                precomp = {
                    "long_entries": evaluate_rule(is_slice, l_ent, custom_signals) if l_ent else np.zeros(n_is, dtype=bool),
                    "short_entries": evaluate_rule(is_slice, s_ent, custom_signals) if s_ent else np.zeros(n_is, dtype=bool),
                    "long_exits": evaluate_rule(is_slice, l_ext, custom_signals) if l_ext else np.zeros(n_is, dtype=bool),
                    "short_exits": evaluate_rule(is_slice, s_ext, custom_signals) if s_ext else np.zeros(n_is, dtype=bool),
                }

                for sl in sl_candidates:
                    for pt in pt_candidates:
                        for msl in msl_candidates:
                            for mpt in mpt_candidates:
                                trial_cfg = deepcopy(cfg)
                                if use_currency:
                                    trial_cfg.stop_loss_pct = None
                                    trial_cfg.profit_target_pct = None
                                    trial_cfg.stop_loss_dollars = sl
                                    trial_cfg.profit_target_dollars = pt
                                else:
                                    trial_cfg.stop_loss_dollars = None
                                    trial_cfg.profit_target_dollars = None
                                    trial_cfg.stop_loss_pct = sl
                                    trial_cfg.profit_target_pct = pt
                                trial_cfg.monthly_stop_loss_dollars = msl
                                trial_cfg.monthly_profit_target_dollars = mpt

                                res = run_bar_close_backtest(
                                    df=is_slice,
                                    symbol=symbol,
                                    long_entry_expr=l_ent,
                                    short_entry_expr=s_ent,
                                    long_exit_expr=l_ext,
                                    short_exit_expr=s_ext,
                                    settings=trial_cfg,
                                    custom_signals=custom_signals,
                                    is_oos=False,
                                    min_ret_dd_override=min_ret_dd_override,
                                    max_dd_pct_override=max_dd_pct_override,
                                    max_dd_dollars_override=eff_max_dd_dollars,
                                    precomputed_signals=precomp,
                                    precomputed_context=is_ctx,
                                    metrics_only=True,
                                    min_entry_idx=is_min_entry_idx,
                                )
                                m = res["metrics"]
                                score = (m["ret_dd"], m["net_profit"]) if m["trades_count"] >= 2 else (-999.0, -1e9)
                                if score > best_score:
                                    best_score = score
                                    best_tuple = (sl, pt, p1, p2, msl, mpt)

        last_best = best_tuple
        sel_sl, sel_pt, sel_p1, sel_p2, sel_msl, sel_mpt = best_tuple
        sel_long_entry = _format_rule_template(long_entry_expr, sel_p1, sel_p2)
        sel_short_entry = _format_rule_template(short_entry_expr, sel_p1, sel_p2)
        sel_long_exit = _format_rule_template(long_exit_expr, sel_p1, sel_p2)
        sel_short_exit = _format_rule_template(short_exit_expr, sel_p1, sel_p2)

        oos_cfg = deepcopy(cfg)
        if use_currency:
            oos_cfg.stop_loss_pct = None
            oos_cfg.profit_target_pct = None
            oos_cfg.stop_loss_dollars = sel_sl
            oos_cfg.profit_target_dollars = sel_pt
        else:
            oos_cfg.stop_loss_dollars = None
            oos_cfg.profit_target_dollars = None
            oos_cfg.stop_loss_pct = sel_sl
            oos_cfg.profit_target_pct = sel_pt
        oos_cfg.monthly_stop_loss_dollars = sel_msl
        oos_cfg.monthly_profit_target_dollars = sel_mpt

        oos_res = run_bar_close_backtest(
            df=oos_slice_with_warmup,
            symbol=symbol,
            long_entry_expr=sel_long_entry,
            short_entry_expr=sel_short_entry,
            long_exit_expr=sel_long_exit,
            short_exit_expr=sel_short_exit,
            settings=oos_cfg,
            custom_signals=custom_signals,
            is_oos=True,
        )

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
            max_dd_dollars=eff_max_dd_dollars,
            df=oos_slice_with_warmup,
            symbol=symbol,
        )
        window_summaries.append(
            {
                "window": w + 1,
                "is_start": str(wfo_df["Date"].iloc[is_start])[:10],
                "is_end": str(wfo_df["Date"].iloc[oos_start - 1])[:10],
                "oos_start": oos_start_dt.strftime("%Y-%m-%d"),
                "oos_end": str(wfo_df["Date"].iloc[oos_end - 1])[:10],
                "risk_mode": "currency" if use_currency else "percent",
                "selected_stop_loss_pct": 0.0 if (use_currency or sel_sl is None) else sel_sl,
                "selected_profit_target_pct": 0.0 if (use_currency or sel_pt is None) else sel_pt,
                "selected_stop_loss_dollars": (sel_sl or 0.0) if use_currency else 0.0,
                "selected_profit_target_dollars": (sel_pt or 0.0) if use_currency else 0.0,
                "selected_trailing_stop_pct": float(cfg.trailing_stop_pct or 0.0),
                "selected_trailing_stop_dollars": float(cfg.trailing_stop_dollars or 0.0),
                "selected_max_hold_bars": int(cfg.max_hold_bars or 0),
                "selected_max_hold_bars_in_profit": int(cfg.max_hold_bars_in_profit or 0),
                "selected_monthly_stop_loss_dollars": float(sel_msl) if sel_msl is not None else 0.0,
                "selected_monthly_profit_target_dollars": float(sel_mpt) if sel_mpt is not None else 0.0,
                "selected_p1": sel_p1,
                "selected_p2": sel_p2,
                "selected_long_entry": sel_long_entry,
                "selected_short_entry": sel_short_entry,
                "selected_long_exit": sel_long_exit,
                "selected_short_exit": sel_short_exit,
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
        max_dd_dollars=max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None),
        df=wfo_df,
        symbol=symbol,
    )

    fin_sl, fin_pt, fin_p1, fin_p2, fin_msl, fin_mpt = last_best
    final_rules = {
        "long_entry": _format_rule_template(long_entry_expr, fin_p1, fin_p2),
        "short_entry": _format_rule_template(short_entry_expr, fin_p1, fin_p2),
        "long_exit": _format_rule_template(long_exit_expr, fin_p1, fin_p2),
        "short_exit": _format_rule_template(short_exit_expr, fin_p1, fin_p2),
    }

    return {
        "symbol": symbol.upper(),
        "pillar": 3,
        "wfo_start_date": str(wfo_df["Date"].iloc[0])[:10],
        "wfo_end_date": str(wfo_df["Date"].iloc[-1])[:10],
        "windows_completed": len(window_summaries),
        "risk_mode": "currency" if use_currency else "percent",
        "blind_holdout": holdout_info,
        "locked_final_params": {
            "risk_mode": "currency" if use_currency else "percent",
            "stop_loss_pct": None if use_currency else fin_sl,
            "profit_target_pct": None if use_currency else fin_pt,
            "stop_loss_dollars": fin_sl if use_currency else None,
            "profit_target_dollars": fin_pt if use_currency else None,
            "trailing_stop_pct": cfg.trailing_stop_pct,
            "trailing_stop_dollars": cfg.trailing_stop_dollars,
            "monthly_stop_loss_dollars": fin_msl,
            "monthly_profit_target_dollars": fin_mpt,
            "p1": fin_p1,
            "p2": fin_p2,
        },
        "global_rules_applied": {
            "slippage_ticks": cfg.slippage_ticks,
            "round_trip_commission": cfg.round_trip_commission,
            "exit_on_bar_close": cfg.exit_on_bar_close,
            "exit_on_session_close": bool(getattr(cfg, "exit_on_session_close", False)),
            "session_close_time": getattr(cfg, "session_close_time", "15:30") if getattr(cfg, "exit_on_session_close", False) else None,
        },
        "rules": final_rules,
        "oos_metrics": stitched_metrics,
        "windows": window_summaries,
        "oos_trades": [t.to_dict() for t in all_oos_trades],
    }
