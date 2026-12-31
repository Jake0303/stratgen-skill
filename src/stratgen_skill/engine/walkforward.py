"""Pillar 3 Rolling Walk-Forward Analysis (6-8 yrs) with p1/p2 entry & %/$ SL/PT optimization + Pillar 5B Anti-Leakage Holdout."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings, get_instrument_spec
from stratgen_skill.engine.backtester import (
    TradeRecord,
    _parse_session_close_hhmm,
    compute_performance_metrics,
    prepare_backtest_context,
    run_bar_close_backtest,
)
from stratgen_skill.engine.indicators import evaluate_rule, mirror_rule_to_short

__all__ = ["run_walkforward", "replay_single_position_long_short"]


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
                "selected_daily_stop_loss_dollars": float(getattr(cfg, "daily_stop_loss_dollars", None) or 0.0),
                "selected_daily_profit_target_dollars": float(getattr(cfg, "daily_profit_target_dollars", None) or 0.0),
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
    rule_templates = {
        "long_entry": long_entry_expr,
        "short_entry": short_entry_expr,
        "long_exit": long_exit_expr,
        "short_exit": short_exit_expr,
    }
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
        "p1_grid": list(p1_grid) if p1_grid else None,
        "p2_grid": list(p2_grid) if p2_grid else None,
        "rule_templates": rule_templates,
        "locked_final_params": {
            "risk_mode": "currency" if use_currency else "percent",
            "stop_loss_pct": None if use_currency else fin_sl,
            "profit_target_pct": None if use_currency else fin_pt,
            "stop_loss_dollars": fin_sl if use_currency else None,
            "profit_target_dollars": fin_pt if use_currency else None,
            "trailing_stop_pct": cfg.trailing_stop_pct,
            "trailing_stop_dollars": cfg.trailing_stop_dollars,
            "max_hold_bars": cfg.max_hold_bars,
            "max_hold_bars_in_profit": cfg.max_hold_bars_in_profit,
            "monthly_stop_loss_dollars": fin_msl,
            "monthly_profit_target_dollars": fin_mpt,
            "daily_stop_loss_dollars": getattr(cfg, "daily_stop_loss_dollars", None),
            "daily_profit_target_dollars": getattr(cfg, "daily_profit_target_dollars", None),
            "periodic_profit_target_pct": getattr(cfg, "periodic_profit_target_pct", None),
            "periodic_stop_loss_pct": getattr(cfg, "periodic_stop_loss_pct", None),
            "periodic_risk_period": getattr(cfg, "periodic_risk_period", "Monthly"),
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


def _date_to_ymd(date_val: Optional[Any]) -> int:
    """Convert a date string or Timestamp into integer YYYYMMDD (0 if empty)."""
    if not date_val:
        return 0
    ts = pd.Timestamp(date_val)
    return int(ts.year * 10000 + ts.month * 100 + ts.day)


def _resolve_wf_window_idx(
    bar_ymd: int,
    starts: List[int],
    ends: List[int],
    wf_mode: bool,
) -> int:
    """Exact mirror of NinjaTrader 8 `ResolveWindowIndex` (HalfOpen boundary mode)."""
    if not starts:
        return -1
    if not wf_mode:
        return len(starts) - 1
    if bar_ymd < starts[0]:
        return -1
    for idx in range(len(starts)):
        if starts[idx] <= bar_ymd < ends[idx]:
            return idx
    return len(starts) - 1


def _extract_window_risk(win: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized numeric risk parameters from a WFO window summary dict."""
    risk_mode = str(win.get("risk_mode", "percent") or "percent").strip().lower()
    use_currency = risk_mode == "currency"
    sl_pct = float(win.get("selected_stop_loss_pct") or 0.0) if not use_currency else 0.0
    pt_pct = float(win.get("selected_profit_target_pct") or 0.0) if not use_currency else 0.0
    sl_usd = float(win.get("selected_stop_loss_dollars") or 0.0) if use_currency else 0.0
    pt_usd = float(win.get("selected_profit_target_dollars") or 0.0) if use_currency else 0.0
    tr_pct = float(win.get("selected_trailing_stop_pct") or 0.0)
    tr_usd = float(win.get("selected_trailing_stop_dollars") or 0.0)
    nb = int(win.get("selected_max_hold_bars") or 0)
    nbp = int(win.get("selected_max_hold_bars_in_profit") or 0)
    msl = float(win.get("selected_monthly_stop_loss_dollars") or 0.0)
    mpt = float(win.get("selected_monthly_profit_target_dollars") or 0.0)
    return {
        "sl_pct": abs(sl_pct) if sl_pct > 0.0 else 0.0,
        "pt_pct": abs(pt_pct) if pt_pct > 0.0 else 0.0,
        "sl_usd": abs(sl_usd) if sl_usd > 0.0 else 0.0,
        "pt_usd": abs(pt_usd) if pt_usd > 0.0 else 0.0,
        "tr_pct": abs(tr_pct) if tr_pct > 0.0 else 0.0,
        "tr_usd": abs(tr_usd) if tr_usd > 0.0 else 0.0,
        "nb": nb if nb > 0 else 0,
        "nbp": nbp if nbp > 0 else 0,
        "msl": abs(msl) if msl > 0.0 else 0.0,
        "mpt": abs(mpt) if mpt > 0.0 else 0.0,
    }


def replay_single_position_long_short(
    df: pd.DataFrame,
    symbol: str,
    long_windows: List[Dict[str, Any]],
    short_windows: List[Dict[str, Any]],
    settings: Optional[StratGenSettings] = None,
    custom_signals: Optional[Dict[str, str]] = None,
    wf_mode: bool = True,
    share_periodic_risk_across_sides: Optional[bool] = None,
    min_entry_date: Optional[str] = None,
    min_ret_dd_override: Optional[float] = None,
    max_dd_pct_override: Optional[float] = None,
    max_dd_dollars_override: Optional[float] = None,
    is_oos: bool = True,
) -> Dict[str, Any]:
    """
    Unified single-position bar-close replay over independent Long [L0..Ln] and Short [S0..Sn]
    schedules with 100% NinjaTrader 8 exported C# parity:
      - Only enters when Flat (`enableReversals = false`, Long priority if both fire on same bar)
      - Exact bar-close exit priority:
          WF Window End -> Session Close -> Monthly PT/SL -> SL -> PT -> Trail -> NBars -> NBarsProfit -> Signal Exit
      - Exact `sharePeriodicRiskAcrossSides` logic matching `generate_ninjatrader8_code`
      - Supports both full Walk-Forward OOS schedule replay (`wf_mode=True`) and locked final-window
        Blind Holdout replay (`wf_mode=False`, `min_entry_date=holdout_start_date`).
    """
    cfg = deepcopy(settings or StratGenSettings())
    spec = get_instrument_spec(symbol)
    df_sorted = df.sort_values("Date").reset_index(drop=True)
    ctx = prepare_backtest_context(df_sorted)
    n = int(ctx["n"])
    if n < 2:
        empty_metrics = compute_performance_metrics(
            trades=[],
            principal_account_size=cfg.principal_account_size,
            min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
            max_dd_pct_of_principal=(
                max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
            ),
            max_dd_dollars=max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None),
            df=df_sorted,
            symbol=spec.symbol,
        )
        return {"trades": [], "metrics": empty_metrics}

    opens = ctx["opens"]
    closes = ctx["closes"]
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

    periodic_period_str = str(getattr(cfg, "periodic_risk_period", "Monthly") or "Monthly").strip().lower()
    if periodic_period_str == "daily":
        bar_period_keys = bar_day_keys
        pt_period_reason = "DailyProfitTarget_BarClose"
        sl_period_reason = "DailyStopLoss_BarClose"
    elif periodic_period_str == "weekly":
        bar_period_keys = bar_weeks
        pt_period_reason = "WeeklyProfitTarget_BarClose"
        sl_period_reason = "WeeklyStopLoss_BarClose"
    else:
        bar_period_keys = bar_months
        pt_period_reason = "MonthlyProfitTarget_BarClose"
        sl_period_reason = "MonthlyStopLoss_BarClose"

    if share_periodic_risk_across_sides is None:
        share_periodic_risk = not bool(long_windows and short_windows)
    else:
        share_periodic_risk = bool(share_periodic_risk_across_sides)

    slip_price_delta = cfg.slippage_ticks * spec.tick_size
    qty = max(1, int(cfg.contracts))
    point_val = spec.point_value
    pv_qty = point_val * qty
    slip_cost_const = (2.0 * slip_price_delta) * pv_qty
    commission_const = cfg.round_trip_commission * qty
    min_entry_ymd = _date_to_ymd(min_entry_date)

    # Precompute unique indicator signal arrays once across the full DataFrame (including warmup)
    sig_cache: Dict[str, np.ndarray] = {}
    zeros_arr = np.zeros(n, dtype=bool)

    def _get_sig(expr: Optional[str]) -> np.ndarray:
        if not expr:
            return zeros_arr
        if expr not in sig_cache:
            sig_cache[expr] = np.asarray(evaluate_rule(df_sorted, expr, custom_signals), dtype=bool)
        return sig_cache[expr]

    start_l: List[int] = []
    end_l: List[int] = []
    risk_l: List[Dict[str, Any]] = []
    long_entry_sigs: List[np.ndarray] = []
    long_exit_sigs: List[np.ndarray] = []
    for idx, w in enumerate(long_windows):
        start_l.append(_date_to_ymd(w.get("oos_start")))
        end_l.append(99991231 if idx == len(long_windows) - 1 else _date_to_ymd(w.get("oos_end")))
        risk_l.append(_extract_window_risk(w))
        long_entry_sigs.append(_get_sig(w.get("selected_long_entry")))
        long_exit_sigs.append(_get_sig(w.get("selected_long_exit")))

    start_s: List[int] = []
    end_s: List[int] = []
    risk_s: List[Dict[str, Any]] = []
    short_entry_sigs: List[np.ndarray] = []
    short_exit_sigs: List[np.ndarray] = []
    for idx, w in enumerate(short_windows):
        start_s.append(_date_to_ymd(w.get("oos_start")))
        end_s.append(99991231 if idx == len(short_windows) - 1 else _date_to_ymd(w.get("oos_end")))
        risk_s.append(_extract_window_risk(w))
        short_entry_sigs.append(_get_sig(w.get("selected_short_entry")))
        short_exit_sigs.append(_get_sig(w.get("selected_short_exit")))

    oos_start_l = start_l[0] if start_l else 99991231
    oos_start_s = start_s[0] if start_s else 99991231

    trades: List[TradeRecord] = []
    pos = 0
    entry_idx = -1
    raw_entry_price = 0.0
    entry_price = 0.0
    peak_fav_price = 0.0
    pending_entry = 0
    pending_exit_reason = ""
    active_long = -1
    active_short = -1

    cur_period_key = int(bar_period_keys[0])
    period_realized_long = 0.0
    period_realized_short = 0.0
    period_locked_long = False
    period_locked_short = False

    def _record_close(close_bar_idx: int, raw_exit_px: float, reason: str) -> None:
        nonlocal pos, entry_idx, period_realized_long, period_realized_short
        exit_fill = (raw_exit_px - slip_price_delta) if pos == 1 else (raw_exit_px + slip_price_delta)
        raw_points = (raw_exit_px - raw_entry_price) if pos == 1 else (raw_entry_price - raw_exit_px)
        gross_pnl = raw_points * pv_qty
        net_pnl = gross_pnl - slip_cost_const - commission_const
        if pos == 1:
            period_realized_long += net_pnl
        else:
            period_realized_short += net_pnl

        if entry_idx >= 0 and int(bar_day_keys[entry_idx]) >= min_entry_ymd:
            bh = max(1, close_bar_idx - entry_idx)
            trades.append(
                TradeRecord(
                    symbol=spec.symbol,
                    side="Long" if pos == 1 else "Short",
                    entry_time=pd.Timestamp(raw_ts[entry_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                    exit_time=pd.Timestamp(raw_ts[close_bar_idx]).strftime("%Y-%m-%d %H:%M:%S"),
                    entry_price=round(float(entry_price), 6),
                    exit_price=round(float(exit_fill), 6),
                    qty=qty,
                    gross_pnl=round(float(gross_pnl), 2),
                    slippage_cost=round(float(slip_cost_const), 2),
                    commission=round(float(commission_const), 2),
                    net_pnl=round(float(net_pnl), 2),
                    exit_reason=reason,
                    bars_held=bh,
                    is_oos=is_oos,
                )
            )
        pos = 0
        entry_idx = -1

    for i in range(1, n):
        o = float(opens[i])
        c = float(closes[i])
        bar_ymd = int(bar_day_keys[i])

        # 0. Reset monthly/periodic PnL & lockout on period rollover
        p_key = int(bar_period_keys[i])
        if p_key != cur_period_key:
            cur_period_key = p_key
            period_realized_long = 0.0
            period_realized_short = 0.0
            period_locked_long = False
            period_locked_short = False

        # 1. Execute orders submitted on prior bar close at current bar Open
        if pending_exit_reason and pos != 0:
            _record_close(i, o, pending_exit_reason)
            pending_exit_reason = ""

        if pending_entry != 0 and pos == 0:
            if use_session_close and int(bar_hhmm[i]) >= close_hhmm:
                pending_entry = 0
            elif (pending_entry == 1 and period_locked_long) or (pending_entry == -1 and period_locked_short):
                pending_entry = 0
            else:
                pos = pending_entry
                entry_idx = i
                raw_entry_price = o
                entry_price = (o + slip_price_delta) if pos == 1 else (o - slip_price_delta)
                peak_fav_price = entry_price
                pending_entry = 0

        # 2. Match NT8 walk-forward semantics: flatten at window boundary (HalfOpen: d >= end)
        window_flattened = False
        if wf_mode:
            if pos == 1 and active_long >= 0 and bar_ymd >= end_l[active_long]:
                if i < n - 1:
                    pending_exit_reason = "WFWindowEnd_BarClose"
                else:
                    _record_close(i, c, "WFWindowEnd_BarClose")
                window_flattened = True
            elif pos == -1 and active_short >= 0 and bar_ymd >= end_s[active_short]:
                if i < n - 1:
                    pending_exit_reason = "WFWindowEnd_BarClose"
                else:
                    _record_close(i, c, "WFWindowEnd_BarClose")
                window_flattened = True

        active_long = _resolve_wf_window_idx(bar_ymd, start_l, end_l, wf_mode)
        active_short = _resolve_wf_window_idx(bar_ymd, start_s, end_s, wf_mode)
        if window_flattened:
            continue

        # 3. Resolve active Long / Short risk parameters and update realized periodic lockouts
        rl = risk_l[active_long] if active_long >= 0 else None
        rs = risk_s[active_short] if active_short >= 0 else None
        mpt_l = rl["mpt"] if rl else 0.0
        msl_l = rl["msl"] if rl else 0.0
        mpt_s = rs["mpt"] if rs else 0.0
        msl_s = rs["msl"] if rs else 0.0

        if share_periodic_risk:
            shared_realized = period_realized_long + period_realized_short
            shared_mpt = mpt_l if active_long >= 0 else mpt_s
            shared_msl = msl_l if active_long >= 0 else msl_s
            if shared_mpt > 0.0 and shared_realized >= shared_mpt:
                period_locked_long = True
                period_locked_short = True
            if shared_msl > 0.0 and shared_realized <= -shared_msl:
                period_locked_long = True
                period_locked_short = True
        else:
            if mpt_l > 0.0 and period_realized_long >= mpt_l:
                period_locked_long = True
            if msl_l > 0.0 and period_realized_long <= -msl_l:
                period_locked_long = True
            if mpt_s > 0.0 and period_realized_short >= mpt_s:
                period_locked_short = True
            if msl_s > 0.0 and period_realized_short <= -msl_s:
                period_locked_short = True

        # 4. Intraday session close flatten
        at_session_close = use_session_close and (
            int(bar_hhmm[i]) >= close_hhmm or (i < n - 1 and int(bar_day_keys[i + 1]) != bar_ymd)
        )
        if at_session_close:
            if pos != 0:
                _record_close(i, c, "SessionClose_BarClose")
            continue

        # 5. Evaluate exits strictly ON BAR CLOSE (exact NT8 priority)
        if pos == 1:
            if c > peak_fav_price:
                peak_fav_price = c
            unrealized_pct = ((c - entry_price) / entry_price) * 100.0 if entry_price > 0.0 else 0.0
            unrealized_usd = (c - entry_price) * pv_qty
            trail_dd_pct = ((peak_fav_price - c) / peak_fav_price) * 100.0 if peak_fav_price > 0.0 else 0.0
            trail_dd_usd = (peak_fav_price - c) * pv_qty
            bars_held = (i - entry_idx) + 1
            base_realized = (period_realized_long + period_realized_short) if share_periodic_risk else period_realized_long
            total_month_pnl = base_realized + unrealized_usd

            exit_reason = ""
            if mpt_l > 0.0 and total_month_pnl >= mpt_l:
                period_locked_long = True
                if share_periodic_risk:
                    period_locked_short = True
                exit_reason = pt_period_reason
            elif msl_l > 0.0 and total_month_pnl <= -msl_l:
                period_locked_long = True
                if share_periodic_risk:
                    period_locked_short = True
                exit_reason = sl_period_reason
            elif rl and rl["sl_pct"] > 0.0 and unrealized_pct <= -rl["sl_pct"]:
                exit_reason = "StopLoss_BarClose"
            elif rl and rl["sl_usd"] > 0.0 and unrealized_usd <= -rl["sl_usd"]:
                exit_reason = "StopLossDollars_BarClose"
            elif rl and rl["pt_pct"] > 0.0 and unrealized_pct >= rl["pt_pct"]:
                exit_reason = "ProfitTarget_BarClose"
            elif rl and rl["pt_usd"] > 0.0 and unrealized_usd >= rl["pt_usd"]:
                exit_reason = "ProfitTargetDollars_BarClose"
            elif rl and rl["tr_pct"] > 0.0 and trail_dd_pct >= rl["tr_pct"]:
                exit_reason = "TrailingStop_BarClose"
            elif rl and rl["tr_usd"] > 0.0 and trail_dd_usd >= rl["tr_usd"]:
                exit_reason = "TrailingStopDollars_BarClose"
            elif rl and rl["nb"] > 0 and bars_held >= rl["nb"]:
                exit_reason = "MaxHoldBars_BarClose"
            elif rl and rl["nbp"] > 0 and bars_held >= rl["nbp"] and unrealized_usd > 0.0:
                exit_reason = "MaxHoldBarsProfit_BarClose"
            elif active_long >= 0 and bool(long_exit_sigs[active_long][i]):
                exit_reason = "SignalExit_BarClose"

            if exit_reason:
                if i < n - 1:
                    pending_exit_reason = exit_reason
                else:
                    _record_close(i, c, exit_reason)
                continue
            if i == n - 1:
                _record_close(i, c, "EndOfData_BarClose")
            continue

        elif pos == -1:
            if c < peak_fav_price:
                peak_fav_price = c
            unrealized_pct = ((entry_price - c) / entry_price) * 100.0 if entry_price > 0.0 else 0.0
            unrealized_usd = (entry_price - c) * pv_qty
            trail_dd_pct = ((c - peak_fav_price) / peak_fav_price) * 100.0 if peak_fav_price > 0.0 else 0.0
            trail_dd_usd = (c - peak_fav_price) * pv_qty
            bars_held = (i - entry_idx) + 1
            base_realized = (period_realized_long + period_realized_short) if share_periodic_risk else period_realized_short
            total_month_pnl = base_realized + unrealized_usd

            exit_reason = ""
            if mpt_s > 0.0 and total_month_pnl >= mpt_s:
                period_locked_short = True
                if share_periodic_risk:
                    period_locked_long = True
                exit_reason = pt_period_reason
            elif msl_s > 0.0 and total_month_pnl <= -msl_s:
                period_locked_short = True
                if share_periodic_risk:
                    period_locked_long = True
                exit_reason = sl_period_reason
            elif rs and rs["sl_pct"] > 0.0 and unrealized_pct <= -rs["sl_pct"]:
                exit_reason = "StopLoss_BarClose"
            elif rs and rs["sl_usd"] > 0.0 and unrealized_usd <= -rs["sl_usd"]:
                exit_reason = "StopLossDollars_BarClose"
            elif rs and rs["pt_pct"] > 0.0 and unrealized_pct >= rs["pt_pct"]:
                exit_reason = "ProfitTarget_BarClose"
            elif rs and rs["pt_usd"] > 0.0 and unrealized_usd >= rs["pt_usd"]:
                exit_reason = "ProfitTargetDollars_BarClose"
            elif rs and rs["tr_pct"] > 0.0 and trail_dd_pct >= rs["tr_pct"]:
                exit_reason = "TrailingStop_BarClose"
            elif rs and rs["tr_usd"] > 0.0 and trail_dd_usd >= rs["tr_usd"]:
                exit_reason = "TrailingStopDollars_BarClose"
            elif rs and rs["nb"] > 0 and bars_held >= rs["nb"]:
                exit_reason = "MaxHoldBars_BarClose"
            elif rs and rs["nbp"] > 0 and bars_held >= rs["nbp"] and unrealized_usd > 0.0:
                exit_reason = "MaxHoldBarsProfit_BarClose"
            elif active_short >= 0 and bool(short_exit_sigs[active_short][i]):
                exit_reason = "SignalExit_BarClose"

            if exit_reason:
                if i < n - 1:
                    pending_exit_reason = exit_reason
                else:
                    _record_close(i, c, exit_reason)
                continue
            if i == n - 1:
                _record_close(i, c, "EndOfData_BarClose")
            continue

        # 6. Flat (`pos == 0`): evaluate entries strictly ON BAR CLOSE (`enableReversals = false`)
        if i < n - 1:
            can_enter_long = (not wf_mode or (active_long >= 0 and bar_ymd >= oos_start_l)) and not period_locked_long
            can_enter_short = (not wf_mode or (active_short >= 0 and bar_ymd >= oos_start_s)) and not period_locked_short
            if can_enter_long and active_long >= 0 and bool(long_entry_sigs[active_long][i]):
                pending_entry = 1
            elif can_enter_short and active_short >= 0 and bool(short_entry_sigs[active_short][i]):
                pending_entry = -1

    metrics = compute_performance_metrics(
        trades=trades,
        principal_account_size=cfg.principal_account_size,
        min_ret_dd=min_ret_dd_override if min_ret_dd_override is not None else cfg.min_ret_dd,
        max_dd_pct_of_principal=(
            max_dd_pct_override if max_dd_pct_override is not None else cfg.max_dd_pct_of_principal
        ),
        max_dd_dollars=max_dd_dollars_override if max_dd_dollars_override is not None else getattr(cfg, "max_dd_dollars", None),
        df=df_sorted,
        symbol=spec.symbol,
    )
    return {
        "trades": [t.to_dict() for t in trades],
        "metrics": metrics,
        "share_periodic_risk_across_sides": share_periodic_risk,
    }
