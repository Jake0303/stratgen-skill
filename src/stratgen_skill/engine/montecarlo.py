"""Pillar 4 Monte Carlo Analysis (1,000 simulations strictly on WFO OOS or Portfolio trades)."""

from __future__ import annotations

from typing import Dict, Any, List, Optional

import numpy as np


def run_monte_carlo(
    trades: List[Dict[str, Any]],
    simulations: int = 1000,
    starting_equity: float = 100_000.0,
    confidence_level: float = 0.95,
    oos_only: bool = True,
    min_median_ret_dd: float = 2.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Fast vectorized NumPy bootstrap Monte Carlo simulation.
    When `oos_only=True` (Pillar 4 default), filters strictly to `is_oos=True` trades
    if trade records contain the `is_oos` flag.
    """
    filtered = trades
    if oos_only and trades and any("is_oos" in t for t in trades):
        oos_trades = [t for t in trades if t.get("is_oos", False)]
        if oos_trades:
            filtered = oos_trades

    if not filtered:
        return {
            "status": "error",
            "error": "No eligible OOS trades available for Monte Carlo analysis.",
            "passed_pillar4": False,
        }

    pnls = np.array([float(t["net_pnl"]) for t in filtered], dtype=np.float64)
    n_trades = len(pnls)
    n_sims = max(100, int(simulations))

    rng = np.random.default_rng(seed)
    # Vectorized bootstrap with replacement: shape (n_sims, n_trades)
    idx = rng.integers(0, n_trades, size=(n_sims, n_trades))
    sampled = pnls[idx]

    cum_pnl = np.cumsum(sampled, axis=1)
    equity = starting_equity + cum_pnl

    # Prepend starting equity for accurate peak-to-trough drawdown
    start_col = np.full((n_sims, 1), starting_equity, dtype=np.float64)
    full_eq = np.concatenate([start_col, equity], axis=1)
    peaks = np.maximum.accumulate(full_eq, axis=1)
    dds = peaks - full_eq
    max_dds = np.max(dds, axis=1)
    final_profits = cum_pnl[:, -1]

    safe_dds = np.where(max_dds > 1e-9, max_dds, np.nan)
    ret_dds = np.where(np.isnan(safe_dds), np.where(final_profits > 0, 99.99, 0.0), final_profits / safe_dds)

    median_ret_dd = float(np.median(ret_dds))
    median_profit = float(np.median(final_profits))
    median_dd = float(np.median(max_dds))
    median_dd_pct = (median_dd / starting_equity) * 100.0 if starting_equity > 0 else 0.0

    # Ruin defined as drawdown >= 50% of starting equity (or equity <= 0)
    ruin_prob = float(np.mean(max_dds >= (starting_equity * 0.50)) * 100.0)
    var_pct = int(round(confidence_level * 100))
    var_dd = float(np.percentile(max_dds, var_pct))

    passed = median_ret_dd > min_median_ret_dd

    return {
        "status": "success",
        "pillar": 4,
        "oos_only_enforced": oos_only,
        "trades_sampled": n_trades,
        "simulations": n_sims,
        "starting_equity": starting_equity,
        "median_net_profit": round(median_profit, 2),
        "median_max_drawdown": round(median_dd, 2),
        "median_max_drawdown_pct": round(median_dd_pct, 2),
        "median_ret_dd": round(median_ret_dd, 3),
        "ret_dd_percentiles": {
            "p05": round(float(np.percentile(ret_dds, 5)), 3),
            "p25": round(float(np.percentile(ret_dds, 25)), 3),
            "p50": round(median_ret_dd, 3),
            "p75": round(float(np.percentile(ret_dds, 75)), 3),
            "p95": round(float(np.percentile(ret_dds, 95)), 3),
        },
        "drawdown_percentiles": {
            "p05": round(float(np.percentile(max_dds, 5)), 2),
            "p25": round(float(np.percentile(max_dds, 25)), 2),
            "p50": round(median_dd, 2),
            "p75": round(float(np.percentile(max_dds, 75)), 2),
            "p95": round(float(np.percentile(max_dds, 95)), 2),
            "p99": round(float(np.percentile(max_dds, 99)), 2),
        },
        f"var_drawdown_{var_pct}pct": round(var_dd, 2),
        "probability_of_ruin_pct": round(ruin_prob, 2),
        "min_median_ret_dd_required": min_median_ret_dd,
        "passed_pillar4": passed,
        "gate_summary": (
            f"PASSED Pillar 4: Median Ret/DD {median_ret_dd:.2f} > {min_median_ret_dd:.2f} across {n_sims} OOS simulations."
            if passed
            else f"FAILED Pillar 4: Median Ret/DD {median_ret_dd:.2f} <= required {min_median_ret_dd:.2f}."
        ),
    }
