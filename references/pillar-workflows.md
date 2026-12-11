# StratGen 5-Pillar Quant Workflows & Anti-Leakage Protocol

## Global Execution Rules
Every simulation in Pillars 2, 3, and 5 must enforce:
- `slippage_ticks = 2.0` (2 ticks per side / fill realism)
- `round_trip_commission = 4.0` ($4.00 round-trip per contract/unit)
- `exit_on_bar_close = true` (Profit Target, Stop Loss, Trailing Stop, and indicator exits evaluated strictly at bar close)

## Pillar-by-Pillar Gate Checklist

### Pillar 1 — Idea Generation
- Call `get_available_signals` and `get_imported_data_symbols`.
- Confirm symbol, tick size, point value, principal account size (default `$100,000`), and any user custom pass criteria.
- Validate rules with `compile_strategy_rules` before running any backtest.

### Pillar 2 — Short-Window Backtest (1–2 Years)
- Run `run_backtest` on a recent **1–2 year** window (before the 6-month blind holdout if Pillar 5B is enabled).
- Pass criteria: `Ret/DD > 2.0` AND `Max DD <= 10%` of principal account size (or user custom goal).
- If failed, log why it failed and iterate in Pillar 1. Never push a failing Pillar 2 idea into Pillar 3.

### Pillar 3 — Rolling Walk-Forward Analysis (6–8 Years)
- Run `run_walkforward_analysis` over **6–8 years** (e.g., 6–10 rolling windows, 70% In-Sample / 30% Out-of-Sample).
- If using **Pillar 5B (Blind 6-Month Holdout)**, pass `reserve_blind_holdout_months = 6`. The engine automatically truncates Pillar 3's end date to `latest_bar_date - 6 months` and locks the holdout window.
- Pass criteria: Stitched OOS `Ret/DD > 2.0` AND OOS `Max DD <= 10%` of principal (or user custom goal).

### Pillar 4 — 1,000-Simulation OOS Monte Carlo
- Run `run_monte_carlo_analysis` with `simulations = 1000` and `oos_only = true`.
- Never include in-sample trades.
- Pass criteria: Median `Ret/DD > 2.0` (or user custom goal). Report 5th, 50th, 95th, and 99th percentile drawdown and Probability of Ruin.

### Pillar 5 — Incubation or One-Shot Blind Holdout
- **Path A (6-Month Live Sim Incubation):** Add strategy via `manage_portfolio(action="add")`, export code, and monitor live sim performance over 6 months with `check_portfolio_incubation`.
- **Path B (6-Month Blind One-Shot Holdout):** Run `run_blind_holdout_backtest` **once** on the locked final 6 months using the exact Pillar 3 WFO winning parameters. Re-running with tuned parameters on the holdout window is strictly prohibited (enforced by the engine's one-shot holdout lock). If profitable, export code and deploy live.
