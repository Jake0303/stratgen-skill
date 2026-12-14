Intraday NQ Gap Reversal Strategy
```
/boost Using the `stratgen` skill, build a Long & Short intraday walk-forward trading strategy and export verbatim NinjaTrader 8 C# code with exact StratGen backtest parity.

## 1. Configuration
- **Strategy Name:** `A1IntradayNQGapRev`
- **Symbol / Data:** `NQ1` (use imported `NQ1` dataset via `get_imported_data_symbols`; if missing, stop and ask before substituting)
- **Bar Type:** 1-minute RTH bars only (do NOT resample)
- **Session Flat Time:** Intraday only — always exit/flat by 3:30 PM EST (`exit_on_session_close = true`, `session_close_time = "15:30"`)
- **Target Export Platform:** NinjaTrader 8 C# (export verbatim via `generate_ninjatrader_code` — never hand-write strategy code)

### Date Windows (Edit Here Only)
- **IS Discovery Start (`IS_START`):** `2013-01-01`
- **IS Discovery End (`IS_END`):** `2015-12-31`
- **OOS Walk-Forward Start (`OOS_START`):** `2016-01-01`
- **OOS Walk-Forward End (`OOS_END`):** `today`
- **Walk-Forward Cadence:** Yearly rolling OOS (`is_days = 1095`, `oos_days = 365`, `reserve_blind_holdout_months = 0`)

## 2. Strategy Rules & Execution
- **Long Entry:** Mean Reversion after a gap down / below previous day, max 2 simple conditions using native StratGen signals (`get_available_signals`). Optimize `p1_grid` and/or `p2_grid` per walk-forward window.
- **Short Entry:** Mean Reversion after a gap up / above previous day, max 2 simple conditions using native StratGen signals (`get_available_signals`). Optimize `p1_grid` and/or `p2_grid` per walk-forward window.
- **Exits:**
  - Regular `$` Stop Loss grid: `$1,000` to `$2,500` (`sl_dollars_grid`)
  - Regular `$` Profit Target grid: `$1,000` to `$3,000` (`pt_dollars_grid`)
  - Range/test both per walk-forward window, plus 3:30 PM EST session close (`exit_on_session_close = true`). No indicator exits, no trailing stop, and no N-bars exit.
- **Global Execution Defaults (Enforce via `update_stratgen_settings`):**
  - Position size: `1` contract
  - Slippage: `2` ticks per execution (`slippage_ticks = 2.0`)
  - Commission: `$4.00` round-trip (`round_trip_commission = 4.0`)
  - Exit execution: Exit on bar close (`exit_on_bar_close = true`)

## 3. Strict 5-Pillar Zero-Peeking & Anti-Overfitting Protocol
1. **Pillar 1 — Setup & Rule Validation:** Apply global execution settings, verify `NQ1` 1-minute RTH coverage, inspect native gap/mean-reversion signals, and validate rule syntax (`compile_strategy_rules`).
2. **OOS Vault:** Lock `OOS_START–OOS_END` during all rule discovery and feature selection. Do NOT inspect, print, or rank any candidate's `OOS_START–OOS_END` performance while designing.
3. **Pillar 2 — In-Sample Discovery (`IS_START–IS_END` Only):** Run discovery (`discover_strategies` / `run_backtest`) strictly on `IS_START–IS_END`. Pre-register the top simple candidate rule families based ONLY on `IS_START–IS_END` robustness, parameter stability, and low degrees of freedom.
4. **Pillar 3 — Strict Rolling Walk-Forward (`OOS_START–OOS_END`):** Run yearly rolling WFO (`is_days = 1095`, `oos_days = 365`) via `run_top_n_walkforward` / `run_walkforward_analysis` with `auto_retry_separate_long_short = true` (use Mode 4 `run_separate_long_short_walkforward` + `combine_portfolio_long_short` if combined `Both` fails or to optimize Long and Short schedules independently per window).
5. **Transparent Retries:** If a pre-registered candidate fails the OOS goals, move to the next pre-registered `IS_START–IS_END` candidate and log every attempt transparently. Never tune rules by inspecting `OOS_START–OOS_END` equity curves or trade lists.
6. **Pillar 4 — Mandatory 1,000-Sim OOS Monte Carlo & Charts:** Run `run_monte_carlo_analysis(simulations = 1000, oos_only = true)` on the stitched WFO OOS ledger, and generate interactive `generate_equity_chart(source = "walkforward")` and `generate_monte_carlo_chart` visualizations.
7. **Pillar 5 — Portfolio & Verbatim Code Export:** Add passing Long, Short, and Combined L+S strategies to the Portfolio (`manage_portfolio`) and export verbatim NinjaTrader 8 C# code via `generate_ninjatrader_code`.

## 4. OOS Success Criteria (`OOS_START–OOS_END` Walk-Forward)
- **Net Profit:** `> $50,000`
- **Return to Drawdown (`Ret/DD`):** `> 2.0` (both WFO OOS and 1,000-sim OOS Monte Carlo Median)
- **Max Drawdown:** `< $25,000` (`max_dd_dollars = 25000`)
- **Side Contribution:** Both Long and Short sides must contribute positively (or be clearly documented)
- **Reporting:** Display full institutional metrics for both `IS_START–IS_END` discovery and `OOS_START–OOS_END` WFO (Net PnL, Trades, Win Rate, Profit Factor, Avg Trade, Closed & Open Max DD, Ret/DD, Sharpe, Sortino, CAGR, Calmar, Commissions & Slippage, Long vs. Short PnL, Extremes, DD Recovery Time, Win/Loss Streaks, per-window OOS parameters/PnL, parameter stability, Monte Carlo medians, and total attempt count) plus the verbatim NinjaTrader 8 C# export.
```
