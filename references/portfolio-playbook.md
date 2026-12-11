# StratGen Portfolio Lab Playbook (Desktop Parity)

StratGen Skill supports all 12 StratGenV3 Desktop Portfolio capabilities:

1. **Summary / Load / Save / Add / Remove / Clear / Rename** (`get_portfolio_summary`, `manage_portfolio`)
2. **Build Multi-Asset Portfolio** (`build_strategy_portfolio`) — evaluates and adds strategies across multiple symbols.
3. **Incubation PnL Check** (`check_portfolio_incubation`) — computes `Incub PnL` and `Incub %` since each strategy's `Added On` date (Pillar 5A tracking).
4. **Portfolio Monte Carlo** (`run_monte_carlo_analysis(scope="portfolio", simulations=1000)`) — bootstraps the combined portfolio trade ledger.
5. **Combined Equity Curve** (`get_portfolio_equity_curve`) — computes combined portfolio equity, drawdown curve, and optional HTML chart export.
6. **Correlation Matrix** (`run_correlation_analysis`) — pairwise Pearson correlation on `DailyPnL` (recommended) or `EquityCurve`. Aim for pairwise `DailyPnL` correlations `< 0.35`.
7. **Parameter Heatmap** (`get_parameter_heatmap`) — 2D sensitivity matrix across any two parameters (e.g., `stop_loss_pct` vs. `profit_target_pct` or `fast_period` vs. `slow_period`) to verify broad parameter plateaus.
8. **Combine Long + Short** (`combine_portfolio_long_short`) — merges an independently validated Long strategy and Short strategy into a single unified Long+Short portfolio strategy & exportable code artifact.
9. **Multi-Platform Code Export** (`generate_ninjatrader_code`, `generate_tradestation_code`, `generate_python_code`) and **Trade Ledger Export** (`export_trades`).

> **Cloud Pro Advantage:** Local Free mode stores portfolios in a single local JSON directory. StratGen Cloud Pro (`stratgen-skill login`) stores unlimited named portfolios, backtests, walk-forwards, Monte Carlos, and correlations in PostgreSQL + S3 so you can compare across sessions and devices.
