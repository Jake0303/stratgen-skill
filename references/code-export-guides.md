# StratGen 4-Platform Backtest & Walk-Forward Code Export Guides

All four exporters use StratGen's **AST-to-Platform Transpiler** (zero placeholder comments) and support both `mode="backtest"` and `mode="walkforward"` (automatically embedding Pillar 3 OOS date-windowed PT/SL parameter schedules when a Walk-Forward run is active).

## 1. NinjaTrader 8 (`generate_ninjatrader_code`)
- Exports a complete C# `NinjaTrader.NinjaScript.Strategies.Strategy` class in **exact StratGenV3 Desktop format** (`<sym><tf><side>_<yyyyMMdd_HHmmss_fff>_<6hex>.cs`, e.g., `nq1440LS_20261210_151806_711_076b6c.cs`).
- Includes header metadata & `Walk-Forward Windows (Long/Short)` (`Boundary Mode : HalfOpen`), `UseWalkForwardSchedule`, `OverrideAfterDate`, `LongTemplateWindowIndex` / `ShortTemplateWindowIndex`, full Long/Short PT/SL/Trail/NBars/Monthly PT & SL properties, `Calculate.OnBarClose`, `Slippage = 2.0`, `IncludeCommission = true`, `IncludeTradeHistoryInBacktest = true`, `MaximumBarsLookBack = MaximumBarsLookBack.Infinite`, and `State.Configure` HalfOpen window arrays.
- **Exact Bar-by-Bar Indicator Parity (`State.DataLoaded` + `CurrentBar == 0` warmup):** Whenever a strategy uses `ZLEMA`, `SuperTrend`, or `PSAR`, the exporter automatically emits stateful `Series<double>` parity helpers (`ParityZlemaState` with floor lag `(period - 1) / 2`, `ParitySuperTrendState` with recursive Wilder-ATR `alpha = 1.0 / period`, and `ParityPsarState`) initialized in `State.DataLoaded` and updated at the top of `OnBarUpdate()` from `CurrentBar == 0` (before `BarsRequiredToTrade`) so NinjaTrader 8 matches StratGen bar-for-bar (avoiding NT8's built-in `ZLEMA` ceiling-lag shift and stateless SuperTrend bugs).

> **Always Ask the User:** Before generating code, always ask whether they want the exported code in **NinjaTrader 8 C#**, **QuantConnect Python**, **TradeStation EasyLanguage**, **MultiCharts PowerLanguage**, or **Other**.

## 2. QuantConnect LEAN Python (`generate_python_code`)
- Exports a complete `QCAlgorithm` class (`.py`) with custom 2-tick `_StratGenSlippageModel`, `ConstantFeeModel` (`$2.00`/side = `$4.00` RT), rolling indicator engine (`SMA`, `EMA`, `WMA`, `ZLEMA`, `SUPERTREND`, `PSAR`, `RSI`, `MACD`, `ZSCORE`, `BB_*`, `DONCHIAN_*`, `ATR`, `MOM`, `ROC`, `STOCH_K`), and `OnData` bar-close exits.
- In `walkforward` mode, embeds `self.wf_schedule` + `self._resolve_wf_params(self.Time)`.

## 3. TradeStation EasyLanguage (`generate_tradestation_code`)
- Exports EasyLanguage strategy code (`.els`) with native `Average`, `XAverage`, `RSI`, `BollingerBand`, `Highest`, `Lowest`, `Iff(StdDev(...) > 0, ...)` transpilation and bar-close exits.
- In `walkforward` mode, emits native `Date >= YYYMMDD and Date <= YYYMMDD` window switches.

## 4. MultiCharts PowerLanguage (`generate_multicharts_code`)
- Exports PowerLanguage strategy code (`.pla`) with `[IntrabarOrderGeneration = false];` enforced at the top, full AST-transpiled indicator rules, bar-close exits, and Walk-Forward `Date` schedule.
