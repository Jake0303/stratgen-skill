# StratGen 4-Platform Backtest & Walk-Forward Code Export Guides

All four exporters use StratGen's **AST-to-Platform Transpiler** (zero placeholder comments) and support both `mode="backtest"` and `mode="walkforward"` (automatically embedding Pillar 3 OOS date-windowed PT/SL parameter schedules when a Walk-Forward run is active).

## 1. NinjaTrader 8 (`generate_ninjatrader_code`)
- Exports a complete C# `NinjaTrader.NinjaScript.Strategies.Strategy` class (`.cs`).
- Enforces `Calculate = Calculate.OnBarClose`, `Slippage = 2`, `IncludeCommission = true`, and bar-close PT/SL/Trail/Signal exits.
- In `walkforward` mode, emits `ResolveWalkForwardParams(...)` switching `activeSlPct` / `activePtPct` per OOS `DateTime` window.

## 2. QuantConnect LEAN Python (`generate_python_code`)
- Exports a complete `QCAlgorithm` class (`.py`) with custom 2-tick `_StratGenSlippageModel`, `ConstantFeeModel` (`$2.00`/side = `$4.00` RT), rolling indicator engine (`SMA`, `EMA`, `WMA`, `ZLEMA`, `RSI`, `MACD`, `ZSCORE`, `BB_*`, `DONCHIAN_*`, `ATR`, `MOM`, `ROC`, `STOCH_K`), and `OnData` bar-close exits.
- In `walkforward` mode, embeds `self.wf_schedule` + `self._resolve_wf_params(self.Time)`.

## 3. TradeStation EasyLanguage (`generate_tradestation_code`)
- Exports EasyLanguage strategy code (`.els`) with native `Average`, `XAverage`, `RSI`, `BollingerBand`, `Highest`, `Lowest`, `Iff(StdDev(...) > 0, ...)` transpilation and bar-close exits.
- In `walkforward` mode, emits native `Date >= YYYMMDD and Date <= YYYMMDD` window switches.

## 4. MultiCharts PowerLanguage (`generate_multicharts_code`)
- Exports PowerLanguage strategy code (`.pla`) with `[IntrabarOrderGeneration = false];` enforced at the top, full AST-transpiled indicator rules, bar-close exits, and Walk-Forward `Date` schedule.
