# StratGen Signal Catalog & Rule Expression Syntax

## Supported Price Fields & Crossover Helpers
- **Current Bar:** `Open`, `High`, `Low`, `Close`, `Volume`, `Typical`, `Median`, `Weighted`
- **Prior Bar (Shift 1):** `PrevOpen1`, `PrevHigh1`, `PrevLow1`, `PrevClose1`, `PrevVolume1`
- **Selectable Price Source in Indicators:** Pass any price series as first or last argument, e.g., `RSI(Low, 14)`, `RSI(14, Low)`, `SMA(Low, 20)`, `VWAP(Low)`.
- **Crossovers:** `CrossAbove(a, b)`, `CrossBelow(a, b)`
- **Directional Mirroring:** Pass `auto_mirror_short=true` in `run_backtest` / `run_walkforward_analysis` to automatically mirror Long rules (`KeltnerUpper` ↔ `KeltnerLower`, `CrossAbove` ↔ `CrossBelow`, `High` ↔ `Low`, `>` ↔ `<`) for `Side: Both`.

## Supported Native Indicators (Vectorized Engine)
- **Moving Averages:** `SMA(period)`, `EMA(period)`, `WMA(period)`, `HMA(period)`, `ZLEMA(period)`
- **Oscillators:** `RSI(period)`, `MACD(fast, slow, signal)`, `MOM(period)`, `ROC(period)`, `STOCH_K(period)`
- **Volatility & Bands:** `ATR(period)`, `ChoppinessIndex(period)`, `KeltnerUpper(period, mult)`, `KeltnerLower(period, mult)`, `BB_UPPER(period, mult)`, `BB_MID(period)`, `BB_LOWER(period, mult)`, `DONCHIAN_HIGH(period)`, `DONCHIAN_LOW(period)`, `ZSCORE(period)`
- **Volume & Session Flow:** `VWAP()` (intraday session VWAP resetting daily, or `VWAP(Low)` / `VWAP(period)`), `VROC(period, smooth)`
- **Regression & Forecast:** `LinearRegression(period)` (aliases `LinReg`, `MLR`), `TimeSeriesForecast(period, forecast=1)` (aliases `TSF`, `Forecast`), `LinearRegressionSlope(period)` (alias `LRS`)

## Rule Expression Examples
- **Intraday ES Low-Price 2-Rule Entry:** `(ChoppinessIndex(14) < 50) && (Low > VWAP(Low))`
- **Intraday RSI + VROC on Low Prices:** `(RSI(Low, 14) < 35) && (VROC(14) > 10)`
- **Z-Score Mean Reversion Long:** `ZSCORE(20) < -2.0 and Close > SMA(200)`
- **Z-Score Mean Reversion Exit:** `ZSCORE(20) >= 0.0`
- **Trend Breakout Long:** `Close > DONCHIAN_HIGH(20) and RSI(14) > 55`
- **Moving Average Cross Long:** `EMA(12) > EMA(26) and Close > SMA(100)`
- **C#-style operators (`&&`, `||`, `!`)** are automatically normalized to Python boolean logic so expressions work seamlessly across both Local Python Mode and Cloud Tensor v2 / Roslyn Mode.
