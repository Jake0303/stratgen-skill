# StratGen Signal Catalog & Rule Expression Syntax

## Supported Price Fields & Crossover Helpers
- **Current Bar:** `Open`, `High`, `Low`, `Close`, `Volume`
- **Prior Bar (Shift 1):** `PrevOpen1`, `PrevHigh1`, `PrevLow1`, `PrevClose1`, `PrevVolume1`
- **Crossovers:** `CrossAbove(a, b)`, `CrossBelow(a, b)`
- **Directional Mirroring:** Pass `auto_mirror_short=true` in `run_backtest` / `run_walkforward_analysis` to automatically mirror Long rules (`KeltnerUpper` ↔ `KeltnerLower`, `CrossAbove` ↔ `CrossBelow`, `High` ↔ `Low`, `>` ↔ `<`) for `Side: Both`.

## Supported Native Indicators (Vectorized Engine)
- **Moving Averages:** `SMA(period)`, `EMA(period)`, `WMA(period)`, `HMA(period)`, `ZLEMA(period)`
- **Oscillators:** `RSI(period)`, `MACD(fast, slow, signal)`, `MOM(period)`, `ROC(period)`, `STOCH_K(period)`, `ADX(period)`
- **Volatility & Bands:** `ATR(period)`, `KeltnerUpper(period, mult)`, `KeltnerLower(period, mult)`, `BB_UPPER(period, mult)`, `BB_MID(period)`, `BB_LOWER(period, mult)`, `DONCHIAN_HIGH(period)`, `DONCHIAN_LOW(period)`, `ZSCORE(period)`

## Rule Expression Examples
- **Z-Score Mean Reversion Long:** `ZSCORE(20) < -2.0 and Close > SMA(200)`
- **Z-Score Mean Reversion Exit:** `ZSCORE(20) >= 0.0`
- **Trend Breakout Long:** `Close > DONCHIAN_HIGH(20) and RSI(14) > 55`
- **Moving Average Cross Long:** `EMA(12) > EMA(26) and Close > SMA(100)`
- **C#-style operators (`&&`, `||`, `!`)** are automatically normalized to Python boolean logic so expressions work seamlessly across both Local Python Mode and Cloud Tensor v2 / Roslyn Mode.
