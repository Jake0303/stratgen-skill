# StratGen Signal Catalog & Rule Expression Syntax

## Supported Price Fields
`Open`, `High`, `Low`, `Close`, `Volume`

## Supported Native Indicators (Vectorized Engine)
- **Moving Averages:** `SMA(period)`, `EMA(period)`, `WMA(period)`, `HMA(period)`, `ZLEMA(period)`
- **Oscillators:** `RSI(period)`, `MACD(fast, slow, signal)`, `MOM(period)`, `ROC(period)`, `STOCH_K(period)`, `ADX(period)`
- **Volatility & Bands:** `ATR(period)`, `BB_UPPER(period, mult)`, `BB_MID(period)`, `BB_LOWER(period, mult)`, `DONCHIAN_HIGH(period)`, `DONCHIAN_LOW(period)`, `ZSCORE(period)`

## Rule Expression Examples
- **Z-Score Mean Reversion Long:** `ZSCORE(20) < -2.0 and Close > SMA(200)`
- **Z-Score Mean Reversion Exit:** `ZSCORE(20) >= 0.0`
- **Trend Breakout Long:** `Close > DONCHIAN_HIGH(20) and RSI(14) > 55`
- **Moving Average Cross Long:** `EMA(12) > EMA(26) and Close > SMA(100)`
- **C#-style operators (`&&`, `||`, `!`)** are automatically normalized to Python boolean logic so expressions work seamlessly across both Local Python Mode and Cloud Tensor v2 / Roslyn Mode.
