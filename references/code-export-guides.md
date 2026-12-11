# StratGen Multi-Platform Code Export Guides

## NinjaTrader 8 (`generate_ninjatrader_code`)
- Exports a clean NinjaScript C# `Strategy` class inheriting `NinjaTrader.NinjaScript.Strategies.Strategy`.
- Uses `Calculate = Calculate.OnBarClose` to match StratGen's Global Execution Rule (**exit on bar close**).
- Configures `Slippage = 2` ticks and `$4.00` round-trip commission metadata comments.
- Supports Long-only, Short-only, and Combined Long+Short (`combine_portfolio_long_short`) strategies.

## TradeStation EasyLanguage (`generate_tradestation_code`)
- Exports ready-to-compile EasyLanguage `.eld` / `.txt` strategy code with bar-close entry/exit orders, PT/SL/Trail inputs, and slippage/commission notes.

## Python / QuantConnect LEAN (`generate_python_code`)
- Exports standalone Python strategy code compatible with both local pandas/NumPy replay and QuantConnect LEAN `QCAlgorithm` structure.
