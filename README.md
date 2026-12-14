# StratGen Skill Portable AI Quant Research & Backtesting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![MCP Compatible](https://img.shields.io/badge/MCP-Gemini%20%7C%20Claude%20%7C%20OpenAI-purple.svg)](#quick-start-zero-desktop-install)

I've had my share of successes and failures in algo trading. This skill distills all those lessons so you don't make the same mistakes!

**StratGen** is a no-code skill focuses on build robust trading systems by avoiding overfitting with it's 5 pillars.

Works with ChatGPT, Codex, Claude, Gemini, Antigravity + any of your other favorite LLMs.

Run institutional-grade strategy research with **zero Desktop install**:
- **5 Chronological Pillars** enforced as strict pass/fail gates (Idea Generation → 1–2 Yr Backtest → 6–8 Yr Walk-Forward → 1,000-Sim OOS Monte Carlo → 6-Month Incubation / Blind 6-Month One-Shot Holdout).
- **Embedded visual charts** view backtest, walk-forward, correlation metrics directly in your favorite LLM. No download/install/friction required.
- **Global Realism Defaults** baked into every run: **2 ticks slippage**, **\$4.00 round-trip commission**, and **exit on bar close** for Profit Target, Stop Loss, Trailing Stop, and signal exits.
- **Full Portfolio Lab** parity: Multi-strategy portfolios, Incubation PnL check, Portfolio Monte Carlo, Combined Equity Curves, Correlation Matrix, Parameter Heatmaps, Combine Long+Short, and zero-placeholder live-ready code export for **NinjaTrader 8 C#**, **QuantConnect Python**, **TradeStation EasyLanguage**, and **MultiCharts PowerLanguage**.
- **Fast Free Python Engine + Optional Pro Cloud (Tensor v2):** Run locally for free in vectorized Python/NumPy for super-fast backteting, or connect to **StratGen Cloud Pro** for the ultra-fast C# SIMD **Tensor v2 engine** and persistent cloud storage for multiple portfolios, backtests, walk-forwards, Monte Carlos, and correlations.
  
![StratGen Skill](https://media2.giphy.com/media/v1.Y2lkPTc5MGI3NjExNGg2YWVuZDZ6a3U5a3ZmZTdxZTRxM2pjemtuNjM4OTRwZTY2bWt4MyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/vv7oATqD0GMA1kWM2B/giphy.gif)
---

## Quick Start (Zero Desktop Install)

### 1. Gemini (Antigravity / Gemini CLI)
```bash
git clone https://github.com/Jake0303/stratgen-skill.git
# Or register directly as an MCP server:
uvx stratgen-skill
```
Copy `SKILL.md` and `references/` into your `.gemini/skills/stratgen/` folder (or install via `.antigravity/plugin.json`).

### 2. Claude (Claude Code / Claude Desktop)
```bash
# Claude Code plugin / MCP registration:
claude mcp add stratgen -- uvx stratgen-skill
```
Or add to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "stratgen": {
      "command": "uvx",
      "args": ["stratgen-skill", "--profile", "all"]
    }
  }
}
```

### 3. OpenAI (Codex CLI / ChatGPT / Agents SDK)
```bash
codex mcp add stratgen -- uvx stratgen-skill
```
For ChatGPT Actions / Custom GPTs, import [`openai/openapi.yaml`](openai/openapi.yaml) pointing to `https://mcp.stratgen.ai`.

---

**Sample Prompts**
Nasdaq E-Mini Futures (NQ) Swing Trend Strategy
```
Use stratgen-skill on NQ 1440 Minute bars to find a Long + Short swing NQ strategy on 1440-minute bars:

- Initial search (2019–2020): 1 entry rule and 1 exit rule per side, only comparing High and Open against Keltner Channel Upper (mirrored Short on Low/Open vs Keltner Lower), $3,000–$5,000 SL and PT (step $1,000), no indicator/trail/N-bars/monthly exits, Ret/DD > 2.
- Walk-forward the top 3 strategies from 2019 through end of data (365 IS days / 365 OOS days, reserve_blind_holdout_months=0).
- Show the combined OOS aggregate metrics, animated Equity vs Buy & Hold chart, visual OHLCV trades chart, and 1,000-sim OOS Monte Carlo with median values and animated chart.
- If the walk-forward OOS Ret/DD > 2, export full Walk-Forward NinjaTrader 8 C# code to C:\Users\Jacob\Documents\NinjaTrader 8\bin\Custom\Strategies\ and stop there.
```
S&P500 E-Mini Futures (ES) Intraday Trend Strategy
```
Using stratgen, use my imported ES 1m dataset C:\Users\Jacob\AppData\Local\StratGen\Data\Server\ES1.csv

Find me a long/short intraday ES strategy on 1 minute bars using only ChoppinessIndex, VWAP, RSI, and VROC entry signals with Low prices and no indicator exits, a return to drawdown greater than 2, and max drawdown less than $25,000.

Test a $500 to $2,000 stop loss step $500 and a $500 to $3,000 profit target step $500, no trail stop, no n bars exit, no n bars profit exit, and no monthly pt or monthly sl. Set 2 entry rules, no indicator exits, exit on session close at 15:30, from 2013-01-01 through 2015-12-31 using discover_strategies (top 10).

Once complete, run continuous walk-forward via run_top_n_walkforward from 2013-01-01 to today with 1095d IS / 365d OOS (reserve_blind_holdout_months=0) for the top 10 strategies with auto_retry_separate_long_short=true and auto_generate_ninjatrader_code=true.

After walk-forward completes:
1. Run 1,000-simulation OOS Monte Carlo (run_monte_carlo_analysis with simulations=1000, oos_only=true) and report the Long Only / Short Only / Combined OOS summary plus Monte Carlo Median Net Profit, Median Max DD, and Median Ret/DD.
2. Generate and embed ALL THREE interactive charts inline in chat:
   - Walk-Forward Equity vs Buy & Hold (generate_equity_chart with source="walkforward", include_html=true)
   - Monte Carlo Fan Chart (generate_monte_carlo_chart with include_html=true)
   - OHLCV Trades Chart (generate_trades_chart with source="walkforward", include_html=true)
3. If the walk-forward (or separate Long + Short fallback) passed with OOS Ret/DD > 2 and Max DD < $25,000, save the verbatim NinjaTrader 8 C# strategy file directly to C:\Users\Jacob\Documents\NinjaTrader 8\bin\Custom\Strategies\<canonical_filename>.cs and report the saved file path, then stop there.
```
Gasoline Futures (RB) Forecast Strategy
```
Use the stratgen skill to find me a swing Energy strategy (RB) on 1440 minute (Daily) bars using Yahoo Finance data (RB=F).

Discovery (2019-01-01 through 2020-12-31):
- Entry signals: LinearRegression, TimeSeriesForecast (1 entry rule, no indicator exits)
- Monthly Stop Loss: $3,000 to $5,000 step $1,000
- Monthly Profit Target: $3,000 to $5,000 step $1,000
- Disable regular SL, regular PT, trailing stop, N-bars exit, and N-bars profit exit
- Swing mode (no intraday session-close flattening)
- Goal: Return to Drawdown > 2.0 (no Max DD % cap — use max_dd_pct = 100)

Walk-Forward Analysis:
- Walk-forward the top 10 discovered strategies from 2019-01-01 through today with 365 in-sample days and 365 out-of-sample days (sweeping the same $3,000–$5,000 step $1,000 monthly SL/PT grids, no regular SL/PT, no blind holdout reservation)
- Goal: OOS Return to Drawdown > 2.0 (max_dd_pct = 100)

Code Export:
- Once the walk-forward completes, if the winning strategy has OOS Return to Drawdown > 2.0, generate the Ninja code to my desktop. Chart trades, buy and hold compare and the monte carlo.
```
## The 5 Chronological Pillars

| Pillar | Window | Default Pass Gate |
|---|---|---|
| **1. Idea Generation** | Signal catalog / custom rules | Clean rule compilation & valid data |
| **2. Initial Backtest** | **1–2 years** | `Ret/DD > 2.0` and `Max DD <= 10%` of principal (or custom goal) |
| **3. Walk-Forward Analysis** | **6–8 years** *(excludes last 6 mo if using Pillar 5B)* | OOS `Ret/DD > 2.0` and `Max DD <= 10%` of principal (or custom goal) |
| **4. Monte Carlo** | **1,000 simulations** on WFO OOS trades only | Median `Ret/DD > 2.0` (or custom goal) |
| **5. Incubation / Blind Holdout** | **6 months** live sim OR **one-shot blind 6-month holdout** | Profitable holdout / sim parity → Live trading |

**Global Defaults:** `2 ticks` slippage · `$4.00` round-trip commission · **Exit on bar close** (PT, SL, Trail, Signals).

---

## Live-Ready 4-Platform Code Export (Backtest & Walk-Forward)

Once a strategy passes Pillars 1–5 (or is combined in the Portfolio Lab via `combine_portfolio_long_short`), StratGen's **AST-to-Platform Transpiler** generates zero-placeholder, tested strategy code ready to deploy live in either **`backtest`** or **`walkforward`** mode (embedding Pillar 3 OOS date-windowed parameter schedules automatically):

| Platform | Language / Format | MCP Tool | Key Live-Execution Parity Features |
|---|---|---|---|
| **NinjaTrader 8** | C# NinjaScript (`.cs`) | `generate_ninjatrader_code` | `Calculate.OnBarClose`, `Slippage = 2`, `IncludeCommission = true`, transpiled native indicators (`SMA`, `EMA`, `ZLEMA`, `RSI`, `MACD`, `Bollinger`, `StdDev` Z-Score, `ATR`, `Donchian`), bar-close PT/SL/Trail, and `ResolveWalkForwardParams(...)` OOS schedule |
| **QuantConnect LEAN** | Python `QCAlgorithm` (`.py`) | `generate_python_code` | Full `QCAlgorithm` class (syntax-verified via Python AST), custom 2-tick slippage & `$4` RT fee model, rolling indicator engine, bar-close `OnData` exits, and `self.wf_schedule` |
| **TradeStation** | EasyLanguage (`.els`) | `generate_tradestation_code` | Native EasyLanguage indicators (`Average`, `XAverage`, `RSI`, `BollingerBand`, `Highest`/`Lowest`, `StdDev` Z-Score), bar-close exits, and native `Date >= YYYMMDD` Walk-Forward schedule |
| **MultiCharts** | PowerLanguage (`.pla`) | `generate_multicharts_code` | Enforces `[IntrabarOrderGeneration = false];`, transpiled PowerLanguage indicators, bar-close exits, and Walk-Forward `Date` schedule |

---

## Free Historical Data Sources vs. StratGen Cloud Pro

Free users can pull real historical bars on demand (zero API keys required) or import their own CSVs, while **StratGen Cloud Pro** provides clean, continuous, back-adjusted multi-year intraday & daily institutional futures/equities datasets inside your Tensor v2 workers:

| Source / Tool | Assets Covered | Timeframes | Setup |
|---|---|---|---|
| **`fetch_yahoo_data`** | Futures proxies (`NQ=F`, `ES=F`, `CL=F`, `GC=F`), Equities/ETFs (`SPY`, `QQQ`, `AAPL`), Crypto (`BTC-USD`) | Daily (10–20+ yrs), `1h` (up to 730 days) | Zero API key (uses `yfinance` if installed, else built-in HTTP fallback) |
| **`fetch_stooq_data`** | Multi-decade US Equities, ETFs & Indices (`spy.us`, `qqq.us`, `^spx`, `^ndx`, `xauusd`) | Daily (10–30+ yrs) | Zero API key, stdlib HTTP |
| **`fetch_binance_crypto_data`** | Spot Crypto (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, etc.) | `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `Daily` | Zero API key (Binance public Vision API) |
| **`fetch_alpaca_data`** | **Nasdaq & NYSE Stocks/ETFs** (`SPY`, `QQQ`, `AAPL`, `NVDA`, etc.) back to 2016 | `1m`, `5m`, `15m`, `1h`, `Daily` | BYO free Alpaca paper key (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`) |
| **`fetch_databento_data`** | **Continuous CME Futures** (`NQ.c.0`, `ES.c.0`, `CL.c.0`, `GC.c.0` on `GLBX.MDP3`) | `1m`, `1h`, `Daily` | BYO `DATABENTO_API_KEY` (\$125 free starter credit covers years of 1m CME data) |
| **`fetch_lse_data`** | **Stocks (US/UK/CA/EU), FX, Crypto, Commodities, Futures, Indices & ETFs** via [London Strategic Edge (`lse-data`)](https://github.com/londonstrategicedge/lse-data) | `1s`–`30m`, `1h`, `4h`, `Daily`, `1w`, `1mo` | BYO free `LSE_API_KEY` (Global Markets Free: 10 yrs history & 50 GB/mo — [Pricing](https://www.londonstrategicedge.com/pricing)) |
| **`import_csv_data`** | Any symbol (NinjaTrader via [`StratGenDataPrinter.cs`](ninjatrader/StratGenDataPrinter.cs), TradeStation, TradingView, IBKR, Databento) | Any | Local CSV path |
| **StratGen Cloud Pro** | **Clean, continuous, back-adjusted multi-year intraday & daily CME Futures & Equities** | `1m`, `5m`, `15m`, `1h`, `Daily` | `stratgen-skill login` (Tensor v2 + Cloud Persistence) |

### Exporting Historical Data from NinjaTrader 8 (`StratGenDataPrinter`)

This repository includes the free NinjaTrader 8 export strategy **[`ninjatrader/StratGenDataPrinter.cs`](ninjatrader/StratGenDataPrinter.cs)**, which dumps clean OHLCV + Open Interest CSV files (`Time,Open,High,Low,Close,Volume,OpenInterest`) ready to load directly into `import_csv_data`.

1. **Install the strategy in NinjaTrader 8:**
   - Copy [`ninjatrader/StratGenDataPrinter.cs`](ninjatrader/StratGenDataPrinter.cs) into your NinjaTrader 8 strategies folder:
     ```text
     Documents\NinjaTrader 8\bin\Custom\Strategies\StratGenDataPrinter.cs
     ```
   - Open **NinjaTrader 8 → New → NinjaScript Editor**, press **F5** (Compile), and verify there are no compile errors.
2. **Run `StratGenDataPrinter` in Strategy Analyzer:**
   - Open **New → Strategy Analyzer** and select **Strategy: `StratGenDataPrinter`**.
   - Choose your **Instrument** (e.g., `NQ 06-26` or continuous `NQ ##-##`), **Data Series / Bar Size** (e.g., `1 Minute`, `5 Minute`, `60 Minute`, or `1 Day`), **Start Date / End Date**, and **Trading Hours**.
   - Configure the two strategy parameters:
     - **`File Name`** (default `Data`): Custom filename when exporting a single instrument — writes to `Desktop\<File Name>.csv`.
     - **`Bulk`** (default `false`): Set to `true` when exporting multiple instruments/timeframes — automatically names each file `Desktop\<Instrument><BarsPeriod>.csv` (e.g., `NQ1440.csv`, `ES5.csv`).
   - Click **Run**. When the backtest finishes, the CSV file is automatically written to your **Windows Desktop**.
3. **Import into `stratgen-skill`:**
   - Ask your AI assistant to import the exported CSV (or call `import_csv_data` directly):
     ```text
     Import C:\Users\<YourUser>\Desktop\NQ1440.csv as symbol NQ with timeframe Daily, then run Pillar 1–4 research.
     ```
   - `import_csv_data` automatically maps `Time,Open,High,Low,Close,Volume` into the local StratGen data registry (`~/.stratgen_skill/data/NQ_Daily.csv`) so every subsequent backtest, Walk-Forward, Monte Carlo, and chart uses your exact NinjaTrader 8 bars.

---

## Free Open-Source vs. StratGen Cloud Pro

| Feature | Free (Local Python Engine) | StratGen Cloud Pro |
|---|---|---|
| **Engine** | Fast Vectorized Python / NumPy | **Proprietary Tensor v2 C# SIMD Engine** (`.sgbars` v2) |
| **All 5 Pillars & Portfolio Tools** | Included (all 12 portfolio ops) | Included + Cloud Workers |
| **Saved Workspaces** | Single local JSON folder | **Save unlimited portfolios, backtests, WFOs, MCs & correlations in the cloud** |
| **Web / Mobile LLMs (Claude.ai / ChatGPT)** | Local CLI/Desktop only | **Remote MCP (`https://mcp.stratgen.ai/mcp`)** |
| **Data** | Bring-your-own CSV + synthetic samples | Curated multi-year historical data + BYO CSV upload |

Switch to Cloud Pro anytime without changing prompts:
```bash
stratgen-skill login --api-key YOUR_CLOUD_KEY
```

---

## Local Development & Tests

```bash
pip install -e ".[dev]"
pytest
```

## Disclaimer
StratGen Skill is for quantitative research and educational simulation only and does not constitute financial or investment advice.
