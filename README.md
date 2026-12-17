# StratGen AI Backtesting and Quant Research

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
/goal Build a Long & Short swing walk-forward trading strategy using the stratgen-skill

## 1. Configuration
- **Strategy Name:** "C:\Users\Jacob\Documents\NinjaTrader 8\bin\Custom\Strategies\Artemis2\NQTR.cs"
- **Data File:**"C:\Users\Jacob\Desktop\NQ720.csv"
- **Bar Type:** 720-minute bars only (do NOT resample)
- **Session Flat Time:** swing no exit on session close
- **NT8 Reference Format:** "C:\Users\Jacob\Desktop\walkforwardcodereference.txt"

### 3-Way Date Windows (Edit Here Only)
- **IS Discovery Start (`IS_START`):** `2013-01-01`
- **IS Discovery End (`IS_END`):** `2015-12-31`
- **OOS Walk-Forward Start (`OOS_START`):** `2016-01-01`
- **Final Blind Holdout (`RESERVE_HOLDOUT_MONTHS`):** `6` months (strictly excluded from WFO via `reserve_blind_holdout_months = 6`; sets `OOS_END = data_end - 6 months`)
- **Walk-Forward Cadence:** Yearly rolling OOS (`365` days OOS, trained strictly on prior `365` days IS; pass `start_date = IS_START` to StratGen WFO so Window 1 trains on `IS_START..IS_END` and Window 1 OOS begins on `OOS_START`)

## 2. Strategy Rules
- **Direction Requirement:** **Long + Short (L + S) ONLY** (do NOT test Long-Only or Short-Only candidates). Test **both symmetric/mirrored L + S signals and asymmetric L + S signals** (including both `Joint` and `Separate L+S` walk-forward modes).
- **Long Entry:** Trend Following (buy a breakout or pullback from a breakout)max 2 simple conditions available in StratGen. Range/test `p1` and/or `p2` per walk-forward window.
- **Short Entry:** Trend Following (short a selloff or pullback from a selloff) max 2 simple conditions available in StratGen. Range/test `p1` and/or `p2` per walk-forward window.
- **Exits:** Trail Stop test `$2,500` to `$4,500`, Profit Target test `$8,000` to `$10,000`Range/test exits per walk-forward window.
- **Execution:**
  - Position size: 1 contract
  - Slippage: 2 ticks per side (verify exact instrument `tick_size` & `point_value` before discovery)
  - Commissions: Included ($4 RT)
  - Exit on bar close (`Calculate.OnBarClose`)
  - Parity: Generate verbatim NinjaTrader 8 C# code matching StratGen backtest results

## 3. Strict Zero-Peeking, One-Way Gate & Anti-Overfitting Protocol
1. **Double Vault Lock:** Lock BOTH `OOS_START–OOS_END` AND the final `RESERVE_HOLDOUT_MONTHS` blind holdout during all rule discovery, feature selection, and grid design.
2. **Deep IS-Only Discovery & Full 100-Candidate Frozen Pre-Registration Manifest:**
   - Perform ALL discovery strictly on `IS_START–IS_END` using `stratgen-skill` (`discover_strategies` across all major signal families — Moving Averages, Bands/Channels, Oscillators, Mean Reversion/Volatility, Regression/Forecast, Price Action — plus `run_backtest` side-balance and parameter-plateau verification).
   - Before running **any** OOS walk-forward, output and save a **Frozen Pre-Registration Manifest** containing **all `MAX_OOS_TRIALS = 100`** unique L + S candidates (do NOT stop short with a smaller manifest like 30–40), ordered `#1` to `#100` strictly by IS robustness (IS Ret/DD, positive IS contribution on both Long and Short sides, parameter plateau stability, IS trade frequency `>= 20` trades, and low degrees of freedom).
   - Ensure the 100 pre-registered candidates systematically span:
     - **Symmetric/mirrored L + S** (`~50` candidates) AND **asymmetric L + S** (`~50` candidates, e.g., Trend/Breakout Long + Mean-Reversion/Breakdown Short, Pullback Long + Momentum/Volatility Breakdown Short)
     - Both **`Separate L+S`** (`run_separate_long_short_walkforward`) and **`Joint`** (`run_walkforward_analysis`) walk-forward modes
     - Both **dollar-fixed** (`sl_dollars_grid` / `pt_dollars_grid`) and **tight percentage-scaled** (`sl_grid` / `pt_grid`) exit grids, plus **simple indicator-exit** variants and **tighter drawdown-capped** SL/monthly-SL variants
   - Each manifest entry (`#1` through `#100`) MUST freeze: exact Long rule, exact Short rule, optional exit rules, exact `p1_grid`/`p2_grid`, exact SL/PT (and optional monthly SL/PT) grid, and WFO mode (`Joint` or `Separate L+S`).
3. **One-Way Gate (No Feedback Snooping):**
   - The moment OOS Trial `#1` runs, **IS discovery is permanently closed**.
   - You are **STRICTLY FORBIDDEN** from: (a) running more IS scans after seeing any OOS result, (b) creating new rule variants or expanding grids after seeing OOS results, (c) mixing a Long leg from one OOS trial with a Short leg from another, or (d) re-ordering the manifest.
   - Execute the frozen manifest strictly in order `#1 → #2 → ... → #100`. Stop at the **first** candidate that passes all OOS WFO + Monte Carlo criteria.
   - If all `100` pre-registered candidates fail, **STOP and report NO PASSING STRATEGY** (do not exceed `MAX_OOS_TRIALS`).
4. **One-Shot Sealed Blind Holdout (`RESERVE_HOLDOUT_MONTHS`):**
   - Run `run_blind_holdout_backtest` **EXACTLY ONCE** on the single winning strategy using its final locked WFO parameters (zero re-optimization).
   - If the blind holdout fails, **STOP and report the failure honestly**—never go back to pick another candidate.
5. **Mandatory Audit & Proof of Work:**
   - Report IS discovery metrics, the full 100-candidate Frozen Pre-Registration Manifest, every OOS trial (`1..N` out of `100`), full OOS WFO metrics + 1,000-sim OOS Monte Carlo, the 1-shot Blind Holdout result, and a causality audit proving `0` IS/OOS date overlaps and `0` post-OOS manifest modifications.

## 4. Success Criteria
### A. OOS Walk-Forward (`OOS_START–OOS_END`) & Monte Carlo
- **Net Profit:** > $75,000
- **Return to Drawdown:** > 2.0 (and 1,000-sim OOS Monte Carlo Median Ret/DD > 2.0)
- **Max Drawdown:** < $30,000
- **Sample Size & Concentration:** >= 80 OOS trades (or >= 8 trades/year) and no single trade > 35% of total Net Profit
- **Side Contribution:** Both Long and Short sides must contribute positively

### B. 1-Shot Final Blind Holdout (Last `RESERVE_HOLDOUT_MONTHS`)
- **Net Profit:** > $0 (positive expectancy on untouched data)
- **Max Drawdown:** < $30,000

### C. Verification
- Verbatim StratGen NinjaTrader 8 C# strategy compiled with 0 errors against NT8 assemblies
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

**See sampledata.csv for ideal data formatting to import for your backtesting stratgen-skill**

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
