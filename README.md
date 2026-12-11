# StratGen Skill — Portable AI Quant Research & Backtesting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![MCP Compatible](https://img.shields.io/badge/MCP-Gemini%20%7C%20Claude%20%7C%20OpenAI-purple.svg)](#quick-start-zero-desktop-install)

**StratGen Skill** is a portable, dynamic AI quantitative trading skill and MCP server for **Gemini (Antigravity / Gemini CLI)**, **Claude (Claude Code / Claude Desktop / Claude.ai)**, and **OpenAI (Codex CLI / ChatGPT / Agents SDK)**.

Run institutional-grade strategy research with **zero StratGen Desktop install**:
- **5 Chronological Pillars** enforced as strict pass/fail gates (Idea Generation → 1–2 Yr Backtest → 6–8 Yr Walk-Forward → 1,000-Sim OOS Monte Carlo → 6-Month Incubation / Blind 6-Month One-Shot Holdout).
- **Global Realism Defaults** baked into every run: **2 ticks slippage**, **\$4.00 round-trip commission**, and **exit on bar close** for Profit Target, Stop Loss, Trailing Stop, and signal exits.
- **Full Portfolio Lab** parity: Multi-strategy portfolios, Incubation PnL check, Portfolio Monte Carlo, Combined Equity Curves, Correlation Matrix, Parameter Heatmaps, Combine Long+Short, and **NinjaTrader 8 / TradeStation / Python** code export.
- **Fast Free Python Engine + Optional Pro Cloud (Tensor v2):** Run locally for free in vectorized Python/NumPy, or connect to **StratGen Cloud Pro** for the ultra-fast C# SIMD **Tensor v2 engine** and persistent cloud storage for multiple portfolios, backtests, walk-forwards, Monte Carlos, and correlations.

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

## The 5 Chronological Pillars

| Pillar | Window | Default Pass Gate |
|---|---|---|
| **1. Idea Generation** | Signal catalog / custom rules | Clean rule compilation & valid data |
| **2. Initial Backtest** | **1–2 years** | `Ret/DD > 2.0` and `Max DD <= 10%` of principal (or custom goal) |
| **3. Walk-Forward Analysis** | **6–8 years** *(excludes last 6 mo if using Pillar 5B)* | OOS `Ret/DD > 2.0` and `Max DD <= 10%` of principal (or custom goal) |
| **4. Monte Carlo** | **1,000 simulations** on WFO OOS trades only | Median `Ret/DD > 2.0` (or custom goal) |
| **5. Incubation / Blind Holdout** | **6 months** live sim OR **one-shot blind 6-month holdout** | Profitable holdout / sim parity → Live trading |

**Global Defaults:** `2 ticks` slippage · `\$4.00` round-trip commission · **Exit on bar close** (PT, SL, Trail, Signals).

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
