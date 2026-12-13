# StratGen Skill for OpenAI Codex CLI

Read and follow `SKILL.md` in the repository root for the 5 Chronological Pillars, Global Execution Rules (2 ticks slippage, $4 round-trip commission, exit on bar close), and Portfolio Lab workflows.

Register the local zero-install MCP server:
```bash
codex mcp add stratgen -- uvx stratgen-skill --profile all
```

When generating interactive charts (`generate_equity_chart`, `generate_monte_carlo_chart`, `generate_trades_chart`) in Codex CLI, pass `open_in_browser=true` (and `include_html=false`) to launch them in the user's default browser and report the saved file path; never emit `<agent-embed>` tags in terminal output.
