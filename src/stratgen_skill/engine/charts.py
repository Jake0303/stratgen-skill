"""Interactive, animated dark-themed HTML chart generators (Apache ECharts 5 + TradingView Lightweight Charts v4).

Produces StratGenV3 Desktop-parity visualizations:
  1. Animated Strategy Equity Curve vs Buy & Hold (with Marked-to-Market / Closed Trades toggle)
  2. Interactive OHLCV Candlestick Chart with Visual Long/Short Entry & Exit Trade Markers
  3. Animated Monte Carlo Fan Chart (spaghetti paths + Gold Median + Cyan Original OOS + Replay)
"""

from __future__ import annotations

import json
import html as html_lib
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill.config import get_instrument_spec


def _compute_mtm_and_buyhold(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    symbol: str,
    starting_equity: float = 100_000.0,
    contracts: int = 1,
) -> Dict[str, Any]:
    """Compute aligned daily Marked-to-Market equity, Closed-Trades step equity, and Buy & Hold equity."""
    spec = get_instrument_spec(symbol)
    df_s = df.sort_values("Date").reset_index(drop=True)
    if df_s.empty:
        return {"dates": [], "mtm": [], "closed": [], "buy_hold": [], "variance": 0.0}

    # Align chart start to the first trade's entry date (or start of dataframe)
    if trades:
        first_dt = pd.Timestamp(min(t["entry_time"] for t in trades))
        last_dt = pd.Timestamp(max(t["exit_time"] for t in trades))
        mask = (df_s["Date"] >= first_dt - pd.Timedelta(days=3)) & (df_s["Date"] <= last_dt + pd.Timedelta(days=3))
        sub = df_s[mask].reset_index(drop=True)
        if len(sub) < 2:
            sub = df_s
    else:
        sub = df_s

    dates = sub["Date"].dt.strftime("%Y-%m-%d").tolist()
    ts_arr = sub["Date"].to_numpy()
    closes = sub["Close"].to_numpy(dtype=np.float64)
    n = len(sub)

    # Buy & Hold equity: 1 contract (or `contracts`) from first bar close
    bh_eq = starting_equity + (closes - closes[0]) * spec.point_value * max(1, int(contracts))

    # Closed-trades realized step curve + Marked-to-Market unrealized overlay
    closed_eq = np.full(n, starting_equity, dtype=np.float64)
    mtm_eq = np.full(n, starting_equity, dtype=np.float64)

    # Sort trades by exit_time
    sorted_trades = sorted(trades, key=lambda t: str(t.get("exit_time", "")))
    realized = 0.0
    exits_by_bar: Dict[int, float] = {}
    parsed_trades = []
    for t in sorted_trades:
        et = pd.Timestamp(t["entry_time"])
        xt = pd.Timestamp(t["exit_time"])
        # Locate bar indices
        e_idx = int(np.searchsorted(ts_arr, et.to_datetime64(), side="left"))
        x_idx = int(np.searchsorted(ts_arr, xt.to_datetime64(), side="left"))
        e_idx = min(max(0, e_idx), n - 1)
        x_idx = min(max(e_idx, x_idx), n - 1)
        exits_by_bar[x_idx] = exits_by_bar.get(x_idx, 0.0) + float(t["net_pnl"])
        parsed_trades.append((e_idx, x_idx, t))

    for i in range(n):
        if i in exits_by_bar:
            realized += exits_by_bar[i]
        closed_eq[i] = starting_equity + realized
        mtm_eq[i] = closed_eq[i]

    # Add open-trade unrealized MTM between entry bar and bar before exit
    for e_idx, x_idx, t in parsed_trades:
        ep = float(t["entry_price"])
        qty = int(t.get("qty", contracts))
        side_mult = 1.0 if str(t.get("side", "Long")).lower().startswith("l") else -1.0
        for i in range(e_idx, x_idx):
            unreal = (closes[i] - ep) * side_mult * spec.point_value * qty
            mtm_eq[i] = closed_eq[i] + unreal

    # Normalized equity-curve variance (1 - R^2 vs straight line)
    if n > 2:
        x_norm = np.linspace(0.0, 1.0, n)
        lin = starting_equity + (mtm_eq[-1] - starting_equity) * x_norm
        ss_res = float(np.sum((mtm_eq - lin) ** 2))
        ss_tot = float(np.sum((mtm_eq - np.mean(mtm_eq)) ** 2))
        variance = ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    else:
        variance = 0.0

    return {
        "dates": dates,
        "mtm": [round(float(v), 2) for v in mtm_eq],
        "closed": [round(float(v), 2) for v in closed_eq],
        "buy_hold": [round(float(v), 2) for v in bh_eq],
        "variance": round(variance, 3),
    }


def build_equity_vs_buyhold_html(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    symbol: str,
    title: str = "Walk-Forward Equity",
    starting_equity: float = 100_000.0,
    contracts: int = 1,
) -> str:
    """Render an animated, interactive ECharts 5 Equity vs Buy & Hold chart matching StratGenV3 Desktop."""
    series = _compute_mtm_and_buyhold(df, trades, symbol, starting_equity, contracts)
    safe_title = html_lib.escape(title)
    profit = float(metrics.get("net_profit", 0.0))
    max_dd = float(metrics.get("max_drawdown", 0.0))
    sharpe = float(metrics.get("sharpe", 0.0))
    ret_dd = float(metrics.get("ret_dd", 0.0))
    win_rate = float(metrics.get("win_rate", 0.0))
    pf = float(metrics.get("profit_factor", 0.0))
    n_trades = int(metrics.get("trades_count", len(trades)))
    variance = series["variance"]

    payload = json.dumps(series)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title} — StratGen</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<style>
  :root {{
    --bg: #14161a;
    --panel: #1b1e24;
    --border: #2a2f3a;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --green: #66bb6a;
    --blue: #38bdf8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 18px 22px;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .title {{
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }}
  .subtitle {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 13px;
  }}
  .radio-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    color: var(--text);
    user-select: none;
  }}
  .radio-pill input {{ accent-color: var(--green); cursor: pointer; }}
  .btn {{
    background: #232834;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease;
  }}
  .btn:hover {{ background: #2d3444; }}
  .chart-wrap {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    flex: 1;
    min-height: 500px;
    display: flex;
  }}
  #chart {{ width: 100%; height: 520px; }}
  .stats-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .stat-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 16px;
    min-width: 140px;
  }}
  .stat-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .stat-val {{ font-size: 18px; font-weight: 700; margin-top: 3px; }}
  .pos {{ color: var(--green); }}
  .neg {{ color: #f87171; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="title">{safe_title}</div>
      <div class="subtitle">{html_lib.escape(symbol.upper())} &middot; {n_trades} Trades &middot; Starting Equity ${starting_equity:,.0f}</div>
    </div>
    <div class="controls">
      <label class="radio-pill"><input type="radio" name="mode" value="mtm" checked onchange="renderChart(true)"> Marked To Market</label>
      <label class="radio-pill"><input type="radio" name="mode" value="closed" onchange="renderChart(true)"> Closed Trades</label>
      <button class="btn" onclick="renderChart(true)">&#9654; Replay</button>
    </div>
  </div>

  <div class="chart-wrap">
    <div id="chart"></div>
  </div>

  <div class="stats-grid">
    <div class="stat-card"><div class="stat-label">Net Profit</div><div class="stat-val {'pos' if profit >= 0 else 'neg'}">${profit:,.2f}</div></div>
    <div class="stat-card"><div class="stat-label">Max Drawdown</div><div class="stat-val neg">${max_dd:,.2f}</div></div>
    <div class="stat-card"><div class="stat-label">Sharpe Ratio</div><div class="stat-val">{sharpe:.2f}</div></div>
    <div class="stat-card"><div class="stat-label">Ret / DD</div><div class="stat-val {'pos' if ret_dd >= 2 else ''}">{ret_dd:.2f}</div></div>
    <div class="stat-card"><div class="stat-label">Win Rate</div><div class="stat-val">{win_rate:.2f}%</div></div>
    <div class="stat-card"><div class="stat-label">Profit Factor</div><div class="stat-val">{pf:.2f}</div></div>
    <div class="stat-card"><div class="stat-label">Variance</div><div class="stat-val">{variance:.3f}</div></div>
  </div>

<script>
const DATA = {payload};
const chart = echarts.init(document.getElementById('chart'), null, {{ renderer: 'canvas' }});

function renderChart(animate) {{
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const stratSeries = mode === 'mtm' ? DATA.mtm : DATA.closed;
  const stratLabel = mode === 'mtm' ? 'Strategy (OOS, MTM)' : 'Strategy (Closed Trades)';
  chart.clear();
  chart.setOption({{
    backgroundColor: 'transparent',
    animation: animate,
    animationDuration: 1800,
    animationEasing: 'cubicOut',
    tooltip: {{
      trigger: 'axis',
      backgroundColor: 'rgba(17, 20, 26, 0.94)',
      borderColor: '#374151',
      textStyle: {{ color: '#f3f4f6', fontSize: 12 }},
      formatter: function(params) {{
        if (!params || !params.length) return '';
        let html = '<div style="font-weight:700;margin-bottom:4px">' + params[0].axisValue + '</div>';
        let sVal = null, bVal = null;
        params.forEach(p => {{
          if (p.seriesIndex === 0) sVal = p.value;
          if (p.seriesIndex === 1) bVal = p.value;
          html += '<div>' + p.marker + ' ' + p.seriesName + ': <b>$' + Number(p.value).toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) + '</b></div>';
        }});
        if (sVal !== null && bVal !== null) {{
          const diff = sVal - bVal;
          const color = diff >= 0 ? '#66bb6a' : '#f87171';
          html += '<div style="margin-top:4px;border-top:1px solid #374151;padding-top:4px;color:' + color + '">Alpha vs B&amp;H: <b>' + (diff >= 0 ? '+' : '') + '$' + diff.toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) + '</b></div>';
        }}
        return html;
      }}
    }},
    legend: {{
      top: 6,
      left: 14,
      textStyle: {{ color: '#d1d5db', fontSize: 13 }}
    }},
    grid: {{ left: 78, right: 26, top: 44, bottom: 72 }},
    xAxis: {{
      type: 'category',
      data: DATA.dates,
      axisLine: {{ lineStyle: {{ color: '#374151' }} }},
      axisLabel: {{ color: '#9ca3af' }},
      splitLine: {{ show: true, lineStyle: {{ color: '#222630' }} }}
    }},
    yAxis: {{
      type: 'value',
      scale: true,
      name: 'Equity',
      nameTextStyle: {{ color: '#9ca3af' }},
      axisLabel: {{
        color: '#9ca3af',
        formatter: v => '$' + Number(v).toLocaleString()
      }},
      splitLine: {{ lineStyle: {{ color: '#222630' }} }}
    }},
    dataZoom: [
      {{ type: 'inside', start: 0, end: 100 }},
      {{ type: 'slider', height: 22, bottom: 14, borderColor: '#2a2f3a', fillerColor: 'rgba(102,187,106,0.18)', textStyle: {{ color: '#9ca3af' }} }}
    ],
    series: [
      {{
        name: stratLabel,
        type: 'line',
        data: stratSeries,
        showSymbol: false,
        step: mode === 'closed' ? 'end' : false,
        lineStyle: {{ color: '#66bb6a', width: 2.2 }},
        itemStyle: {{ color: '#66bb6a' }},
        areaStyle: {{
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            {{ offset: 0, color: 'rgba(102, 187, 106, 0.20)' }},
            {{ offset: 1, color: 'rgba(102, 187, 106, 0.00)' }}
          ])
        }}
      }},
      {{
        name: 'Buy & Hold',
        type: 'line',
        data: DATA.buy_hold,
        showSymbol: false,
        lineStyle: {{ color: '#38bdf8', width: 1.8 }},
        itemStyle: {{ color: '#38bdf8' }}
      }}
    ]
  }});
}}

window.addEventListener('resize', () => chart.resize());
renderChart(true);
</script>
</body>
</html>"""


def build_ohlcv_trades_html(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    symbol: str,
    title: str = "Visual Trades on OHLCV",
) -> str:
    """Render an interactive TradingView Lightweight Charts v4 candlestick chart with Long/Short trade markers."""
    df_s = df.sort_values("Date").reset_index(drop=True)
    # Trim to relevant date range around trades (+20 warmup bars) if trades exist
    if trades:
        first_dt = pd.Timestamp(min(t["entry_time"] for t in trades))
        last_dt = pd.Timestamp(max(t["exit_time"] for t in trades))
        idx_start = max(0, int((df_s["Date"] >= first_dt).idxmax()) - 20)
        end_mask = df_s["Date"] <= last_dt + pd.Timedelta(days=10)
        idx_end = int(end_mask[end_mask].index[-1]) + 1 if end_mask.any() else len(df_s)
        sub = df_s.iloc[idx_start:idx_end].reset_index(drop=True)
    else:
        sub = df_s

    # Use UNIX timestamps (seconds) so both Daily and Intraday bars work cleanly
    candles = []
    volumes = []
    date_to_ts: Dict[str, int] = {}
    for _, row in sub.iterrows():
        ts = int(pd.Timestamp(row["Date"]).timestamp())
        day_key = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
        full_key = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d %H:%M:%S")
        date_to_ts[full_key] = ts
        date_to_ts[day_key] = ts
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        v = float(row.get("Volume", 0.0))
        candles.append({"time": ts, "open": round(o, 4), "high": round(h, 4), "low": round(l, 4), "close": round(c, 4)})
        volumes.append({"time": ts, "value": round(v, 2), "color": "rgba(34,197,94,0.28)" if c >= o else "rgba(239,68,68,0.28)"})

    markers = []
    ledger = []
    for i, t in enumerate(trades, start=1):
        et_str = str(t["entry_time"])
        xt_str = str(t["exit_time"])
        e_ts = date_to_ts.get(et_str) or date_to_ts.get(et_str[:10]) or int(pd.Timestamp(et_str).timestamp())
        x_ts = date_to_ts.get(xt_str) or date_to_ts.get(xt_str[:10]) or int(pd.Timestamp(xt_str).timestamp())
        is_long = str(t.get("side", "Long")).lower().startswith("l")
        pnl = float(t.get("net_pnl", 0.0))
        win = pnl > 0

        markers.append({
            "time": e_ts,
            "position": "belowBar" if is_long else "aboveBar",
            "color": "#22c55e" if is_long else "#ef4444",
            "shape": "arrowUp" if is_long else "arrowDown",
            "text": f"{'L' if is_long else 'S'}#{i}",
        })
        markers.append({
            "time": x_ts,
            "position": "aboveBar" if is_long else "belowBar",
            "color": "#38bdf8" if win else "#f59e0b",
            "shape": "circle",
            "text": f"{'+' if pnl >= 0 else ''}${pnl:,.0f}",
        })
        ledger.append({
            "idx": i,
            "side": "Long" if is_long else "Short",
            "entry_time": et_str[:16],
            "exit_time": xt_str[:16],
            "entry_ts": e_ts,
            "exit_ts": x_ts,
            "entry_price": float(t["entry_price"]),
            "exit_price": float(t["exit_price"]),
            "pnl": round(pnl, 2),
            "reason": str(t.get("exit_reason", "")),
        })

    # Lightweight Charts requires markers sorted strictly ascending by time
    markers.sort(key=lambda m: m["time"])

    safe_title = html_lib.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title} — StratGen</title>
<script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {{
    --bg: #111318;
    --panel: #181c23;
    --border: #272d38;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --green: #22c55e;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }}
  .title {{ font-size: 16px; font-weight: 700; }}
  .sub {{ font-size: 12px; color: var(--muted); }}
  .filters {{ display: flex; gap: 8px; }}
  .btn {{
    background: #232834;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
  }}
  .btn.active, .btn:hover {{ background: #2e3647; border-color: #4b5563; }}
  .main {{
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 330px;
    min-height: 0;
  }}
  #chart-container {{ width: 100%; height: 100%; }}
  .sidebar {{
    border-left: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .sidebar-head {{
    padding: 10px 12px;
    font-size: 12px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
  }}
  .trade-list {{
    overflow-y: auto;
    flex: 1;
  }}
  .trade-row {{
    padding: 9px 12px;
    border-bottom: 1px solid #202530;
    cursor: pointer;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    transition: background 0.12s ease;
  }}
  .trade-row:hover {{ background: #232936; }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    margin-right: 5px;
  }}
  .badge.long {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
  .badge.short {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .pnl-pos {{ color: #4ade80; font-weight: 700; }}
  .pnl-neg {{ color: #f87171; font-weight: 700; }}
  .meta {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">{safe_title} ({html_lib.escape(symbol.upper())})</div>
      <div class="sub">{len(candles)} OHLCV Bars &middot; {len(ledger)} Trades &middot; Click any trade to zoom</div>
    </div>
    <div class="filters">
      <button class="btn active" onclick="filterTrades('all', this)">All</button>
      <button class="btn" onclick="filterTrades('Long', this)">Long</button>
      <button class="btn" onclick="filterTrades('Short', this)">Short</button>
      <button class="btn" onclick="filterTrades('win', this)">Winners</button>
      <button class="btn" onclick="filterTrades('loss', this)">Losers</button>
      <button class="btn" onclick="chart.timeScale().fitContent()">Fit All</button>
    </div>
  </div>
  <div class="main">
    <div id="chart-container"></div>
    <div class="sidebar">
      <div class="sidebar-head">Trade Ledger ({len(ledger)})</div>
      <div class="trade-list" id="trade-list"></div>
    </div>
  </div>

<script>
const CANDLES = {json.dumps(candles)};
const VOLUMES = {json.dumps(volumes)};
const MARKERS = {json.dumps(markers)};
const LEDGER = {json.dumps(ledger)};

const container = document.getElementById('chart-container');
const chart = LightweightCharts.createChart(container, {{
  layout: {{ background: {{ color: '#111318' }}, textColor: '#9ca3af' }},
  grid: {{ vertLines: {{ color: '#1d222c' }}, horzLines: {{ color: '#1d222c' }} }},
  crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
  timeScale: {{ borderColor: '#272d38', timeVisible: true }},
  rightPriceScale: {{ borderColor: '#272d38' }},
}});

const candleSeries = chart.addCandlestickSeries({{
  upColor: '#22c55e',
  downColor: '#ef4444',
  borderUpColor: '#22c55e',
  borderDownColor: '#ef4444',
  wickUpColor: '#22c55e',
  wickDownColor: '#ef4444',
}});
candleSeries.setData(CANDLES);
candleSeries.setMarkers(MARKERS);

const volSeries = chart.addHistogramSeries({{
  priceFormat: {{ type: 'volume' }},
  priceScaleId: '',
}});
volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
volSeries.setData(VOLUMES);
chart.timeScale().fitContent();

function jumpToTrade(entryTs, exitTs) {{
  const span = Math.max(86400 * 14, (exitTs - entryTs) * 3);
  chart.timeScale().setVisibleRange({{ from: entryTs - span, to: exitTs + span }});
}}

function renderLedger(list) {{
  const el = document.getElementById('trade-list');
  el.innerHTML = list.map(t => `
    <div class="trade-row" onclick="jumpToTrade(${{t.entry_ts}}, ${{t.exit_ts}})">
      <div>
        <span class="badge ${{t.side.toLowerCase()}}">${{t.side}} #${{t.idx}}</span>
        <span>${{t.entry_time.slice(0,10)}}</span>
        <div class="meta">${{t.entry_price.toFixed(2)}} &rarr; ${{t.exit_price.toFixed(2)}} &middot; ${{t.reason}}</div>
      </div>
      <div class="${{t.pnl >= 0 ? 'pnl-pos' : 'pnl-neg'}}">${{t.pnl >= 0 ? '+' : ''}}$${{t.pnl.toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}})}}</div>
    </div>
  `).join('');
}}

function filterTrades(mode, btn) {{
  document.querySelectorAll('.filters .btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  let filtered = LEDGER;
  if (mode === 'Long' || mode === 'Short') filtered = LEDGER.filter(t => t.side === mode);
  else if (mode === 'win') filtered = LEDGER.filter(t => t.pnl > 0);
  else if (mode === 'loss') filtered = LEDGER.filter(t => t.pnl <= 0);
  renderLedger(filtered);
}}

new ResizeObserver(() => {{
  chart.applyOptions({{ width: container.clientWidth, height: container.clientHeight }});
}}).observe(container);

renderLedger(LEDGER);
</script>
</body>
</html>"""


def build_monte_carlo_html(
    mc_result: Dict[str, Any],
    title: str = "Monte Carlo Simulation",
) -> str:
    """Render an animated, interactive ECharts 5 Monte Carlo fan chart matching StratGenV3 Desktop."""
    cd = mc_result.get("chart_data") or {}
    sample_paths = cd.get("sample_paths") or []
    median_path = cd.get("median_path") or []
    original_path = cd.get("original_path") or []
    p05_path = cd.get("p05_path") or []
    p95_path = cd.get("p95_path") or []

    n_steps = len(median_path) if median_path else (len(original_path) if original_path else 0)
    x_labels = list(range(n_steps))

    med_profit = float(mc_result.get("median_net_profit", 0.0))
    med_dd = float(mc_result.get("median_max_drawdown", 0.0))
    med_ret_dd = float(mc_result.get("median_ret_dd", 0.0))
    med_var = float(mc_result.get("median_variance", 0.0))
    p95_dd = float((mc_result.get("drawdown_percentiles") or {}).get("p95", 0.0))
    ruin_pct = float(mc_result.get("probability_of_ruin_pct", 0.0))
    sims = int(mc_result.get("simulations", 1000))
    trades_n = int(mc_result.get("trades_sampled", max(0, n_steps - 1)))

    safe_title = html_lib.escape(title)
    payload = json.dumps({
        "x": x_labels,
        "samples": sample_paths,
        "median": median_path,
        "original": original_path,
        "p05": p05_path,
        "p95": p95_path,
    })

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title} — StratGen</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<style>
  :root {{
    --bg: #0b1220;
    --panel: #0f172a;
    --border: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --gold: #facc15;
    --cyan: #38bdf8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 18px 22px;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .controls {{ display: flex; align-items: center; gap: 12px; font-size: 13px; }}
  .chk {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: var(--muted); }}
  .chk input {{ accent-color: #22c55e; }}
  .btn {{
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn:hover {{ background: #334155; }}
  .center-title {{ text-align: center; }}
  .center-title h1 {{ font-size: 20px; font-weight: 700; }}
  .center-title p {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .chart-wrap {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    flex: 1;
    min-height: 490px;
  }}
  #mc-chart {{ width: 100%; height: 500px; }}
  .stats-box {{
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px 18px;
    display: inline-flex;
    flex-wrap: wrap;
    gap: 24px;
    align-self: flex-start;
  }}
  .kv .k {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
  .kv .v {{ font-size: 17px; font-weight: 700; margin-top: 2px; }}
  .gold {{ color: var(--gold); }}
  .cyan {{ color: var(--cyan); }}
</style>
</head>
<body>
  <div class="topbar">
    <div class="controls">
      <button class="btn" onclick="replay()">&#9654; Replay</button>
      <label class="chk"><input type="checkbox" id="chk-band" checked onchange="replay()"> 5th–95th Envelope</label>
      <label class="chk"><input type="checkbox" id="chk-loop"> Auto Loop</label>
    </div>
    <div class="center-title">
      <h1>{safe_title}</h1>
      <p>{sims:,} OOS Simulations &middot; {trades_n} Trades &middot; Interactive Animated Reveal</p>
    </div>
    <div style="font-size:12px;color:var(--muted)">
      <span style="color:var(--gold)">&#9644;</span> Median &nbsp;
      <span style="color:var(--cyan)">&#9644;</span> Original OOS
    </div>
  </div>

  <div class="chart-wrap">
    <div id="mc-chart"></div>
  </div>

  <div class="stats-box">
    <div class="kv"><div class="k">Median Profit</div><div class="v gold">${med_profit:,.2f}</div></div>
    <div class="kv"><div class="k">Median Drawdown</div><div class="v">${med_dd:,.2f}</div></div>
    <div class="kv"><div class="k">Median Ret/DD</div><div class="v gold">{med_ret_dd:.2f}</div></div>
    <div class="kv"><div class="k">Median Variance</div><div class="v">{med_var:.3f}</div></div>
    <div class="kv"><div class="k">95th Pct DD</div><div class="v">${p95_dd:,.2f}</div></div>
    <div class="kv"><div class="k">Prob. of Ruin</div><div class="v">{ruin_pct:.2f}%</div></div>
  </div>

<script>
const MC = {payload};
const chart = echarts.init(document.getElementById('mc-chart'), null, {{ renderer: 'canvas' }});
const PALETTE = ['#38bdf8','#34d399','#a78bfa','#f472b6','#fb923c','#60a5fa','#4ade80','#c084fc','#2dd4bf','#f87171'];
let loopTimer = null;

function replay() {{
  if (loopTimer) {{ clearTimeout(loopTimer); loopTimer = null; }}
  const showBand = document.getElementById('chk-band').checked;
  const series = [];

  MC.samples.forEach((path, idx) => {{
    series.push({{
      name: 'Sim ' + (idx + 1),
      type: 'line',
      data: path,
      showSymbol: false,
      silent: true,
      lineStyle: {{ color: PALETTE[idx % PALETTE.length], width: 1, opacity: 0.24 }},
      animationDuration: 1800,
      animationDelay: idx * 8
    }});
  }});

  if (showBand && MC.p95.length && MC.p05.length) {{
    series.push({{
      name: '95th Percentile',
      type: 'line',
      data: MC.p95,
      showSymbol: false,
      lineStyle: {{ color: 'rgba(148, 163, 184, 0.55)', width: 1.2, type: 'dashed' }},
      animationDuration: 2000
    }});
    series.push({{
      name: '5th Percentile',
      type: 'line',
      data: MC.p05,
      showSymbol: false,
      lineStyle: {{ color: 'rgba(248, 113, 113, 0.55)', width: 1.2, type: 'dashed' }},
      animationDuration: 2000
    }});
  }}

  if (MC.original.length) {{
    series.push({{
      name: 'Original OOS',
      type: 'line',
      data: MC.original,
      showSymbol: false,
      z: 10,
      lineStyle: {{ color: '#38bdf8', width: 2.2 }},
      itemStyle: {{ color: '#38bdf8' }},
      animationDuration: 2200
    }});
  }}

  if (MC.median.length) {{
    series.push({{
      name: 'Median Path',
      type: 'line',
      data: MC.median,
      showSymbol: false,
      z: 12,
      lineStyle: {{ color: '#facc15', width: 3.0, shadowBlur: 10, shadowColor: 'rgba(250,204,21,0.45)' }},
      itemStyle: {{ color: '#facc15' }},
      animationDuration: 2400
    }});
  }}

  chart.clear();
  chart.setOption({{
    backgroundColor: 'transparent',
    animation: true,
    animationEasing: 'cubicOut',
    tooltip: {{
      trigger: 'axis',
      backgroundColor: 'rgba(15, 23, 42, 0.95)',
      borderColor: '#334155',
      textStyle: {{ color: '#f1f5f9', fontSize: 12 }},
      formatter: function(params) {{
        const keep = params.filter(p => !p.seriesName.startsWith('Sim '));
        if (!keep.length) return '';
        let h = '<div style="font-weight:700;margin-bottom:4px">Trade #' + keep[0].axisValue + '</div>';
        keep.forEach(p => {{
          h += '<div>' + p.marker + ' ' + p.seriesName + ': <b>$' + Number(p.value).toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) + '</b></div>';
        }});
        return h;
      }}
    }},
    grid: {{ left: 82, right: 24, top: 24, bottom: 56 }},
    xAxis: {{
      type: 'category',
      name: 'Trade Sequence',
      nameLocation: 'middle',
      nameGap: 30,
      nameTextStyle: {{ color: '#94a3b8' }},
      data: MC.x,
      axisLine: {{ lineStyle: {{ color: '#334155' }} }},
      axisLabel: {{ color: '#94a3b8' }},
      splitLine: {{ show: true, lineStyle: {{ color: '#162033' }} }}
    }},
    yAxis: {{
      type: 'value',
      scale: true,
      name: 'Equity',
      nameTextStyle: {{ color: '#94a3b8' }},
      axisLabel: {{ color: '#94a3b8', formatter: v => '$' + Number(v).toLocaleString() }},
      splitLine: {{ lineStyle: {{ color: '#162033' }} }}
    }},
    dataZoom: [{{ type: 'inside', start: 0, end: 100 }}],
    series: series
  }});

  if (document.getElementById('chk-loop').checked) {{
    loopTimer = setTimeout(replay, 4200);
  }}
}}

window.addEventListener('resize', () => chart.resize());
replay();
</script>
</body>
</html>"""


def save_chart_html(workspace_dir: Path, filename: str, html_content: str) -> Path:
    charts_dir = workspace_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    out = charts_dir / filename
    out.write_text(html_content, encoding="utf-8")
    return out
