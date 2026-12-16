"""Zero-CDN, CSP-safe interactive animated HTML5 Canvas chart generators.

Works identically inside Antigravity inline `<agent-embed>` iframes, Claude Artifacts,
and offline standalone browsers (zero external script/CDN dependencies).

Produces StratGenV3 Desktop-parity visualizations:
  1. Animated Strategy Equity Curve vs Buy & Hold (Marked-to-Market / Closed Trades toggle + zoom/pan)
  2. Interactive OHLCV Candlestick Chart with Visual Long/Short Entry & Exit Trade Markers + Ledger
  3. Animated Monte Carlo Fan Chart (spaghetti paths + Gold Median + Cyan Original OOS + Replay/Loop)
"""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import get_instrument_spec
from stratgen_skill.engine.backtester import TradeRecord, compute_performance_metrics

__all__ = [
    "build_equity_vs_buyhold_html",
    "build_ohlcv_trades_html",
    "build_monte_carlo_html",
    "save_chart_html",
]


def _fmt_money(val: float, signed: bool = False) -> str:
    """Format dollar amounts cleanly as '$1,234.56', '-$1,234.56', or '+$1,234.56'."""
    v = float(val or 0.0)
    if v < 0:
        return f"-${abs(v):,.2f}"
    if signed and v > 0:
        return f"+${v:,.2f}"
    return f"${v:,.2f}"


def _ensure_full_metrics(
    metrics: Optional[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    df: pd.DataFrame,
    symbol: str,
    starting_equity: float = 100_000.0,
) -> Dict[str, Any]:
    """Ensure all institutional metrics (open-trade DD, costs, Sortino, CAGR, Calmar, extremes, streaks) are populated."""
    base = dict(metrics or {})
    if trades and ("open_trade_max_drawdown" not in base or "sortino" not in base or "dd_recovery_time" not in base):
        tr_objs: List[TradeRecord] = []
        for t in trades:
            if isinstance(t, TradeRecord):
                tr_objs.append(t)
            else:
                tr_objs.append(
                    TradeRecord(
                        symbol=str(t.get("symbol", symbol)),
                        side=str(t.get("side", "Long")),
                        entry_time=str(t.get("entry_time", "")),
                        exit_time=str(t.get("exit_time", "")),
                        entry_price=float(t.get("entry_price", 0.0)),
                        exit_price=float(t.get("exit_price", 0.0)),
                        qty=int(t.get("qty", 1)),
                        gross_pnl=float(t.get("gross_pnl", t.get("net_pnl", 0.0))),
                        slippage_cost=float(t.get("slippage_cost", 0.0)),
                        commission=float(t.get("commission", 0.0)),
                        net_pnl=float(t.get("net_pnl", 0.0)),
                        exit_reason=str(t.get("exit_reason", "")),
                        bars_held=int(t.get("bars_held", 1)),
                        is_oos=bool(t.get("is_oos", False)),
                    )
                )
        computed = compute_performance_metrics(
            trades=tr_objs,
            principal_account_size=starting_equity,
            df=df,
            symbol=symbol,
        )
        for k, v in computed.items():
            base.setdefault(k, v)
    return base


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

    if trades:
        first_dt = pd.Timestamp(min(t["entry_time"] for t in trades))
        last_dt = pd.Timestamp(max(t["exit_time"] for t in trades))
        mask = (df_s["Date"] >= first_dt - pd.Timedelta(days=3)) & (df_s["Date"] <= last_dt + pd.Timedelta(days=3))
        sub = df_s[mask].reset_index(drop=True)
        if len(sub) < 2:
            sub = df_s
    else:
        sub = df_s

    # Downsample high-frequency intraday datasets (e.g. 1m multi-year = 1M+ bars) to daily close bars
    # so the generated zero-CDN HTML chart stays compact (<200 KB) and embeds cleanly in chat UIs.
    if len(sub) > 3500:
        day_keys = pd.to_datetime(sub["Date"]).dt.normalize()
        sub = sub.groupby(day_keys, sort=False).last().reset_index(drop=True)
    if len(sub) > 3000:
        step = max(1, len(sub) // 2500)
        idx = list(range(0, len(sub), step))
        if idx[-1] != len(sub) - 1:
            idx.append(len(sub) - 1)
        sub = sub.iloc[idx].reset_index(drop=True)

    dates = pd.to_datetime(sub["Date"]).dt.strftime("%Y-%m-%d").tolist()
    ts_arr = sub["Date"].to_numpy()
    closes = sub["Close"].to_numpy(dtype=np.float64)
    n = len(sub)

    bh_eq = starting_equity + (closes - closes[0]) * spec.point_value * max(1, int(contracts))
    closed_eq = np.full(n, starting_equity, dtype=np.float64)
    mtm_eq = np.full(n, starting_equity, dtype=np.float64)

    sorted_trades = sorted(trades, key=lambda t: str(t.get("exit_time", "")))
    realized = 0.0
    exits_by_bar: Dict[int, float] = {}
    parsed_trades = []
    for t in sorted_trades:
        et = pd.Timestamp(t["entry_time"])
        xt = pd.Timestamp(t["exit_time"])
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

    target_sym = symbol.strip().upper()
    for e_idx, x_idx, t in parsed_trades:
        t_sym = str(t.get("symbol") or "").strip().upper()
        if t_sym and t_sym != target_sym:
            continue
        ep = float(t["entry_price"])
        qty = int(t.get("qty", contracts))
        side_mult = 1.0 if str(t.get("side", "Long")).lower().startswith("l") else -1.0
        for i in range(e_idx, x_idx):
            unreal = (closes[i] - ep) * side_mult * spec.point_value * qty
            mtm_eq[i] += unreal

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
    """Zero-CDN animated HiDPI Canvas chart: Strategy Equity (MTM / Closed) vs Buy & Hold."""
    series = _compute_mtm_and_buyhold(df, trades, symbol, starting_equity, contracts)
    m = _ensure_full_metrics(metrics, trades, df, symbol, starting_equity)
    safe_title = html_lib.escape(title)
    profit = float(m.get("net_profit", 0.0))
    closed_dd = float(m.get("closed_trade_max_drawdown", m.get("max_drawdown", 0.0)))
    closed_dd_pct = float(m.get("closed_trade_max_drawdown_pct", m.get("max_drawdown_pct", 0.0)))
    open_dd = float(m.get("open_trade_max_drawdown", closed_dd))
    open_dd_pct = float(m.get("open_trade_max_drawdown_pct", closed_dd_pct))
    sharpe = float(m.get("sharpe", 0.0))
    sortino = float(m.get("sortino", 0.0))
    cagr_pct = float(m.get("cagr_pct", 0.0))
    calmar = float(m.get("calmar", 0.0))
    ret_dd = float(m.get("ret_dd", 0.0))
    win_rate = float(m.get("win_rate", 0.0))
    pf = float(m.get("profit_factor", 0.0))
    n_trades = int(m.get("trades_count", len(trades)))
    total_comm = float(m.get("total_commission", 0.0))
    total_slip = float(m.get("total_slippage", 0.0))
    total_costs = float(m.get("total_trading_costs", total_comm + total_slip))
    long_profit = float(m.get("long_profit", 0.0))
    short_profit = float(m.get("short_profit", 0.0))
    long_cnt = int(m.get("long_trades_count", 0))
    short_cnt = int(m.get("short_trades_count", 0))
    best_tr = float(m.get("biggest_winning_trade", 0.0))
    best_tr_dt = html_lib.escape(str(m.get("biggest_winning_trade_date", "")))
    worst_tr = float(m.get("biggest_losing_trade", 0.0))
    worst_tr_dt = html_lib.escape(str(m.get("biggest_losing_trade_date", "")))
    best_day = float(m.get("biggest_winning_day", 0.0))
    best_day_dt = html_lib.escape(str(m.get("biggest_winning_day_date", "")))
    worst_day = float(m.get("biggest_losing_day", 0.0))
    worst_day_dt = html_lib.escape(str(m.get("biggest_losing_day_date", "")))
    best_mo = float(m.get("biggest_winning_month", 0.0))
    best_mo_dt = html_lib.escape(str(m.get("biggest_winning_month_date", "")))
    worst_mo = float(m.get("biggest_losing_month", 0.0))
    worst_mo_dt = html_lib.escape(str(m.get("biggest_losing_month_date", "")))
    dd_rec_time = html_lib.escape(str(m.get("dd_recovery_time", f"{int(m.get('dd_recovery_days', 0))} days")))
    consec_wins = int(m.get("max_consecutive_wins", 0))
    consec_losses = int(m.get("max_consecutive_losses", 0))
    variance = series["variance"]
    payload = json.dumps(series)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title} — StratGen</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #14161a;
    color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .topbar {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
  .title {{ font-size: 15px; font-weight: 700; }}
  .sub {{ font-size: 11px; color: #9ca3af; margin-top: 1px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; font-size: 12px; flex-wrap: wrap; }}
  .pill {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; color: #d1d5db; }}
  .pill input {{ accent-color: #66bb6a; cursor: pointer; }}
  .btn {{
    background: #232834; color: #e5e7eb; border: 1px solid #2e3545; border-radius: 5px;
    padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #2e3647; }}
  .stage {{
    position: relative; background: #1a1d24; border: 1px solid #282e3b;
    border-radius: 8px; height: 310px; width: 100%; overflow: hidden;
  }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; }}
  .legend {{
    position: absolute; top: 8px; left: 74px; display: flex; gap: 14px; font-size: 11px;
    background: rgba(20,22,26,0.78); padding: 4px 8px; border-radius: 5px; pointer-events: none;
  }}
  .dot {{ display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 4px; border-radius: 2px; }}
  .tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(15,18,24,0.94); border: 1px solid #374151; border-radius: 6px;
    padding: 7px 10px; font-size: 11px; line-height: 1.5; z-index: 10; min-width: 175px;
  }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(124px, 1fr)); gap: 7px; }}
  .card {{
    background: #1a1d24; border: 1px solid #282e3b; border-radius: 6px;
    padding: 6px 10px;
  }}
  .k {{ font-size: 9.5px; color: #9ca3af; text-transform: uppercase; letter-spacing: 0.4px; }}
  .v {{ font-size: 13px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .s {{ font-size: 10px; color: #9ca3af; margin-top: 1px; font-variant-numeric: tabular-nums; }}
  .pos {{ color: #66bb6a; }} .neg {{ color: #f87171; }} .muted {{ color: #cbd5e1; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <div class="title">{safe_title}</div>
      <div class="sub">{html_lib.escape(symbol.upper())} &middot; {n_trades} Trades &middot; Start ${starting_equity:,.0f} &middot; Scroll to zoom, drag to pan</div>
    </div>
    <div class="controls">
      <label class="pill"><input type="radio" name="mode" value="mtm" checked onchange="startAnim()"> Marked To Market</label>
      <label class="pill"><input type="radio" name="mode" value="closed" onchange="startAnim()"> Closed Trades</label>
      <button class="btn" onclick="resetZoom()">Reset</button>
      <button class="btn" onclick="startAnim()">&#9654; Replay</button>
    </div>
  </div>
  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#66bb6a"></i><span id="leg-strat">Strategy (OOS, MTM)</span></span>
      <span><i class="dot" style="background:#38bdf8"></i>Buy &amp; Hold</span>
    </div>
    <div class="tip" id="tip"></div>
  </div>
  <div class="stats">
    <div class="card"><div class="k">Net Profit</div><div class="v {'pos' if profit >= 0 else 'neg'}">{_fmt_money(profit)}</div><div class="s">Win Rate {win_rate:.1f}% &middot; PF {pf:.2f}</div></div>
    <div class="card"><div class="k">Closed-Trade Max DD</div><div class="v neg">{_fmt_money(closed_dd)}</div><div class="s">{closed_dd_pct:.2f}% &middot; Ret/DD {ret_dd:.2f}</div></div>
    <div class="card"><div class="k">Open-Trade Max DD</div><div class="v neg">{_fmt_money(open_dd)}</div><div class="s">{open_dd_pct:.2f}% (MTM / Intrabar)</div></div>
    <div class="card"><div class="k">Risk Ratios</div><div class="v">{sharpe:.2f} / {sortino:.2f}</div><div class="s">Sharpe / Sortino</div></div>
    <div class="card"><div class="k">CAGR / Calmar</div><div class="v {'pos' if cagr_pct >= 0 else 'neg'}">{cagr_pct:.2f}% / {calmar:.2f}</div><div class="s">Variance {variance:.3f}</div></div>
    <div class="card"><div class="k">Trading Costs</div><div class="v neg">{_fmt_money(total_costs)}</div><div class="s">Comm {_fmt_money(total_comm)} &middot; Slip {_fmt_money(total_slip)}</div></div>
    <div class="card"><div class="k">Long vs. Short Profit</div><div class="v"><span class="{'pos' if long_profit >= 0 else 'neg'}">{_fmt_money(long_profit)}</span> / <span class="{'pos' if short_profit >= 0 else 'neg'}">{_fmt_money(short_profit)}</span></div><div class="s">L: {long_cnt} &middot; S: {short_cnt}</div></div>
    <div class="card"><div class="k">DD Recovery Time</div><div class="v muted">{dd_rec_time}</div><div class="s">Max Peak-to-Recovery</div></div>
    <div class="card"><div class="k">Consecutive Streaks</div><div class="v"><span class="pos">{consec_wins}W</span> / <span class="neg">{consec_losses}L</span></div><div class="s">Max Win / Loss Streak</div></div>
    <div class="card"><div class="k">Biggest Win Trade</div><div class="v pos">{_fmt_money(best_tr, True)}</div><div class="s">{best_tr_dt or '—'}</div></div>
    <div class="card"><div class="k">Biggest Loss Trade</div><div class="v neg">{_fmt_money(worst_tr)}</div><div class="s">{worst_tr_dt or '—'}</div></div>
    <div class="card"><div class="k">Biggest Win Day</div><div class="v pos">{_fmt_money(best_day, True)}</div><div class="s">{best_day_dt or '—'}</div></div>
    <div class="card"><div class="k">Biggest Loss Day</div><div class="v neg">{_fmt_money(worst_day)}</div><div class="s">{worst_day_dt or '—'}</div></div>
    <div class="card"><div class="k">Biggest Win Month</div><div class="v pos">{_fmt_money(best_mo, True)}</div><div class="s">{best_mo_dt or '—'}</div></div>
    <div class="card"><div class="k">Biggest Loss Month</div><div class="v neg">{_fmt_money(worst_mo)}</div><div class="s">{worst_mo_dt or '—'}</div></div>
  </div>

<script>
const D = {payload};
const N = D.dates.length;
const cv = document.getElementById('cv');
const stage = document.getElementById('stage');
const tip = document.getElementById('tip');
const ctx = cv.getContext('2d');
const PAD = {{ l: 68, r: 16, t: 22, b: 28 }};

let vStart = 0, vEnd = Math.max(1, N - 1);
let prog = 1.0, animId = null, hoverIdx = -1, dragX = null, dragStart = 0, dragEnd = 0;

function getMode() {{ return document.querySelector('input[name="mode"]:checked').value; }}
function fmtMoney(v) {{ return (v < 0 ? '-$' : '$') + Math.abs(v).toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}); }}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const W = stage.clientWidth, H = stage.clientHeight;
  if (W < 10 || H < 10) return;
  if (cv.width !== W * dpr || cv.height !== H * dpr) {{ cv.width = W * dpr; cv.height = H * dpr; }}
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (N < 2) return;

  const mode = getMode();
  document.getElementById('leg-strat').textContent = mode === 'mtm' ? 'Strategy (OOS, MTM)' : 'Strategy (Closed Trades)';
  const sArr = mode === 'mtm' ? D.mtm : D.closed;
  const bArr = D.buy_hold;

  const i0 = Math.max(0, Math.floor(vStart));
  const i1 = Math.min(N - 1, Math.ceil(vEnd));
  const span = Math.max(1, i1 - i0);
  const drawLimit = i0 + Math.max(1, Math.floor(span * prog));

  let minY = Infinity, maxY = -Infinity;
  for (let i = i0; i <= i1; i++) {{
    if (sArr[i] < minY) minY = sArr[i];
    if (sArr[i] > maxY) maxY = sArr[i];
    if (bArr[i] < minY) minY = bArr[i];
    if (bArr[i] > maxY) maxY = bArr[i];
  }}
  const yPad = (maxY - minY) * 0.08 || 1000;
  minY -= yPad; maxY += yPad;

  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const xOf = i => PAD.l + ((i - i0) / span) * plotW;
  const yOf = v => PAD.t + (1 - (v - minY) / (maxY - minY)) * plotH;

  // Gridlines
  ctx.strokeStyle = '#242936'; ctx.lineWidth = 1; ctx.fillStyle = '#9ca3af'; ctx.font = '10px sans-serif';
  for (let g = 0; g <= 4; g++) {{
    const val = minY + (maxY - minY) * (g / 4);
    const y = yOf(val);
    ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(W - PAD.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText('$' + Math.round(val).toLocaleString(), PAD.l - 6, y);
  }}
  const xTicks = Math.min(6, span);
  for (let t = 0; t <= xTicks; t++) {{
    const idx = Math.round(i0 + (span * t) / xTicks);
    const x = xOf(idx);
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(D.dates[idx].slice(0, 7), x, H - PAD.b + 6);
  }}

  // Buy & Hold line
  ctx.beginPath();
  for (let i = i0; i <= drawLimit; i++) {{
    const x = xOf(i), y = yOf(bArr[i]);
    if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.6; ctx.stroke();

  // Strategy area + line
  ctx.beginPath();
  for (let i = i0; i <= drawLimit; i++) {{
    const x = xOf(i), y = yOf(sArr[i]);
    if (i === i0) ctx.moveTo(x, y);
    else {{
      if (mode === 'closed') ctx.lineTo(x, yOf(sArr[i - 1]));
      ctx.lineTo(x, y);
    }}
  }}
  ctx.strokeStyle = '#66bb6a'; ctx.lineWidth = 2.1; ctx.stroke();

  const grad = ctx.createLinearGradient(0, PAD.t, 0, H - PAD.b);
  grad.addColorStop(0, 'rgba(102,187,106,0.20)');
  grad.addColorStop(1, 'rgba(102,187,106,0.00)');
  ctx.lineTo(xOf(drawLimit), H - PAD.b);
  ctx.lineTo(xOf(i0), H - PAD.b);
  ctx.closePath(); ctx.fillStyle = grad; ctx.fill();

  // Hover crosshair
  if (hoverIdx >= i0 && hoverIdx <= drawLimit) {{
    const hx = xOf(hoverIdx);
    ctx.strokeStyle = 'rgba(229,231,235,0.35)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, PAD.t); ctx.lineTo(hx, H - PAD.b); ctx.stroke();
    ctx.setLineDash([]);
    [[sArr[hoverIdx], '#66bb6a'], [bArr[hoverIdx], '#38bdf8']].forEach(([val, col]) => {{
      ctx.beginPath(); ctx.arc(hx, yOf(val), 4, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    }});
  }}
}}

function startAnim() {{
  if (animId) cancelAnimationFrame(animId);
  const t0 = performance.now(), dur = 1400;
  function step(now) {{
    const u = Math.min(1, (now - t0) / dur);
    prog = 1 - Math.pow(1 - u, 3);
    draw();
    if (u < 1) animId = requestAnimationFrame(step);
  }}
  animId = requestAnimationFrame(step);
}}

function resetZoom() {{ vStart = 0; vEnd = Math.max(1, N - 1); draw(); }}

cv.addEventListener('mousemove', e => {{
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left;
  const plotW = r.width - PAD.l - PAD.r;
  if (dragX !== null) {{
    const dx = ((dragX - mx) / plotW) * (dragEnd - dragStart);
    let ns = dragStart + dx, ne = dragEnd + dx;
    if (ns < 0) {{ ne -= ns; ns = 0; }}
    if (ne > N - 1) {{ ns -= (ne - (N - 1)); ne = N - 1; }}
    vStart = Math.max(0, ns); vEnd = Math.min(N - 1, ne);
    draw(); return;
  }}
  const i0 = Math.floor(vStart), i1 = Math.ceil(vEnd);
  const idx = Math.round(i0 + ((mx - PAD.l) / plotW) * (i1 - i0));
  if (idx >= i0 && idx <= i1 && mx >= PAD.l && mx <= r.width - PAD.r) {{
    hoverIdx = idx;
    const mode = getMode();
    const sv = (mode === 'mtm' ? D.mtm : D.closed)[idx], bv = D.buy_hold[idx], alpha = sv - bv;
    tip.innerHTML = `<div style="font-weight:700;margin-bottom:2px">${{D.dates[idx]}}</div>`
      + `<div><span style="color:#66bb6a">&#9679;</span> Strategy: <b>${{fmtMoney(sv)}}</b></div>`
      + `<div><span style="color:#38bdf8">&#9679;</span> Buy &amp; Hold: <b>${{fmtMoney(bv)}}</b></div>`
      + `<div style="border-top:1px solid #374151;margin-top:3px;padding-top:3px;color:${{alpha>=0?'#66bb6a':'#f87171'}}">Alpha: <b>${{(alpha>=0?'+':'')+fmtMoney(alpha)}}</b></div>`;
    tip.style.display = 'block';
    const left = Math.min(r.width - 190, Math.max(PAD.l + 8, mx + 12));
    tip.style.left = left + 'px'; tip.style.top = '12px';
    draw();
  }} else {{
    hoverIdx = -1; tip.style.display = 'none'; draw();
  }}
}});
cv.addEventListener('mouseleave', () => {{ dragX = null; hoverIdx = -1; tip.style.display = 'none'; draw(); }});
cv.addEventListener('mousedown', e => {{ dragX = e.clientX - cv.getBoundingClientRect().left; dragStart = vStart; dragEnd = vEnd; }});
window.addEventListener('mouseup', () => {{ dragX = null; }});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, plotW = r.width - PAD.l - PAD.r;
  const frac = Math.max(0, Math.min(1, (mx - PAD.l) / plotW));
  const curSpan = vEnd - vStart;
  const factor = e.deltaY > 0 ? 1.18 : 0.84;
  const newSpan = Math.max(15, Math.min(N - 1, curSpan * factor));
  const anchor = vStart + curSpan * frac;
  vStart = Math.max(0, anchor - newSpan * frac);
  vEnd = Math.min(N - 1, vStart + newSpan);
  draw();
}}, {{ passive: false }});
window.addEventListener('resize', draw);
if (typeof ResizeObserver !== 'undefined') new ResizeObserver(draw).observe(stage);
startAnim();
</script>
</body>
</html>"""


def build_ohlcv_trades_html(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    symbol: str,
    title: str = "Visual Trades on OHLCV",
    metrics: Optional[Dict[str, Any]] = None,
    starting_equity: float = 100_000.0,
) -> str:
    """Zero-CDN interactive HiDPI Canvas OHLCV candlestick chart with Long/Short trade markers & ledger."""
    m = _ensure_full_metrics(metrics, trades, df, symbol, starting_equity)
    closed_dd = float(m.get("closed_trade_max_drawdown", m.get("max_drawdown", 0.0)))
    open_dd = float(m.get("open_trade_max_drawdown", closed_dd))
    total_comm = float(m.get("total_commission", 0.0))
    total_slip = float(m.get("total_slippage", 0.0))
    total_costs = float(m.get("total_trading_costs", total_comm + total_slip))
    long_profit = float(m.get("long_profit", 0.0))
    short_profit = float(m.get("short_profit", 0.0))
    sortino = float(m.get("sortino", 0.0))
    cagr_pct = float(m.get("cagr_pct", 0.0))
    calmar = float(m.get("calmar", 0.0))
    best_tr = float(m.get("biggest_winning_trade", 0.0))
    worst_tr = float(m.get("biggest_losing_trade", 0.0))
    best_day = float(m.get("biggest_winning_day", 0.0))
    worst_day = float(m.get("biggest_losing_day", 0.0))
    best_mo = float(m.get("biggest_winning_month", 0.0))
    worst_mo = float(m.get("biggest_losing_month", 0.0))
    dd_rec_time = html_lib.escape(str(m.get("dd_recovery_time", "0 days")))
    consec_wins = int(m.get("max_consecutive_wins", 0))
    consec_losses = int(m.get("max_consecutive_losses", 0))

    df_s = df.sort_values("Date").reset_index(drop=True)
    if trades:
        first_dt = pd.Timestamp(min(t["entry_time"] for t in trades))
        last_dt = pd.Timestamp(max(t["exit_time"] for t in trades))
        idx_start = max(0, int((df_s["Date"] >= first_dt).idxmax()) - 20)
        end_mask = df_s["Date"] <= last_dt + pd.Timedelta(days=10)
        idx_end = int(end_mask[end_mask].index[-1]) + 1 if end_mask.any() else len(df_s)
        sub = df_s.iloc[idx_start:idx_end].reset_index(drop=True)
    else:
        sub = df_s

    bars = []
    date_to_idx: Dict[str, int] = {}
    for bi, row in sub.iterrows():
        dt = pd.Timestamp(row["Date"])
        d_full = dt.strftime("%Y-%m-%d %H:%M:%S")
        d_day = dt.strftime("%Y-%m-%d")
        date_to_idx[d_full] = bi
        date_to_idx[d_day] = bi
        bars.append([
            d_day,
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
            round(float(row.get("Volume", 0.0)), 0),
        ])

    ledger = []
    ts_arr = sub["Date"].to_numpy()
    n_bars = len(bars)
    for i, t in enumerate(trades, start=1):
        et_str = str(t["entry_time"])
        xt_str = str(t["exit_time"])
        e_idx = date_to_idx.get(et_str)
        if e_idx is None:
            e_idx = date_to_idx.get(et_str[:10])
        if e_idx is None and n_bars > 0:
            e_idx = min(n_bars - 1, int(np.searchsorted(ts_arr, pd.Timestamp(et_str).to_datetime64(), side="left")))
        x_idx = date_to_idx.get(xt_str)
        if x_idx is None:
            x_idx = date_to_idx.get(xt_str[:10])
        if x_idx is None and n_bars > 0:
            x_idx = min(n_bars - 1, int(np.searchsorted(ts_arr, pd.Timestamp(xt_str).to_datetime64(), side="left")))
        is_long = str(t.get("side", "Long")).lower().startswith("l")
        ledger.append({
            "idx": i,
            "side": "Long" if is_long else "Short",
            "et": et_str[:10],
            "xt": xt_str[:10],
            "ei": int(e_idx or 0),
            "xi": int(x_idx or 0),
            "ep": round(float(t["entry_price"]), 2),
            "xp": round(float(t["exit_price"]), 2),
            "pnl": round(float(t.get("net_pnl", 0.0)), 2),
            "reason": str(t.get("exit_reason", "")),
        })

    safe_title = html_lib.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title} — StratGen</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: #111318; color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    overflow: hidden;
  }}
  .app {{
    display: flex; flex-direction: column; width: 100%; max-height: 1280px; overflow: hidden;
  }}
  .hdr {{
    flex: 0 0 auto;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px 12px;
    padding: 10px 42px 10px 12px; border-bottom: 1px solid #262c38; background: #171b22;
  }}
  .title {{ font-size: 13px; font-weight: 700; line-height: 1.3; }}
  .ohlc {{ font-size: 11px; color: #9ca3af; font-family: ui-monospace, monospace; margin-top: 2px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .btn {{
    background: #222834; color: #d1d5db; border: 1px solid #2f3747; border-radius: 4px;
    padding: 4px 9px; font-size: 11px; line-height: 1.2; cursor: pointer;
  }}
  .btn.active, .btn:hover {{ background: #2f384a; color: #fff; }}
  .main {{
    height: 680px; max-height: 680px;
    display: grid; grid-template-columns: 1fr 245px; overflow: hidden;
  }}
  .stage {{ position: relative; width: 100%; height: 680px; max-height: 680px; overflow: hidden; }}
  canvas {{ display: block; width: 100%; height: 680px; cursor: crosshair; }}
  .side {{
    height: 680px; max-height: 680px;
    border-left: 1px solid #262c38; background: #161a21;
    display: flex; flex-direction: column; overflow: hidden;
  }}
  .side-h {{
    flex: 0 0 28px; height: 28px;
    padding: 6px 10px; font-size: 10px; font-weight: 700; color: #9ca3af;
    text-transform: uppercase; border-bottom: 1px solid #262c38;
  }}
  .list {{
    height: 652px; max-height: 652px; overflow-y: auto; overscroll-behavior: contain;
  }}
  .row {{
    padding: 6px 10px; border-bottom: 1px solid #1f2430; cursor: pointer;
    font-size: 11px; display: flex; justify-content: space-between; align-items: center;
  }}
  .row:hover {{ background: #222836; }}
  .b {{ padding: 1px 5px; border-radius: 3px; font-size: 9px; font-weight: 700; margin-right: 4px; }}
  .b.l {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
  .b.s {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .pos {{ color: #4ade80; font-weight: 700; }} .neg {{ color: #f87171; font-weight: 700; }}
  .m {{ font-size: 10px; color: #8b95a5; margin-top: 1px; }}
  .mbar {{
    flex: 0 0 auto; display: flex; flex-wrap: wrap; gap: 6px 14px;
    padding: 6px 12px; background: #141820; border-bottom: 1px solid #262c38;
    font-size: 10.5px; color: #9ca3af; font-variant-numeric: tabular-nums;
  }}
  .mbar b {{ color: #e5e7eb; font-weight: 600; }}
  .mbar .pos {{ color: #4ade80; }} .mbar .neg {{ color: #f87171; }}
  @media (max-width: 640px) {{ .main {{ grid-template-columns: 1fr; }} .side {{ display: none; }} }}
</style>
</head>
<body>
  <div class="app">
  <div class="hdr">
    <div>
      <div class="title">{safe_title} ({html_lib.escape(symbol.upper())}) &middot; {len(ledger)} Trades</div>
      <div class="ohlc" id="ohlc">Hover bars to inspect OHLCV &middot; Scroll to zoom, drag to pan</div>
    </div>
    <div class="filters">
      <button class="btn active" onclick="filt('all',this)">All</button>
      <button class="btn" onclick="filt('Long',this)">L</button>
      <button class="btn" onclick="filt('Short',this)">S</button>
      <button class="btn" onclick="filt('win',this)">Win</button>
      <button class="btn" onclick="filt('loss',this)">Loss</button>
      <button class="btn" onclick="fitAll()">Fit</button>
    </div>
  </div>
  <div class="mbar">
    <span>Closed DD: <b class="neg">{_fmt_money(closed_dd)}</b></span>
    <span>Open DD: <b class="neg">{_fmt_money(open_dd)}</b></span>
    <span>Costs: <b class="neg">{_fmt_money(total_costs)}</b> (Comm {_fmt_money(total_comm)} / Slip {_fmt_money(total_slip)})</span>
    <span>Long/Short: <b class="{'pos' if long_profit >= 0 else 'neg'}">{_fmt_money(long_profit)}</b> / <b class="{'pos' if short_profit >= 0 else 'neg'}">{_fmt_money(short_profit)}</b></span>
    <span>Sortino: <b>{sortino:.2f}</b></span>
    <span>CAGR: <b class="{'pos' if cagr_pct >= 0 else 'neg'}">{cagr_pct:.2f}%</b></span>
    <span>Calmar: <b>{calmar:.2f}</b></span>
    <span>DD Recovery: <b>{dd_rec_time}</b></span>
    <span>Streaks: <b class="pos">{consec_wins}W</b>/<b class="neg">{consec_losses}L</b></span>
    <span>Best T/D/M: <b class="pos">{_fmt_money(best_tr, True)}</b> / <b class="pos">{_fmt_money(best_day, True)}</b> / <b class="pos">{_fmt_money(best_mo, True)}</b></span>
    <span>Worst T/D/M: <b class="neg">{_fmt_money(worst_tr)}</b> / <b class="neg">{_fmt_money(worst_day)}</b> / <b class="neg">{_fmt_money(worst_mo)}</b></span>
  </div>
  <div class="main">
    <div class="stage" id="stage"><canvas id="cv"></canvas></div>
    <div class="side">
      <div class="side-h">Trade Ledger (Click to Zoom)</div>
      <div class="list" id="list"></div>
    </div>
  </div>
  </div>

<script>
const BARS = {json.dumps(bars)};
const LEDGER = {json.dumps(ledger)};
const N = BARS.length;
const cv = document.getElementById('cv'), stage = document.getElementById('stage'), ohlcEl = document.getElementById('ohlc');
const ctx = cv.getContext('2d');
const PAD = {{ l: 10, r: 62, t: 16, b: 24 }};

let vStart = Math.max(0, N - 160), vEnd = Math.max(1, N - 1);
let hoverIdx = -1, dragX = null, dStart = 0, dEnd = 0;

function fitAll() {{ vStart = 0; vEnd = Math.max(1, N - 1); draw(); }}
function jump(ei, xi) {{
  const span = Math.max(24, (xi - ei) * 4);
  const mid = (ei + xi) / 2;
  vStart = Math.max(0, mid - span / 2);
  vEnd = Math.min(N - 1, vStart + span);
  draw();
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const W = stage.clientWidth, H = stage.clientHeight;
  if (W < 10 || H < 10) return;
  if (cv.width !== W * dpr || cv.height !== H * dpr) {{ cv.width = W * dpr; cv.height = H * dpr; }}
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (N < 1) return;

  const i0 = Math.max(0, Math.floor(vStart)), i1 = Math.min(N - 1, Math.ceil(vEnd));
  const span = Math.max(1, i1 - i0 + 1);
  let minP = Infinity, maxP = -Infinity, maxV = 1;
  for (let i = i0; i <= i1; i++) {{
    if (BARS[i][3] < minP) minP = BARS[i][3];
    if (BARS[i][2] > maxP) maxP = BARS[i][2];
    if (BARS[i][5] > maxV) maxV = BARS[i][5];
  }}
  const pPad = (maxP - minP) * 0.08 || 10;
  minP -= pPad; maxP += pPad;

  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const step = plotW / span;
  const cw = Math.max(1.5, Math.min(12, step * 0.65));
  const xOf = i => PAD.l + (i - i0 + 0.5) * step;
  const yOf = p => PAD.t + (1 - (p - minP) / (maxP - minP)) * (plotH * 0.86);

  // Grid
  ctx.strokeStyle = '#1e2430'; ctx.lineWidth = 1; ctx.fillStyle = '#8b95a5'; ctx.font = '10px sans-serif';
  for (let g = 0; g <= 4; g++) {{
    const p = minP + (maxP - minP) * (g / 4), y = yOf(p);
    ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(W - PAD.r, y); ctx.stroke();
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(p.toFixed(0), W - PAD.r + 5, y);
  }}
  const xTicks = Math.min(5, span);
  for (let t = 0; t <= xTicks; t++) {{
    const idx = Math.min(N - 1, Math.round(i0 + ((i1 - i0) * t) / Math.max(1, xTicks)));
    const x = xOf(idx);
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(BARS[idx][0].slice(2), x, H - PAD.b + 5);
  }}

  // Volume + Candles
  const volBase = H - PAD.b, volH = plotH * 0.14;
  for (let i = i0; i <= i1; i++) {{
    const [, o, h, l, c, v] = BARS[i];
    const x = xOf(i), up = c >= o;
    const vh = (v / maxV) * volH;
    ctx.fillStyle = up ? 'rgba(34,197,94,0.22)' : 'rgba(239,68,68,0.22)';
    ctx.fillRect(x - cw / 2, volBase - vh, cw, vh);

    ctx.strokeStyle = up ? '#22c55e' : '#ef4444';
    ctx.fillStyle = up ? '#22c55e' : '#ef4444';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, yOf(h)); ctx.lineTo(x, yOf(l)); ctx.stroke();
    const yO = yOf(o), yC = yOf(c);
    ctx.fillRect(x - cw / 2, Math.min(yO, yC), cw, Math.max(1.2, Math.abs(yC - yO)));
  }}

  // Trade markers & dotted connectors
  LEDGER.forEach(t => {{
    if (t.xi < i0 || t.ei > i1) return;
    const ex = xOf(t.ei), ey = yOf(t.ep), xx = xOf(t.xi), xy = yOf(t.xp);
    const isL = t.side === 'Long', win = t.pnl > 0;

    ctx.strokeStyle = win ? 'rgba(56,189,248,0.55)' : 'rgba(245,158,11,0.55)';
    ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(xx, xy); ctx.stroke();
    ctx.setLineDash([]);

    if (t.ei >= i0 && t.ei <= i1) {{
      const my = isL ? yOf(BARS[t.ei][3]) + 10 : yOf(BARS[t.ei][2]) - 10;
      ctx.fillStyle = isL ? '#22c55e' : '#ef4444';
      ctx.beginPath();
      if (isL) {{ ctx.moveTo(ex, my - 5); ctx.lineTo(ex - 4.5, my + 3); ctx.lineTo(ex + 4.5, my + 3); }}
      else {{ ctx.moveTo(ex, my + 5); ctx.lineTo(ex - 4.5, my - 3); ctx.lineTo(ex + 4.5, my - 3); }}
      ctx.closePath(); ctx.fill();
    }}
    if (t.xi >= i0 && t.xi <= i1) {{
      ctx.beginPath(); ctx.arc(xx, xy, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = win ? '#38bdf8' : '#f59e0b'; ctx.fill();
      if (span <= 90) {{
        ctx.fillStyle = win ? '#38bdf8' : '#f59e0b'; ctx.font = 'bold 9px sans-serif'; ctx.textAlign = 'center';
        ctx.fillText((t.pnl >= 0 ? '+' : '') + '$' + Math.round(t.pnl).toLocaleString(), xx, xy - 8);
      }}
    }}
  }});

  if (hoverIdx >= i0 && hoverIdx <= i1) {{
    const hx = xOf(hoverIdx);
    ctx.strokeStyle = 'rgba(229,231,235,0.3)'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, PAD.t); ctx.lineTo(hx, H - PAD.b); ctx.stroke();
    ctx.setLineDash([]);
  }}
}}

function renderList(arr) {{
  document.getElementById('list').innerHTML = arr.map(t => `
    <div class="row" onclick="jump(${{t.ei}},${{t.xi}})">
      <div>
        <span class="b ${{t.side==='Long'?'l':'s'}}">${{t.side[0]}}#${{t.idx}}</span><span>${{t.et}}</span>
        <div class="m">${{t.ep.toFixed(1)}} &rarr; ${{t.xp.toFixed(1)}}</div>
      </div>
      <div class="${{t.pnl>=0?'pos':'neg'}}">${{t.pnl>=0?'+':''}}$${{Math.round(t.pnl).toLocaleString()}}</div>
    </div>
  `).join('');
}}
function filt(m, btn) {{
  document.querySelectorAll('.filters .btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  let a = LEDGER;
  if (m === 'Long' || m === 'Short') a = LEDGER.filter(t => t.side === m);
  else if (m === 'win') a = LEDGER.filter(t => t.pnl > 0);
  else if (m === 'loss') a = LEDGER.filter(t => t.pnl <= 0);
  renderList(a);
}}

cv.addEventListener('mousemove', e => {{
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, plotW = r.width - PAD.l - PAD.r;
  if (dragX !== null) {{
    const dx = ((dragX - mx) / plotW) * (dEnd - dStart);
    let ns = dStart + dx, ne = dEnd + dx;
    if (ns < 0) {{ ne -= ns; ns = 0; }}
    if (ne > N - 1) {{ ns -= (ne - (N - 1)); ne = N - 1; }}
    vStart = Math.max(0, ns); vEnd = Math.min(N - 1, ne);
    draw(); return;
  }}
  const i0 = Math.floor(vStart), i1 = Math.ceil(vEnd);
  const idx = Math.floor(i0 + ((mx - PAD.l) / plotW) * (i1 - i0 + 1));
  if (idx >= i0 && idx <= i1 && idx >= 0 && idx < N) {{
    hoverIdx = idx;
    const [d, o, h, l, c, v] = BARS[idx];
    ohlcEl.textContent = `${{d}}  O:${{o}}  H:${{h}}  L:${{l}}  C:${{c}}  V:${{v.toLocaleString()}}`;
    draw();
  }}
}});
cv.addEventListener('mousedown', e => {{ dragX = e.clientX - cv.getBoundingClientRect().left; dStart = vStart; dEnd = vEnd; }});
window.addEventListener('mouseup', () => {{ dragX = null; }});
cv.addEventListener('mouseleave', () => {{ dragX = null; hoverIdx = -1; draw(); }});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, plotW = r.width - PAD.l - PAD.r;
  const frac = Math.max(0, Math.min(1, (mx - PAD.l) / plotW));
  const cur = vEnd - vStart, next = Math.max(18, Math.min(N - 1, cur * (e.deltaY > 0 ? 1.18 : 0.84)));
  const anc = vStart + cur * frac;
  vStart = Math.max(0, anc - next * frac); vEnd = Math.min(N - 1, vStart + next);
  draw();
}}, {{ passive: false }});
window.addEventListener('resize', draw);
if (typeof ResizeObserver !== 'undefined') new ResizeObserver(draw).observe(stage);
renderList(LEDGER);
draw();
</script>
</body>
</html>"""


def build_monte_carlo_html(
    mc_result: Dict[str, Any],
    title: str = "Monte Carlo Simulation",
) -> str:
    """Zero-CDN animated HiDPI Canvas Monte Carlo fan chart matching StratGenV3 Desktop."""
    cd = mc_result.get("chart_data") or {}
    sample_paths = cd.get("sample_paths") or []
    median_path = cd.get("median_path") or []
    original_path = cd.get("original_path") or []
    p05_path = cd.get("p05_path") or []
    p95_path = cd.get("p95_path") or []

    n_steps = len(median_path) if median_path else (len(original_path) if original_path else 0)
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
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0b1220; color: #f1f5f9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
  }}
  .top {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
  .ctrl {{ display: flex; align-items: center; gap: 10px; font-size: 11px; color: #94a3b8; }}
  .chk {{ display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }}
  .chk input {{ accent-color: #22c55e; }}
  .btn {{
    background: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 5px;
    padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #334155; }}
  .ttl {{ text-align: center; }}
  .ttl h1 {{ font-size: 15px; font-weight: 700; }}
  .ttl p {{ font-size: 11px; color: #94a3b8; }}
  .stage {{
    position: relative; background: #0f172a; border: 1px solid #1e293b;
    border-radius: 8px; height: 300px; width: 100%; overflow: hidden;
  }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; }}
  .tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(11,18,32,0.95); border: 1px solid #334155; border-radius: 6px;
    padding: 7px 10px; font-size: 11px; line-height: 1.5; z-index: 10; min-width: 170px;
  }}
  .stats {{
    display: flex; flex-wrap: wrap; gap: 8px;
  }}
  .card {{
    background: #0f172a; border: 1px solid #1e293b; border-radius: 6px;
    padding: 6px 11px; min-width: 108px; flex: 1 1 108px;
  }}
  .k {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.4px; }}
  .v {{ font-size: 14px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .gold {{ color: #facc15; }} .cyan {{ color: #38bdf8; }}
</style>
</head>
<body>
  <div class="top">
    <div class="ctrl">
      <button class="btn" onclick="replay()">&#9654; Replay</button>
      <label class="chk"><input type="checkbox" id="band" checked onchange="draw()"> 5th–95th</label>
      <label class="chk"><input type="checkbox" id="loop"> Loop</label>
    </div>
    <div class="ttl">
      <h1>{safe_title}</h1>
      <p>{sims:,} OOS Simulations &middot; {trades_n} Trades</p>
    </div>
    <div style="font-size:11px;color:#94a3b8">
      <span style="color:#facc15">&#9644;</span> Median &nbsp;
      <span style="color:#38bdf8">&#9644;</span> Original OOS
    </div>
  </div>
  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="tip" id="tip"></div>
  </div>
  <div class="stats">
    <div class="card"><div class="k">Median Profit</div><div class="v gold">${med_profit:,.2f}</div></div>
    <div class="card"><div class="k">Median DD</div><div class="v">${med_dd:,.2f}</div></div>
    <div class="card"><div class="k">Median Ret/DD</div><div class="v gold">{med_ret_dd:.2f}</div></div>
    <div class="card"><div class="k">Median Var</div><div class="v">{med_var:.3f}</div></div>
    <div class="card"><div class="k">95th Pct DD</div><div class="v">${p95_dd:,.2f}</div></div>
    <div class="card"><div class="k">Prob. Ruin</div><div class="v">{ruin_pct:.2f}%</div></div>
  </div>

<script>
const MC = {payload};
const N = MC.median.length || MC.original.length;
const cv = document.getElementById('cv'), stage = document.getElementById('stage'), tip = document.getElementById('tip');
const ctx = cv.getContext('2d');
const PAL = ['#38bdf8','#34d399','#a78bfa','#f472b6','#fb923c','#60a5fa','#4ade80','#c084fc','#2dd4bf','#f87171'];
const PAD = {{ l: 70, r: 16, t: 18, b: 28 }};

let prog = 1.0, animId = null, loopId = null, hoverIdx = -1;

let minY = Infinity, maxY = -Infinity;
const allArrays = [...MC.samples, MC.median, MC.original, MC.p05, MC.p95];
allArrays.forEach(a => a && a.forEach(v => {{ if (v < minY) minY = v; if (v > maxY) maxY = v; }}));
const yPad = (maxY - minY) * 0.06 || 1000;
minY -= yPad; maxY += yPad;

function fmt(v) {{ return (v < 0 ? '-$' : '$') + Math.abs(v).toLocaleString(undefined, {{minimumFractionDigits:0, maximumFractionDigits:0}}); }}

function drawPath(arr, limit, color, width, alpha, dash) {{
  if (!arr || arr.length < 2) return;
  const W = stage.clientWidth, H = stage.clientHeight;
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const xOf = i => PAD.l + (i / Math.max(1, N - 1)) * plotW;
  const yOf = v => PAD.t + (1 - (v - minY) / (maxY - minY)) * plotH;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  const end = Math.min(arr.length - 1, limit);
  for (let i = 0; i <= end; i++) {{
    const x = xOf(i), y = yOf(arr[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  ctx.restore();
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const W = stage.clientWidth, H = stage.clientHeight;
  if (W < 10 || H < 10) return;
  if (cv.width !== W * dpr || cv.height !== H * dpr) {{ cv.width = W * dpr; cv.height = H * dpr; }}
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (N < 2) return;

  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const xOf = i => PAD.l + (i / Math.max(1, N - 1)) * plotW;
  const yOf = v => PAD.t + (1 - (v - minY) / (maxY - minY)) * plotH;
  const lim = Math.max(1, Math.floor((N - 1) * prog));

  // Grid
  ctx.strokeStyle = '#162238'; ctx.lineWidth = 1; ctx.fillStyle = '#94a3b8'; ctx.font = '10px sans-serif';
  for (let g = 0; g <= 4; g++) {{
    const v = minY + (maxY - minY) * (g / 4), y = yOf(v);
    ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(W - PAD.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(fmt(v), PAD.l - 6, y);
  }}
  const xTicks = Math.min(6, N - 1);
  for (let t = 0; t <= xTicks; t++) {{
    const idx = Math.round(((N - 1) * t) / Math.max(1, xTicks)), x = xOf(idx);
    ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText('T' + idx, x, H - PAD.b + 6);
  }}

  // Spaghetti fan
  MC.samples.forEach((p, idx) => drawPath(p, lim, PAL[idx % PAL.length], 1.0, 0.25, null));

  // 5th-95th envelope
  if (document.getElementById('band').checked) {{
    drawPath(MC.p95, lim, '#94a3b8', 1.2, 0.6, [4, 4]);
    drawPath(MC.p05, lim, '#f87171', 1.2, 0.6, [4, 4]);
  }}

  // Original OOS (cyan) & Median (gold)
  drawPath(MC.original, lim, '#38bdf8', 2.2, 1.0, null);
  ctx.save();
  ctx.shadowColor = 'rgba(250,204,21,0.45)'; ctx.shadowBlur = 8;
  drawPath(MC.median, lim, '#facc15', 2.8, 1.0, null);
  ctx.restore();

  if (hoverIdx >= 0 && hoverIdx <= lim) {{
    const hx = xOf(hoverIdx);
    ctx.strokeStyle = 'rgba(241,245,249,0.35)'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, PAD.t); ctx.lineTo(hx, H - PAD.b); ctx.stroke();
    ctx.setLineDash([]);
    if (MC.median[hoverIdx] !== undefined) {{
      ctx.beginPath(); ctx.arc(hx, yOf(MC.median[hoverIdx]), 4, 0, Math.PI * 2); ctx.fillStyle = '#facc15'; ctx.fill();
    }}
    if (MC.original[hoverIdx] !== undefined) {{
      ctx.beginPath(); ctx.arc(hx, yOf(MC.original[hoverIdx]), 3.5, 0, Math.PI * 2); ctx.fillStyle = '#38bdf8'; ctx.fill();
    }}
  }}
}}

function replay() {{
  if (animId) cancelAnimationFrame(animId);
  if (loopId) {{ clearTimeout(loopId); loopId = null; }}
  const t0 = performance.now(), dur = 1900;
  function step(now) {{
    const u = Math.min(1, (now - t0) / dur);
    prog = 1 - Math.pow(1 - u, 3);
    draw();
    if (u < 1) animId = requestAnimationFrame(step);
    else if (document.getElementById('loop').checked) loopId = setTimeout(replay, 1800);
  }}
  animId = requestAnimationFrame(step);
}}

cv.addEventListener('mousemove', e => {{
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, plotW = r.width - PAD.l - PAD.r;
  const idx = Math.round(((mx - PAD.l) / plotW) * (N - 1));
  if (idx >= 0 && idx < N && mx >= PAD.l && mx <= r.width - PAD.r) {{
    hoverIdx = idx;
    tip.innerHTML = `<div style="font-weight:700;margin-bottom:2px">Trade #${{idx}}</div>`
      + `<div><span style="color:#facc15">&#9679;</span> Median: <b>${{fmt(MC.median[idx])}}</b></div>`
      + `<div><span style="color:#38bdf8">&#9679;</span> Original OOS: <b>${{fmt(MC.original[idx])}}</b></div>`
      + (MC.p95[idx] !== undefined ? `<div style="color:#94a3b8">95th / 5th: ${{fmt(MC.p95[idx])}} / ${{fmt(MC.p05[idx])}}</div>` : '');
    tip.style.display = 'block';
    tip.style.left = Math.min(r.width - 185, Math.max(PAD.l + 8, mx + 12)) + 'px';
    tip.style.top = '10px';
    draw();
  }} else {{
    hoverIdx = -1; tip.style.display = 'none'; draw();
  }}
}});
cv.addEventListener('mouseleave', () => {{ hoverIdx = -1; tip.style.display = 'none'; draw(); }});
window.addEventListener('resize', draw);
if (typeof ResizeObserver !== 'undefined') new ResizeObserver(draw).observe(stage);
replay();
</script>
</body>
</html>"""


def save_chart_html(
    workspace_dir: Path,
    filename: str,
    html_content: str,
    destination_path: Optional[str] = None,
) -> Path:
    """Write a standalone HTML chart artifact to `destination_path` or `<workspace_dir>/charts/<filename>`."""
    if destination_path:
        out = Path(destination_path)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        charts_dir = workspace_dir / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)
        out = charts_dir / filename
    out.write_text(html_content, encoding="utf-8")
    return out
