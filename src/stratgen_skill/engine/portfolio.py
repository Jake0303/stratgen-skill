"""Full 12-feature StratGenV3 Desktop Portfolio Lab parity (Correlation, Equity, Incubation, Combine L+S, Heatmap)."""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from stratgen_skill import __author__, __version__
from stratgen_skill.config import StratGenSettings
from stratgen_skill.engine.backtester import (
    TradeRecord,
    compute_performance_metrics,
    run_bar_close_backtest,
)
from stratgen_skill.engine.data import DataRegistry

__all__ = [
    "PortfolioManager",
    "compute_parameter_heatmap",
]


class PortfolioManager:
    """Manages local JSON portfolio state with full StratGenV3 Desktop Portfolio parity."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.portfolio_dir = workspace_dir / "portfolios"
        self.portfolio_dir.mkdir(parents=True, exist_ok=True)
        self.default_file = self.portfolio_dir / "default_portfolio.json"
        self.strategies: List[Dict[str, Any]] = []
        if self.default_file.exists():
            self.load(str(self.default_file))

    def add_strategy(
        self,
        name: str,
        symbol: str,
        timeframe: str,
        rules: Dict[str, Optional[str]],
        metrics: Dict[str, Any],
        trades: List[Dict[str, Any]],
        params: Optional[Dict[str, Any]] = None,
        start_date: str = "",
        end_date: str = "",
        added_on: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add a validated strategy entry to the portfolio and persist to disk."""
        has_long = bool(rules.get("long_entry"))
        has_short = bool(rules.get("short_entry"))
        side = "L+S" if (has_long and has_short) else ("Long" if has_long else ("Short" if has_short else "Unknown"))

        entry = {
            "id": str(uuid.uuid4())[:8],
            "strategy_name": name,
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "side": side,
            "net_profit": metrics.get("net_profit", 0.0),
            "max_drawdown": metrics.get("max_drawdown", 0.0),
            "ret_dd": metrics.get("ret_dd", 0.0),
            "sharpe": metrics.get("sharpe", 0.0),
            "trades_count": metrics.get("trades_count", len(trades)),
            "entry_params": params or {},
            "exit_params": {
                "stop_loss_pct": (params or {}).get("stop_loss_pct"),
                "profit_target_pct": (params or {}).get("profit_target_pct"),
                "trailing_stop_pct": (params or {}).get("trailing_stop_pct"),
                "exit_on_bar_close": True,
            },
            "rules": rules,
            "start_date": start_date,
            "end_date": end_date,
            "added_on": added_on or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "incub_pnl": 0.0,
            "incub_return_pct": 0.0,
            "daily_pnl": metrics.get("daily_pnl", {}),
            "trades": trades,
        }
        self.strategies.append(entry)
        self.save()
        return entry

    def find_strategy(self, identifier: str) -> Optional[Dict[str, Any]]:
        """Look up a portfolio strategy by its short ID or case-insensitive name."""
        ident = identifier.strip().lower()
        for s in self.strategies:
            if s["id"].lower() == ident or s["strategy_name"].lower() == ident:
                return s
        return None

    def remove_strategy(self, identifier: str) -> Dict[str, Any]:
        """Remove a strategy from the portfolio by ID or name and persist the update."""
        target = self.find_strategy(identifier)
        if not target:
            return {"status": "error", "error": f"Strategy '{identifier}' not found in portfolio."}
        self.strategies = [s for s in self.strategies if s["id"] != target["id"]]
        self.save()
        return {"status": "success", "removed": target["strategy_name"], "remaining": len(self.strategies)}

    def rename_strategy(self, identifier: str, new_name: str) -> Dict[str, Any]:
        """Rename an existing portfolio strategy and persist the change."""
        target = self.find_strategy(identifier)
        if not target:
            return {"status": "error", "error": f"Strategy '{identifier}' not found in portfolio."}
        old_name = target["strategy_name"]
        target["strategy_name"] = new_name.strip()
        self.save()
        return {"status": "success", "id": target["id"], "old_name": old_name, "new_name": target["strategy_name"]}

    def clear(self) -> Dict[str, Any]:
        """Remove all strategies from the active portfolio and persist an empty list."""
        count = len(self.strategies)
        self.strategies = []
        self.save()
        return {"status": "success", "cleared_count": count}

    def save(self, portfolio_file: Optional[str] = None) -> Dict[str, Any]:
        """Serialize the current portfolio strategies list to a JSON file."""
        path = Path(portfolio_file) if portfolio_file else self.default_file
        if not path.is_absolute():
            path = self.portfolio_dir / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.strategies, indent=2), encoding="utf-8")
        return {"status": "success", "saved_path": str(path), "count": len(self.strategies)}

    def load(self, portfolio_file: Optional[str] = None) -> Dict[str, Any]:
        """Load portfolio strategies from a JSON file on disk."""
        path = Path(portfolio_file) if portfolio_file else self.default_file
        if not path.is_absolute():
            path = self.portfolio_dir / path
        if not path.exists():
            return {"status": "error", "error": f"Portfolio file not found: {path}"}
        self.strategies = json.loads(path.read_text(encoding="utf-8"))
        return {"status": "success", "loaded_path": str(path), "count": len(self.strategies)}

    def get_summary(self, principal_account_size: float = 100_000.0) -> Dict[str, Any]:
        """Return per-strategy metadata rows alongside combined portfolio performance metrics."""
        combined_trades = self.get_all_trades()
        combined_metrics = compute_performance_metrics(
            trades=[TradeRecord(**t) for t in combined_trades],
            principal_account_size=principal_account_size,
        )
        rows = [
            {
                "id": s["id"],
                "strategy_name": s["strategy_name"],
                "symbol": s["symbol"],
                "side": s["side"],
                "net_profit": s["net_profit"],
                "max_drawdown": s["max_drawdown"],
                "ret_dd": s["ret_dd"],
                "sharpe": s["sharpe"],
                "trades_count": s["trades_count"],
                "start_date": s["start_date"],
                "end_date": s["end_date"],
                "added_on": s["added_on"],
                "incub_pnl": s.get("incub_pnl", 0.0),
                "incub_return_pct": s.get("incub_return_pct", 0.0),
            }
            for s in self.strategies
        ]
        return {
            "status": "success",
            "strategy_count": len(rows),
            "strategies": rows,
            "combined_portfolio_metrics": {
                k: v for k, v in combined_metrics.items() if k not in ("equity_curve", "daily_pnl")
            },
        }

    def get_all_trades(self) -> List[Dict[str, Any]]:
        """Aggregate and chronologically sort all closed trades across portfolio strategies."""
        all_t: List[Dict[str, Any]] = []
        for s in self.strategies:
            all_t.extend(s.get("trades", []))
        all_t.sort(key=lambda t: t.get("exit_time", ""))
        return all_t

    def get_equity_curve(
        self,
        principal_account_size: float = 100_000.0,
        export_html: bool = False,
    ) -> Dict[str, Any]:
        """Compute the combined portfolio equity curve, institutional KPIs, and optional HTML report."""
        combined_trades = self.get_all_trades()
        metrics = compute_performance_metrics(
            trades=[TradeRecord(**t) for t in combined_trades],
            principal_account_size=principal_account_size,
        )
        html_path: Optional[str] = None
        if export_html and metrics["equity_curve"]:
            html_file = self.portfolio_dir / "portfolio_equity_report.html"
            pts = metrics["equity_curve"]
            labels = json.dumps([p["time"][:10] for p in pts])
            eq_vals = json.dumps([p["equity"] for p in pts])
            html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>StratGen Portfolio Equity Curve</title>
<style>body{{background:#0b1020;color:#e6edf7;font-family:system-ui,sans-serif;padding:24px}}
.card{{background:#131b31;border:1px solid #263355;border-radius:12px;padding:20px;max-width:1040px;margin:auto}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin-bottom:16px}}
.kpi{{background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:8px 10px}}
.kpi div{{font-size:10px;color:#94a3b8;text-transform:uppercase}}
.kpi strong{{font-size:14px;color:#38bdf8}}
.kpi small{{display:block;font-size:10px;color:#94a3b8;margin-top:2px}}</style>
</head><body><div class="card"><h2>StratGen Combined Portfolio Equity</h2>
<div class="kpis">
<div class="kpi"><div>Net Profit</div><strong>${metrics['net_profit']:,.2f}</strong><small>Ret/DD {metrics['ret_dd']}</small></div>
<div class="kpi"><div>Closed-Trade Max DD</div><strong>${metrics['closed_trade_max_drawdown']:,.2f}</strong><small>{metrics['closed_trade_max_drawdown_pct']}%</small></div>
<div class="kpi"><div>Open-Trade Max DD</div><strong>${metrics['open_trade_max_drawdown']:,.2f}</strong><small>{metrics['open_trade_max_drawdown_pct']}%</small></div>
<div class="kpi"><div>Sharpe / Sortino</div><strong>{metrics['sharpe']} / {metrics['sortino']}</strong></div>
<div class="kpi"><div>CAGR / Calmar</div><strong>{metrics['cagr_pct']}% / {metrics['calmar']}</strong></div>
<div class="kpi"><div>Trading Costs</div><strong>${metrics['total_trading_costs']:,.2f}</strong><small>Comm ${metrics['total_commission']:,.2f} · Slip ${metrics['total_slippage']:,.2f}</small></div>
<div class="kpi"><div>Long vs. Short Profit</div><strong>${metrics['long_profit']:,.2f} / ${metrics['short_profit']:,.2f}</strong><small>L: {metrics['long_trades_count']} · S: {metrics['short_trades_count']}</small></div>
<div class="kpi"><div>DD Recovery Time</div><strong>{metrics['dd_recovery_time']}</strong></div>
<div class="kpi"><div>Consecutive Streaks</div><strong>{metrics['max_consecutive_wins']}W / {metrics['max_consecutive_losses']}L</strong></div>
<div class="kpi"><div>Biggest Win T / D / M</div><strong>${metrics['biggest_winning_trade']:,.2f}</strong><small>D: ${metrics['biggest_winning_day']:,.2f} · M: ${metrics['biggest_winning_month']:,.2f}</small></div>
<div class="kpi"><div>Biggest Loss T / D / M</div><strong>${metrics['biggest_losing_trade']:,.2f}</strong><small>D: ${metrics['biggest_losing_day']:,.2f} · M: ${metrics['biggest_losing_month']:,.2f}</small></div>
</div>
<canvas id="c" width="980" height="360"></canvas>
<script>
const vals={eq_vals}; const ctx=document.getElementById('c').getContext('2d');
const min=Math.min(...vals), max=Math.max(...vals), span=Math.max(1,max-min);
ctx.strokeStyle='#38bdf8'; ctx.lineWidth=2; ctx.beginPath();
vals.forEach((v,i)=>{{const x=(i/(Math.max(1,vals.length-1)))*960+10; const y=340-((v-min)/span)*310; i?ctx.lineTo(x,y):ctx.moveTo(x,y);}});
ctx.stroke();
</script></div></body></html>"""
            html_file.write_text(html, encoding="utf-8")
            html_path = str(html_file)

        return {
            "status": "success",
            "strategy_count": len(self.strategies),
            "net_profit": metrics["net_profit"],
            "max_drawdown": metrics["max_drawdown"],
            "max_drawdown_pct": metrics["max_drawdown_pct"],
            "closed_trade_max_drawdown": metrics["closed_trade_max_drawdown"],
            "closed_trade_max_drawdown_pct": metrics["closed_trade_max_drawdown_pct"],
            "open_trade_max_drawdown": metrics["open_trade_max_drawdown"],
            "open_trade_max_drawdown_pct": metrics["open_trade_max_drawdown_pct"],
            "total_commission": metrics["total_commission"],
            "total_slippage": metrics["total_slippage"],
            "total_trading_costs": metrics["total_trading_costs"],
            "long_profit": metrics["long_profit"],
            "short_profit": metrics["short_profit"],
            "ret_dd": metrics["ret_dd"],
            "sharpe": metrics["sharpe"],
            "sortino": metrics["sortino"],
            "cagr_pct": metrics["cagr_pct"],
            "calmar": metrics["calmar"],
            "biggest_winning_trade": metrics["biggest_winning_trade"],
            "biggest_losing_trade": metrics["biggest_losing_trade"],
            "biggest_winning_day": metrics["biggest_winning_day"],
            "biggest_losing_day": metrics["biggest_losing_day"],
            "biggest_winning_month": metrics["biggest_winning_month"],
            "biggest_losing_month": metrics["biggest_losing_month"],
            "dd_recovery_days": metrics["dd_recovery_days"],
            "dd_recovery_time": metrics["dd_recovery_time"],
            "max_consecutive_wins": metrics["max_consecutive_wins"],
            "max_consecutive_losses": metrics["max_consecutive_losses"],
            "equity_points": len(metrics["equity_curve"]),
            "equity_curve": metrics["equity_curve"],
            "html_report_path": html_path,
        }

    def run_correlation(
        self,
        strategy_names: Optional[List[str]] = None,
        metric: str = "DailyPnL",
    ) -> Dict[str, Any]:
        """Compute a pairwise Pearson correlation matrix across portfolio strategies (DailyPnL or EquityCurve)."""
        selected = self.strategies
        if strategy_names:
            wanted = {n.strip().lower() for n in strategy_names}
            selected = [s for s in self.strategies if s["strategy_name"].lower() in wanted or s["id"].lower() in wanted]

        if len(selected) < 2:
            return {
                "status": "error",
                "error": "At least 2 portfolio strategies are required to compute a correlation matrix.",
            }

        series_map: Dict[str, pd.Series] = {}
        for s in selected:
            daily = s.get("daily_pnl", {})
            ser = pd.Series(daily, dtype=np.float64)
            ser.index = pd.to_datetime(ser.index)
            if metric == "EquityCurve":
                ser = ser.sort_index().cumsum()
            series_map[s["strategy_name"]] = ser

        df = pd.DataFrame(series_map).fillna(0.0)
        corr_df = df.corr(method="pearson").fillna(0.0).round(4)

        names = list(corr_df.columns)
        matrix = {row: {col: float(corr_df.loc[row, col]) for col in names} for row in names}
        off_diag = [
            float(corr_df.iloc[i, j])
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
        avg_corr = round(float(np.mean(off_diag)), 4) if off_diag else 0.0
        max_corr = round(float(np.max(off_diag)), 4) if off_diag else 0.0

        return {
            "status": "success",
            "metric": metric,
            "strategies": names,
            "average_pairwise_correlation": avg_corr,
            "max_pairwise_correlation": max_corr,
            "diversification_assessment": "Good (< 0.35)" if max_corr < 0.35 else "Moderate/Concentrated (>= 0.35)",
            "correlation_matrix": matrix,
        }

    def combine_long_short(
        self,
        long_identifier: str,
        short_identifier: str,
        combined_name: Optional[str] = None,
        principal_account_size: float = 100_000.0,
    ) -> Dict[str, Any]:
        """Merge a Long-only and a Short-only portfolio strategy into a unified Long+Short entry."""
        long_s = self.find_strategy(long_identifier)
        short_s = self.find_strategy(short_identifier)
        if not long_s or not short_s:
            return {
                "status": "error",
                "error": f"Could not find both strategies ('{long_identifier}', '{short_identifier}') in portfolio.",
            }

        merged_rules = {
            "long_entry": long_s.get("rules", {}).get("long_entry"),
            "long_exit": long_s.get("rules", {}).get("long_exit"),
            "short_entry": short_s.get("rules", {}).get("short_entry"),
            "short_exit": short_s.get("rules", {}).get("short_exit"),
        }
        merged_trades = sorted(
            long_s.get("trades", []) + short_s.get("trades", []),
            key=lambda t: t.get("exit_time", ""),
        )
        metrics = compute_performance_metrics(
            trades=[TradeRecord(**t) for t in merged_trades],
            principal_account_size=principal_account_size,
        )
        name = combined_name or f"{long_s['strategy_name']}_PLUS_{short_s['strategy_name']}_LS"
        entry = self.add_strategy(
            name=name,
            symbol=long_s["symbol"],
            timeframe=long_s["timeframe"],
            rules=merged_rules,
            metrics=metrics,
            trades=merged_trades,
            params={
                "long_source": long_s["strategy_name"],
                "short_source": short_s["strategy_name"],
                "stop_loss_pct": long_s.get("exit_params", {}).get("stop_loss_pct"),
                "profit_target_pct": long_s.get("exit_params", {}).get("profit_target_pct"),
            },
            start_date=min(long_s.get("start_date", ""), short_s.get("start_date", "")),
            end_date=max(long_s.get("end_date", ""), short_s.get("end_date", "")),
        )
        return {
            "status": "success",
            "combined_strategy": {
                "id": entry["id"],
                "strategy_name": entry["strategy_name"],
                "side": entry["side"],
                "net_profit": entry["net_profit"],
                "max_drawdown": entry["max_drawdown"],
                "ret_dd": entry["ret_dd"],
                "sharpe": entry["sharpe"],
                "trades_count": entry["trades_count"],
                "rules": merged_rules,
            },
        }

    def check_incubation(
        self,
        data_registry: DataRegistry,
        settings: StratGenSettings,
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Desktop 'Check PnL' parity: evaluates each portfolio strategy on bars after its Added On date."""
        results = []
        for s in self.strategies:
            added_on = s.get("added_on")
            df = data_registry.load_bars(
                symbol=s["symbol"],
                timeframe=s.get("timeframe", "Daily"),
                start_date=added_on,
                end_date=as_of_date,
            )
            if len(df) < 30:
                results.append(
                    {
                        "id": s["id"],
                        "strategy_name": s["strategy_name"],
                        "added_on": added_on,
                        "incubation_bars": len(df),
                        "incub_pnl": 0.0,
                        "incub_return_pct": 0.0,
                        "status": "awaiting_more_incubation_bars",
                    }
                )
                continue

            trial_cfg = deepcopy(settings)
            if s.get("exit_params", {}).get("stop_loss_pct") is not None:
                trial_cfg.stop_loss_pct = s["exit_params"]["stop_loss_pct"]
            if s.get("exit_params", {}).get("profit_target_pct") is not None:
                trial_cfg.profit_target_pct = s["exit_params"]["profit_target_pct"]

            res = run_bar_close_backtest(
                df=df,
                symbol=s["symbol"],
                long_entry_expr=s.get("rules", {}).get("long_entry"),
                short_entry_expr=s.get("rules", {}).get("short_entry"),
                long_exit_expr=s.get("rules", {}).get("long_exit"),
                short_exit_expr=s.get("rules", {}).get("short_exit"),
                settings=trial_cfg,
                is_oos=True,
            )
            inc_pnl = res["metrics"]["net_profit"]
            inc_pct = round((inc_pnl / settings.principal_account_size) * 100.0, 2)
            s["incub_pnl"] = inc_pnl
            s["incub_return_pct"] = inc_pct
            results.append(
                {
                    "id": s["id"],
                    "strategy_name": s["strategy_name"],
                    "added_on": added_on,
                    "incubation_bars": len(df),
                    "incub_trades": res["metrics"]["trades_count"],
                    "incub_pnl": inc_pnl,
                    "incub_return_pct": inc_pct,
                    "status": "profitable" if inc_pnl > 0 else "drawdown_or_flat",
                }
            )
        self.save()
        return {"status": "success", "checked_count": len(results), "incubation_results": results}


def compute_parameter_heatmap(
    df: pd.DataFrame,
    symbol: str,
    rules: Dict[str, Optional[str]],
    settings: StratGenSettings,
    param_x: str = "stop_loss_pct",
    param_y: str = "profit_target_pct",
    x_values: Optional[List[float]] = None,
    y_values: Optional[List[float]] = None,
    metric: str = "Ret/DD",
) -> Dict[str, Any]:
    """Generate a 2D parameter sensitivity heatmap matrix for plateau analysis."""
    xs = x_values or [0.75, 1.0, 1.5, 2.0, 2.5]
    ys = y_values or [1.5, 2.0, 3.0, 4.0, 5.0]

    metric_key_map = {
        "Ret/DD": "ret_dd",
        "OOS Ret/DD": "ret_dd",
        "Sharpe": "sharpe",
        "Net Profit": "net_profit",
        "Max Drawdown": "max_drawdown",
        "Trades": "trades_count",
    }
    mkey = metric_key_map.get(metric, "ret_dd")

    grid: List[Dict[str, Any]] = []
    best_cell: Optional[Dict[str, Any]] = None

    for xv in xs:
        row_vals: Dict[str, float] = {}
        for yv in ys:
            trial_cfg = deepcopy(settings)
            if hasattr(trial_cfg, param_x):
                setattr(trial_cfg, param_x, float(xv))
            if hasattr(trial_cfg, param_y):
                setattr(trial_cfg, param_y, float(yv))
            res = run_bar_close_backtest(
                df=df,
                symbol=symbol,
                long_entry_expr=rules.get("long_entry"),
                short_entry_expr=rules.get("short_entry"),
                long_exit_expr=rules.get("long_exit"),
                short_exit_expr=rules.get("short_exit"),
                settings=trial_cfg,
            )
            val = float(res["metrics"][mkey])
            row_vals[str(yv)] = round(val, 3)
            if best_cell is None or val > best_cell["value"]:
                best_cell = {param_x: xv, param_y: yv, "metric": metric, "value": round(val, 3)}
        grid.append({param_x: xv, "values": row_vals})

    return {
        "status": "success",
        "symbol": symbol.upper(),
        "parameter_x": param_x,
        "parameter_y": param_y,
        "metric": metric,
        "x_values": xs,
        "y_values": ys,
        "best_cell": best_cell,
        "matrix": grid,
    }
