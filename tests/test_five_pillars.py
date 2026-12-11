"""End-to-end tests for StratGen 5 Chronological Pillars, Global Defaults, Anti-Leakage, and MCP Server."""

from pathlib import Path

from stratgen_skill.mcp_server import StratGenMcpServer, get_tools_for_profile
from stratgen_skill.router import StratGenRouter


def test_global_defaults_and_safe_rule_compiler(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    settings = router.dispatch("get_stratgen_settings")["settings"]
    assert settings["slippage_ticks"] == 2.0
    assert settings["round_trip_commission"] == 4.0
    assert settings["exit_on_bar_close"] is True
    assert settings["min_ret_dd"] == 2.0
    assert settings["max_dd_pct_of_principal"] == 10.0

    # Valid C# && syntax compiles cleanly
    ok = router.dispatch(
        "compile_strategy_rules",
        {"long_entry_expression": "ZSCORE(20) < -1.5 && Close > SMA(200)", "long_exit_expression": "ZSCORE(20) >= 0.0"},
    )
    assert ok["compiled"] is True

    # Malicious expression is blocked by AST whitelist
    bad = router.dispatch(
        "compile_strategy_rules",
        {"long_entry_expression": "__import__('os').system('echo pwned')"},
    )
    assert bad["compiled"] is False


def test_full_five_pillars_and_anti_leakage_holdout(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # Pillar 1: Signal discovery & custom signal
    sigs = router.dispatch("get_available_signals", {"category": "MeanReversionAndVolatility"})
    assert sigs["status"] == "success"
    assert "MeanReversionAndVolatility" in sigs["catalog"]

    # Pillar 2: Short-window 2-year initial backtest with Global Defaults
    p2 = router.dispatch(
        "run_backtest",
        {
            "symbol": "ES",
            "years": 2.0,
            "long_entry_expression": "ZSCORE(20) < -1.2",
            "long_exit_expression": "ZSCORE(20) >= 0.2",
        },
    )
    assert p2["status"] == "success"
    assert p2["global_rules_applied"]["slippage_ticks"] == 2.0
    assert p2["global_rules_applied"]["round_trip_commission"] == 4.0
    assert p2["global_rules_applied"]["exit_on_bar_close"] is True
    assert p2["metrics"]["trades_count"] > 0

    eval_p2 = router.dispatch("evaluate_backtest_results")
    assert eval_p2["status"] == "success"
    assert "passed_pillar2" in eval_p2

    # Pillar 3: 7-year Walk-Forward reserving final 6 months for Pillar 5B blind holdout
    p3 = router.dispatch(
        "run_walkforward_analysis",
        {
            "symbol": "ES",
            "years": 7.0,
            "windows": 5,
            "reserve_blind_holdout_months": 6,
            "long_entry_expression": "ZSCORE(20) < -1.2",
            "long_exit_expression": "ZSCORE(20) >= 0.2",
            "sl_grid": [1.5, 2.0],
            "pt_grid": [2.5, 3.5],
        },
    )
    assert p3["status"] == "success"
    assert p3["blind_holdout"]["reserved"] is True
    assert p3["blind_holdout"]["months"] == 6
    assert p3["wfo_end_date"] < p3["blind_holdout"]["holdout_start_date"]
    assert p3["oos_metrics"]["trades_count"] > 0

    # Pillar 4: 1,000-simulation Monte Carlo strictly on WFO OOS trades
    p4 = router.dispatch("run_monte_carlo_analysis", {"simulations": 1000, "oos_only": True})
    assert p4["status"] == "success"
    assert p4["simulations"] == 1000
    assert p4["oos_only_enforced"] is True
    assert "median_ret_dd" in p4

    # Pillar 5B: One-shot blind 6-month holdout succeeds once
    p5_first = router.dispatch("run_blind_holdout_backtest")
    assert p5_first["status"] == "success"
    assert p5_first["one_shot_consumed"] is True

    # Anti-leakage guard: Second call MUST be blocked!
    p5_second = router.dispatch("run_blind_holdout_backtest")
    assert p5_second["status"] == "error"
    assert p5_second.get("anti_leakage_block") is True


def test_mcp_jsonrpc_and_dynamic_profiles(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    discovery_tools = get_tools_for_profile("discovery")
    all_tools = get_tools_for_profile("all")
    assert len(discovery_tools) < len(all_tools)

    server = StratGenMcpServer(router=router, profile="discovery")
    init_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "stratgen-skill"

    list_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(list_resp["result"]["tools"]) == len(discovery_tools)

    call_resp = server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_stratgen_settings", "arguments": {}}}
    )
    assert call_resp["result"]["isError"] is False

    # Cloud Pro tool in Free mode returns graceful upgrade prompt
    cloud_resp = router.dispatch("cloud_workspace", {"action": "list"})
    assert cloud_resp["status"] == "upgrade_required"
