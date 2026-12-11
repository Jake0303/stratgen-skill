"""Unit tests for the cached GitHub version checker and MCP update notice wiring."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any, Dict

import pytest

from stratgen_skill import __version__, updater
from stratgen_skill.mcp_server import StratGenMcpServer
from stratgen_skill.router import StratGenRouter


def test_parse_version_and_comparison() -> None:
    assert updater.parse_version("0.7.0") == (0, 7, 0)
    assert updater.parse_version("v1.2.3\n") == (1, 2, 3)
    assert updater.parse_version("2.0") == (2, 0, 0)
    assert updater.parse_version("not-a-version") is None

    assert updater.is_newer_version("0.8.0", "0.7.0") is True
    assert updater.is_newer_version("v1.0.0", "0.9.9") is True
    assert updater.is_newer_version("0.7.0", "0.7.0") is False
    assert updater.is_newer_version("0.6.9", "0.7.0") is False
    assert updater.is_newer_version("invalid", "0.7.0") is False


def test_version_file_matches_package_version() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    version_file = repo_root / "VERSION"
    pyproject_file = repo_root / "pyproject.toml"
    assert version_file.exists()
    assert version_file.read_text(encoding="utf-8").strip() == __version__
    assert f'version = "{__version__}"' in pyproject_file.read_text(encoding="utf-8")
    for manifest in (repo_root / ".antigravity" / "plugin.json", repo_root / ".claude-plugin" / "plugin.json"):
        if manifest.exists():
            assert json.loads(manifest.read_text(encoding="utf-8")).get("version") == __version__


def test_check_for_updates_caches_within_ttl_and_refreshes_after_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STRATGEN_NO_UPDATE_CHECK", raising=False)
    cache_path = tmp_path / "update_check.json"

    calls = {"count": 0, "remote": "0.7.0"}

    def fake_fetch(url: str, current_version: str, timeout: float) -> str:
        calls["count"] += 1
        return calls["remote"]

    monkeypatch.setattr(updater, "_fetch_remote_version", fake_fetch)

    # First check hits network and caches result
    res1 = updater.check_for_updates(
        current_version="0.7.0", cache_path=cache_path, ttl_seconds=3600, now=1000.0
    )
    assert calls["count"] == 1
    assert res1["from_cache"] is False
    assert res1["update_available"] is False

    # Within TTL: uses cache without hitting network
    calls["remote"] = "0.8.0"
    res2 = updater.check_for_updates(
        current_version="0.7.0", cache_path=cache_path, ttl_seconds=3600, now=2000.0
    )
    assert calls["count"] == 1
    assert res2["from_cache"] is True
    assert res2["update_available"] is False

    # After TTL expires (e.g., stale open conversation): re-fetches and detects 0.8.0
    res3 = updater.check_for_updates(
        current_version="0.7.0", cache_path=cache_path, ttl_seconds=3600, now=5000.0
    )
    assert calls["count"] == 2
    assert res3["from_cache"] is False
    assert res3["update_available"] is True
    assert res3["latest_version"] == "0.8.0"
    assert "upgrade_command" in res3


def test_check_for_updates_fails_silently_when_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STRATGEN_NO_UPDATE_CHECK", raising=False)
    cache_path = tmp_path / "update_check.json"

    def fail_fetch(url: str, current_version: str, timeout: float) -> str:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(updater, "_fetch_remote_version", fail_fetch)

    res = updater.check_for_updates(current_version="0.7.0", cache_path=cache_path, now=1000.0)
    assert res["status"] == "offline"
    assert res["update_available"] is False
    assert res["latest_version"] is None


def test_opt_out_env_var_disables_automatic_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRATGEN_NO_UPDATE_CHECK", "1")
    cache_path = tmp_path / "update_check.json"

    called = {"count": 0}

    def fake_fetch(url: str, current_version: str, timeout: float) -> str:
        called["count"] += 1
        return "9.9.9"

    monkeypatch.setattr(updater, "_fetch_remote_version", fake_fetch)

    res_auto = updater.check_for_updates(force=False, current_version="0.7.0", cache_path=cache_path)
    assert res_auto["status"] == "disabled"
    assert res_auto["update_available"] is False
    assert called["count"] == 0

    # Explicit force=True still works when user manually asks to check
    res_manual = updater.check_for_updates(force=True, current_version="0.7.0", cache_path=cache_path)
    assert res_manual["update_available"] is True
    assert res_manual["latest_version"] == "9.9.9"
    assert called["count"] == 1


def test_router_and_mcp_surface_update_notice_once_per_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STRATGEN_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("STRATGEN_CONFIG_DIR", str(tmp_path / "cfg"))

    state: Dict[str, Any] = {"latest": "0.8.0"}

    def fake_check_for_updates(force: bool = False, **kwargs: Any) -> Dict[str, Any]:
        return {
            "status": "ok",
            "current_version": "0.7.0",
            "latest_version": state["latest"],
            "update_available": True,
            "from_cache": not force,
            "checked_at": 123456,
            "repo_url": updater.DEFAULT_REPO_URL,
            "upgrade_command": "git pull && pip install -e .",
            "message": f"Update available: v{state['latest']}",
        }

    monkeypatch.setattr("stratgen_skill.router.check_for_updates", fake_check_for_updates)

    router = StratGenRouter(workspace_dir=tmp_path / "ws", mode="local")
    server = StratGenMcpServer(router=router, profile="discovery")

    # tools/list exposes check_for_updates
    list_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert "check_for_updates" in tool_names

    # First tool call includes update_available notice
    call1 = server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_stratgen_settings", "arguments": {}}}
    )
    payload1 = json.loads(call1["result"]["content"][0]["text"])
    assert "update_available" in payload1
    assert payload1["update_available"]["latest_version"] == "0.8.0"

    # Second tool call for the same version does NOT spam the notice
    call2 = server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_stratgen_settings", "arguments": {}}}
    )
    payload2 = json.loads(call2["result"]["content"][0]["text"])
    assert "update_available" not in payload2

    # If a newer version drops later in the same stale conversation, it notifies once for 0.9.0
    state["latest"] = "0.9.0"
    call3 = server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_stratgen_settings", "arguments": {}}}
    )
    payload3 = json.loads(call3["result"]["content"][0]["text"])
    assert payload3["update_available"]["latest_version"] == "0.9.0"

    # Explicit check_for_updates tool returns full check payload without duplicate wrapper
    call4 = server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "check_for_updates", "arguments": {"force": True}}}
    )
    payload4 = json.loads(call4["result"]["content"][0]["text"])
    assert payload4["update_available"] is True
    assert payload4["latest_version"] == "0.9.0"
