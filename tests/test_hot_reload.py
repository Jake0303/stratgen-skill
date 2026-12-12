"""Tests for automatic in-place hot-reload in StratGenMcpServer."""

from pathlib import Path

from stratgen_skill.mcp_server import StratGenMcpServer
from stratgen_skill.router import StratGenRouter


def test_mcp_server_auto_hot_reload_preserves_state(tmp_path: Path, monkeypatch):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")
    router.settings.contracts = 3
    server = StratGenMcpServer(router=router, profile="all")

    # No file modified -> returns False
    assert server.auto_reload_if_changed() is False

    # Simulate an older loaded mtime so a reload is triggered
    server._loaded_mtime_ns = 0
    reloaded = server.auto_reload_if_changed()
    assert reloaded is True
    assert server._loaded_mtime_ns > 0
    # In-memory session state is preserved across hot-reload
    assert server.router.settings.contracts == 3
    assert server.router.workspace_dir == tmp_path

    # Opt-out env var disables hot-reload
    monkeypatch.setenv("STRATGEN_NO_HOT_RELOAD", "1")
    server._loaded_mtime_ns = 0
    assert server.auto_reload_if_changed() is False
