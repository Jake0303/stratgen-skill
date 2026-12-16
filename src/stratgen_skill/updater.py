"""Lightweight, cached GitHub version checker for stratgen-skill.

Fetches the raw ``VERSION`` file from GitHub (avoiding GitHub API rate limits)
with a short timeout and caches the result locally for 12 hours. Never raises
on network/offline failures so trading research is never blocked.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from stratgen_skill import __author__, __version__

__all__ = [
    "DEFAULT_REPO_URL",
    "DEFAULT_VERSION_URL",
    "DEFAULT_TTL_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "parse_version",
    "is_newer_version",
    "check_for_updates",
    "build_update_notice",
]


DEFAULT_REPO_URL = "https://github.com/Jake0303/stratgen-skill"
DEFAULT_VERSION_URL = "https://raw.githubusercontent.com/Jake0303/stratgen-skill/main/VERSION"
DEFAULT_TTL_SECONDS = 12 * 3600  # 12 hours
DEFAULT_TIMEOUT_SECONDS = 1.5

_SEMVER_RE = re.compile(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def _default_cache_path() -> Path:
    base = Path(os.environ.get("STRATGEN_CONFIG_DIR", Path.home() / ".stratgen"))
    base.mkdir(parents=True, exist_ok=True)
    return base / "update_check.json"


def _is_disabled_by_env() -> bool:
    val = os.environ.get("STRATGEN_NO_UPDATE_CHECK", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _resolve_ttl_seconds(ttl_seconds: Optional[int]) -> int:
    if ttl_seconds is not None:
        return max(0, int(ttl_seconds))
    env_ttl = os.environ.get("STRATGEN_UPDATE_CHECK_TTL_SECONDS")
    if env_ttl:
        try:
            return max(0, int(env_ttl))
        except ValueError:
            pass
    return DEFAULT_TTL_SECONDS


def parse_version(version_str: str) -> Optional[Tuple[int, int, int]]:
    """Parse a semantic version string like '0.7.0' or 'v1.2.3' into a 3-tuple."""
    if not version_str or not isinstance(version_str, str):
        return None
    match = _SEMVER_RE.match(version_str.strip())
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if ``latest`` is strictly greater than ``current``."""
    latest_tuple = parse_version(latest)
    current_tuple = parse_version(current)
    if latest_tuple is None or current_tuple is None:
        return False
    return latest_tuple > current_tuple


def _fetch_remote_version(url: str, current_version: str, timeout: float) -> Optional[str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"stratgen-skill/{current_version}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(256).decode("utf-8", errors="ignore").strip()
    first_line = raw.splitlines()[0].strip() if raw else ""
    if parse_version(first_line) is None:
        return None
    return first_line.lstrip("v")


def _read_cache(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def _write_cache(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _format_result(
    current_version: str,
    latest_version: Optional[str],
    checked_at: float,
    from_cache: bool,
    status: str = "ok",
    error: Optional[str] = None,
) -> Dict[str, Any]:
    update_available = bool(latest_version and is_newer_version(latest_version, current_version))
    upgrade_cmd = "git pull && pip install -e .  # or: pip install -U git+https://github.com/Jake0303/stratgen-skill.git"
    result: Dict[str, Any] = {
        "status": status,
        "current_version": current_version,
        "latest_version": latest_version,
        "update_available": update_available,
        "from_cache": from_cache,
        "checked_at": int(checked_at),
        "repo_url": DEFAULT_REPO_URL,
    }
    if update_available:
        result["upgrade_command"] = upgrade_cmd
        result["message"] = (
            f"Update available for stratgen-skill: v{latest_version} (installed: v{current_version}). "
            f"Run `{upgrade_cmd}`, then restart the MCP server and start a new chat so SKILL.md reloads."
        )
    elif status == "disabled":
        result["message"] = "Automatic update checks are disabled via STRATGEN_NO_UPDATE_CHECK."
    elif error:
        result["error"] = error
        result["message"] = f"Update check skipped ({error})."
    else:
        result["message"] = f"stratgen-skill v{current_version} is up to date."
    return result


def check_for_updates(
    force: bool = False,
    current_version: Optional[str] = None,
    cache_path: Optional[Path] = None,
    version_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ttl_seconds: Optional[int] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Check GitHub for a newer stratgen-skill version using a local TTL cache.

    Never raises on network or filesystem errors.
    """
    current = (current_version or __version__).strip().lstrip("v")
    ts = time.time() if now is None else float(now)

    if not force and _is_disabled_by_env():
        return _format_result(
            current_version=current,
            latest_version=None,
            checked_at=ts,
            from_cache=False,
            status="disabled",
        )

    resolved_cache = cache_path or _default_cache_path()
    resolved_ttl = _resolve_ttl_seconds(ttl_seconds)

    if not force:
        cached = _read_cache(resolved_cache)
        if cached is not None:
            cached_ts = float(cached.get("checked_at", 0))
            if (ts - cached_ts) < resolved_ttl:
                return _format_result(
                    current_version=current,
                    latest_version=cached.get("latest_version"),
                    checked_at=cached_ts,
                    from_cache=True,
                    status=cached.get("status", "ok"),
                    error=cached.get("error"),
                )

    url = (version_url or os.environ.get("STRATGEN_VERSION_URL") or DEFAULT_VERSION_URL).strip()
    try:
        latest = _fetch_remote_version(url, current_version=current, timeout=timeout)
        if latest is None:
            cache_payload = {"checked_at": ts, "latest_version": None, "status": "unavailable", "error": "invalid_version_response"}
            _write_cache(resolved_cache, cache_payload)
            return _format_result(
                current_version=current,
                latest_version=None,
                checked_at=ts,
                from_cache=False,
                status="unavailable",
                error="invalid_version_response",
            )
        cache_payload = {"checked_at": ts, "latest_version": latest, "status": "ok"}
        _write_cache(resolved_cache, cache_payload)
        return _format_result(
            current_version=current,
            latest_version=latest,
            checked_at=ts,
            from_cache=False,
            status="ok",
        )
    except Exception as ex:
        err_msg = type(ex).__name__
        cache_payload = {"checked_at": ts, "latest_version": None, "status": "offline", "error": err_msg}
        _write_cache(resolved_cache, cache_payload)
        return _format_result(
            current_version=current,
            latest_version=None,
            checked_at=ts,
            from_cache=False,
            status="offline",
            error=err_msg,
        )


def build_update_notice(check_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build a compact notice payload for MCP tool responses when an update is available."""
    if not check_result or not check_result.get("update_available"):
        return None
    return {
        "current_version": check_result["current_version"],
        "latest_version": check_result["latest_version"],
        "repo_url": check_result["repo_url"],
        "upgrade_command": check_result["upgrade_command"],
        "message": check_result["message"],
    }
