"""Authentication & mode resolution for Free Local Python vs. StratGen Cloud Pro (Tensor v2)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

from stratgen_skill import __author__, __version__

__all__ = [
    "DEFAULT_CLOUD_URL",
    "save_cloud_credentials",
    "clear_cloud_credentials",
    "load_cloud_credentials",
    "resolve_execution_mode",
]


DEFAULT_CLOUD_URL = "https://mcp.stratgen.ai/mcp"


def _credentials_path() -> Path:
    """Return the local path to the persisted Cloud Pro credentials JSON file."""
    base = Path(os.environ.get("STRATGEN_CONFIG_DIR", Path.home() / ".stratgen"))
    base.mkdir(parents=True, exist_ok=True)
    return base / "credentials.json"


def save_cloud_credentials(api_key: str, cloud_url: str = DEFAULT_CLOUD_URL) -> Dict[str, Any]:
    """Persist StratGen Cloud Pro API credentials to the local configuration directory."""
    path = _credentials_path()
    payload = {"api_key": api_key.strip(), "cloud_url": cloud_url.strip()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"status": "success", "mode": "cloud_pro", "cloud_url": payload["cloud_url"], "stored_at": str(path)}


def clear_cloud_credentials() -> Dict[str, Any]:
    """Delete stored StratGen Cloud Pro credentials and revert to Free Local Python Mode."""
    path = _credentials_path()
    if path.exists():
        path.unlink()
    return {"status": "success", "mode": "local_free"}


def load_cloud_credentials() -> Dict[str, Optional[str]]:
    """Load Cloud Pro credentials from environment variables first, falling back to local disk."""
    env_key = os.environ.get("STRATGEN_API_KEY")
    env_url = os.environ.get("STRATGEN_CLOUD_URL", DEFAULT_CLOUD_URL)
    if env_key:
        return {"api_key": env_key.strip(), "cloud_url": env_url.strip()}

    path = _credentials_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {
                "api_key": data.get("api_key"),
                "cloud_url": data.get("cloud_url", DEFAULT_CLOUD_URL),
            }
        except Exception:
            pass
    return {"api_key": None, "cloud_url": DEFAULT_CLOUD_URL}


def resolve_execution_mode(requested_mode: str = "auto") -> Dict[str, Any]:
    """Resolve whether tools execute locally in Python or remotely on StratGen Cloud Pro."""
    creds = load_cloud_credentials()
    mode = (requested_mode or os.environ.get("STRATGEN_MODE", "auto")).lower()

    if mode == "cloud" or (mode == "auto" and creds.get("api_key")):
        return {
            "mode": "cloud_pro",
            "engine": "Tensor v2 C# SIMD (Cloud Pro)",
            "cloud_url": creds.get("cloud_url") or DEFAULT_CLOUD_URL,
            "authenticated": bool(creds.get("api_key")),
        }

    return {
        "mode": "local_free",
        "engine": "Fast Vectorized Python (Free Open-Source)",
        "cloud_url": creds.get("cloud_url") or DEFAULT_CLOUD_URL,
        "authenticated": False,
    }
