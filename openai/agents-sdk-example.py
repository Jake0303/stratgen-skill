"""Example: Using StratGen Skill with OpenAI Agents SDK (or any MCP client)."""

import os

# Option A: Free local zero-install Python MCP server
LOCAL_MCP_SERVER_CONFIG = {
    "command": "uvx",
    "args": ["stratgen-skill", "--profile", "all"],
}

# Option B: StratGen Cloud Pro (Tensor v2 + Persistent Multi-Portfolio Workspace)
CLOUD_MCP_SERVER_CONFIG = {
    "url": "https://mcp.stratgen.ai/mcp",
    "headers": {
        "Authorization": f"Bearer {os.environ.get('STRATGEN_API_KEY', '')}",
    },
}

if __name__ == "__main__":
    print("Local MCP config:", LOCAL_MCP_SERVER_CONFIG)
    print("Cloud Pro MCP config:", CLOUD_MCP_SERVER_CONFIG)
