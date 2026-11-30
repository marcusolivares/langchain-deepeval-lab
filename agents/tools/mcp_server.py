"""
mcp_server.py
=============
MCP server exposing one tool used by agents/instrumented.py.

It imports agents.data, so it runs as a module from the project root
(agents/instrumented.py starts it that way). Run standalone to verify:
    python -m agents.tools.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from agents.data import POLICIES

mcp = FastMCP("ShopEasy Shipping")


@mcp.tool()
def get_shipping_options() -> str:
    """Return available shipping methods with delivery times and costs."""
    return "\n".join(POLICIES["shipping"].values())


if __name__ == "__main__":
    mcp.run()
