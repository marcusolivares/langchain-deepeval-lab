"""
mcp_server.py
=============
MCP server exposing one tool used by agents/instrumented.py.

agents/instrumented.py starts it as a module over stdio. Run standalone to verify:
    python -m shopease.tools.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from shopease.data import POLICIES

mcp = FastMCP("ShopEasy Shipping")


@mcp.tool()
def get_shipping_options() -> str:
    """Return available shipping methods with delivery times and costs."""
    return "\n".join(POLICIES["shipping"].values())


if __name__ == "__main__":
    mcp.run()
