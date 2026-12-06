"""MCP server for the HazardWise tools.

Run it:
    python -m hwagent.mcp_server                 # stdio, for Claude Desktop or any MCP client
    python -m hwagent.mcp_server --http 8765      # streamable HTTP on localhost:8765/mcp
"""
from __future__ import annotations

import argparse

from mcp.server import MCPServer

from . import tools

server = MCPServer(
    name="hazardwise",
    instructions=(
        "Property-level flood and wildfire risk for Canada. Call assess_property first. "
        "Always give a probability together with its credible range and evidence grade. "
        "Never state a number that a tool did not return."),
)

for fn in tools.ALL_TOOLS:
    server.add_tool(fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, metavar="PORT", help="serve over HTTP instead of stdio")
    a = ap.parse_args()
    if a.http:
        server.run("streamable-http", port=a.http)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
