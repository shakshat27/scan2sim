"""Stdio MCP check for the replica tools: list tools, run a Blender build and a render through the server
(proves Blender's output does not corrupt the JSON-RPC stream).

    python tests/mcp_replica_test.py BUILD_SCRIPT.py OUTDIR
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(script: str, out: str) -> int:
    out = Path(out).resolve()
    params = StdioServerParameters(command=sys.executable, args=["-m", "scan2sim.mcp_server"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            print("tools:", [t.name for t in (await s.list_tools()).tools])
            t = time.perf_counter()
            res = await s.call_tool("blender_build", {"script_path": str(Path(script).resolve()),
                                                      "out_glb": str(out / "mcp_build.glb")})
            b = json.loads(res.content[0].text)
            print(f"blender_build {time.perf_counter() - t:.1f}s status={b['status']} parts={b['parts']}")
            res = await s.call_tool("render_views", {"glb_path": str(out / "mcp_build.glb"),
                                                     "out_png": str(out / "mcp_sheet.png")})
            rv = json.loads(res.content[0].text)
            print(f"render_views status={rv['status']} items={len(res.content)} types={[c.type for c in res.content]}")
            return 0 if b["status"] == rv["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1], sys.argv[2])))
