"""End-to-end MCP check: spawn the server over stdio exactly like Claude Code does and call a tool.

    python tests/mcp_client_test.py tests/scans/mug.glb
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(glb: str) -> int:
    params = StdioServerParameters(command=sys.executable, args=["-m", "scan2sim.mcp_server"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            print("tools:", tools)
            t = time.perf_counter()
            res = await s.call_tool("make_sim_ready", {"glb_path": str(Path(glb).resolve()), "out_dir": "out_mcp",
                                                       "material": "ceramic", "mass_kg": 0.35})
            text = res.content[0].text
            data = json.loads(text)  # must parse: proves the stdio stream was not corrupted
            print(f"call took {time.perf_counter() - t:.1f}s, reply {len(text)} chars")
            print(json.dumps(data, indent=1))
            return 0 if data.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "tests/scans/mug.glb")))
