"""Token / time / cost A/B: the team's current agent workflow vs the same agent using scan2sim's MCP tool.

Each run is a fresh, non-interactive Claude Code session (`claude -p --output-format json`), so the
numbers come from Claude Code's own usage accounting, not estimates.

    python bench/agent_ab.py --glb-dir scans/ --out out/agent_ab \
        --arm current  bench/mcp_current.json  bench/prompt_current.txt \
        --arm scan2sim bench/mcp_scan2sim.json bench/prompt_scan2sim.txt \
        [--repeats 2] [--model claude-sonnet-5-5]

An arm = name, MCP config file, prompt template. The template may use {glb}, {name} and {out}.
Writes <out>/agent_ab.json and <out>/AGENT_AB.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import time
from pathlib import Path


def run_once(glb: Path, arm: dict, out_dir: Path, model: str | None, timeout: int, claude_cmd: list[str]) -> dict:
    prompt = Path(arm["prompt"]).read_text(encoding="utf-8").format(
        glb=glb.resolve().as_posix(), name=glb.stem, out=(out_dir / arm["name"]).resolve().as_posix()
    )
    cmd = [*claude_cmd, "-p", prompt, "--output-format", "json",
           "--mcp-config", str(Path(arm["mcp"]).resolve()), "--strict-mcp-config",
           "--permission-mode", "bypassPermissions"]
    if model:
        cmd += ["--model", model]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8")
        wall = time.perf_counter() - t
        data = json.loads(p.stdout) if p.stdout.strip().startswith("{") else None
    except subprocess.TimeoutExpired:
        return {"arm": arm["name"], "glb": glb.name, "error": f"timeout after {timeout}s"}
    except OSError as e:
        return {"arm": arm["name"], "glb": glb.name, "error": f"could not start claude: {e}"}
    except json.JSONDecodeError:
        return {"arm": arm["name"], "glb": glb.name, "error": "could not parse claude output", "stderr": p.stderr[-2000:]}
    if not data:  # never record an unparseable run as a cheap one
        return {"arm": arm["name"], "glb": glb.name, "error": f"no JSON from claude (exit {p.returncode})",
                "stderr": (p.stderr or "")[-2000:], "stdout": (p.stdout or "")[-500:]}
    u = data.get("usage", {}) or {}
    total_in = sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    # A run only counts if it actually produced a USD: a denied tool, a missing MCP server or an agent
    # that gives up all look like a cheap run otherwise. Search the arm's output for this asset.
    arm_out = out_dir / arm["name"]
    produced = sorted(str(p) for p in arm_out.rglob("*.usd*")
                      if glb.stem.lower() in str(p.relative_to(arm_out)).lower()) if arm_out.exists() else []
    return {
        "arm": arm["name"],
        "glb": glb.name,
        "is_error": data.get("is_error", p.returncode != 0),
        "produced_usd": produced[0] if produced else None,
        "success": bool(produced) and not data.get("is_error", False),
        "uncached_input_tokens": int(u.get("input_tokens", 0) or 0) + int(u.get("cache_creation_input_tokens", 0) or 0),
        "cache_read_tokens": int(u.get("cache_read_input_tokens", 0) or 0),
        "wall_s": round(wall, 1),
        "num_turns": data.get("num_turns"),
        "input_tokens_total": total_in,
        "output_tokens": int(u.get("output_tokens", 0) or 0),
        "total_tokens": total_in + int(u.get("output_tokens", 0) or 0),
        "cost_usd": data.get("total_cost_usd"),
        "result_tail": (data.get("result") or "")[-400:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out/agent_ab"))
    ap.add_argument("--arm", nargs=3, action="append", metavar=("NAME", "MCP_CONFIG", "PROMPT"), required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--claude-cmd", default=None, help="override the claude executable (testing), e.g. 'python fake.py'")
    ap.add_argument("--reset-cmd", default=None,
                    help="shell command run before every agent run (e.g. reset the Isaac/Blender scene) so state "
                         "from one asset cannot leak into the next")
    a = ap.parse_args()
    arms = [{"name": n, "mcp": m, "prompt": p} for n, m, p in a.arm]
    a.out.mkdir(parents=True, exist_ok=True)
    glbs = sorted([*a.glb_dir.glob("*.glb"), *a.glb_dir.glob("*.gltf")])

    import shlex

    claude_cmd = shlex.split(a.claude_cmd) if a.claude_cmd else [shutil.which("claude") or "claude"]
    rows = []
    for glb in glbs:
        for arm in arms:
            for rep in range(a.repeats):
                print(f"[{arm['name']}] {glb.name} (run {rep + 1}/{a.repeats}) ...", flush=True)
                if a.reset_cmd:
                    subprocess.run(a.reset_cmd, shell=True, check=False)
                r = run_once(glb, arm, a.out, a.model, a.timeout, claude_cmd)
                r["repeat"] = rep
                rows.append(r)
                print("   ", {k: r.get(k) for k in ("success", "wall_s", "num_turns", "uncached_input_tokens",
                                                  "output_tokens", "cost_usd", "error")}, flush=True)
                (a.out / "agent_ab.json").write_text(json.dumps(rows, indent=2))

    md = ["# Agent A/B: current workflow vs scan2sim MCP", "",
          "Only runs that produced a USD count as successes; medians are over successful runs.", "",
          "| Asset | Arm | Success | Turns | Uncached input | Output | Cache reads | Cost (USD) | Wall time |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            md.append(f"| {r['glb']} | {r['arm']} | no | ERROR: {r['error']} | | | | | |")
        else:
            md.append(f"| {r['glb']} | {r['arm']} | {'yes' if r['success'] else 'NO'} | {r['num_turns']} | "
                      f"{r['uncached_input_tokens']:,} | {r['output_tokens']:,} | {r['cache_read_tokens']:,} | "
                      f"{(r['cost_usd'] or 0):.3f} | {r['wall_s']}s |")
    md += ["", "## Per arm", "",
           "| Arm | Success rate | Median turns | Median uncached input | Median output | Median cost (USD) | Median wall time |",
           "|---|---|---|---|---|---|---|"]
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm["name"]]
        ok = [r for r in mine if r.get("success")]
        rate = f"{len(ok)}/{len(mine)}"
        if ok:
            med = lambda k: statistics.median((r.get(k) or 0) for r in ok)  # noqa: E731
            md.append(f"| {arm['name']} | {rate} | {med('num_turns'):.0f} | {med('uncached_input_tokens'):,.0f} | "
                      f"{med('output_tokens'):,.0f} | {med('cost_usd'):.3f} | {med('wall_s'):.0f}s |")
        else:
            md.append(f"| {arm['name']} | {rate} | | | | | |")
    (a.out / "AGENT_AB.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
