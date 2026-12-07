# CLAUDE.md

Context for Claude Code sessions on this repo. Read this first when resuming on a new machine.

## What this is

scan2sim turns phone-scanned GLB files into sim-ready USD assets for NVIDIA Isaac Sim (PhysX). It's deterministic and physics-checked, and it's exposed as a CLI and as one MCP tool.

**Why it exists.** The current team workflow has an LLM agent drive Blender MCP and Isaac Sim MCP step by step for every scan. That's slow, burns tokens, isn't repeatable, and guesses the physics with no validation. scan2sim replaces the mechanical steps with one MCP call (`make_sim_ready`) while the agent keeps the judgment calls (material, scale). Pitch it as an upgrade to the team's agent, not a replacement.

**Headline metric: token usage** (plus cost, success rate and wall time) of agent-only vs agent + scan2sim, measured by `bench/agent_ab.py`.

## Owner and environment

- The owner is a robotics intern who is strong in software and new to robotics. Explain robotics concepts in plain English.
- Dev laptop: Windows 11, weak GPU. Test machine: Ubuntu 24.04, RTX 5080 16 GB, Isaac Sim 6.0, with isaacsim-mcp-server installed. There is no robot hardware.
- **Commits and PRs: the owner is the sole author. Never add Claude co-author lines or "Generated with Claude" footers.**

## Status (2026-12-08)

Verified on the laptop:
- All 6 synthetic messy scans pass the MuJoCo rest/drop checks.
- 6/6 runs are deterministic (identical geometry hash on repeat runs).
- A real MCP stdio call works (`tests/mcp_client_test.py`).
- Laptop timings: median 4.1 s per asset, slowest 33 s (the concave mug), and 6 s for the 1.28M-triangle open-bottom scan.

**Not yet run anywhere:**
1. `isaac/validate_isaac.py` on Isaac Sim 6.0. Fix issues only inside its `VERSION-SENSITIVE` block. If time doesn't advance, the fallback is `SimulationManager.step`, which the isaacsim-mcp-server v6 adapter uses.
2. `bench/agent_ab.py` against the real `claude` CLI; so far it has only run against a fake. Check the flags first with `claude --help`.

**Next steps:** follow `TOMORROW.md`. Run `scripts/setup_ubuntu.sh`, convert the team's real GLBs, run the Isaac checks, run the token A/B, then fill in `out_real/BENCHMARK.md`.

## Commands

```bash
scripts/setup_ubuntu.sh                       # venv + install + synthetic scans + bench + MCP smoke test
scan2sim make scan.glb -o out --material ceramic --mass 0.35
scan2sim bench scans/ -o out --determinism    # writes out/BENCHMARK.md
python tests/mcp_client_test.py tests/scans/mug.glb
~/isaacsim/python.sh isaac/validate_isaac.py --usd-dir out --headless
python bench/agent_ab.py --glb-dir scans --out out/agent_ab --arm NAME MCP_CONFIG PROMPT ...
```

## Architecture and traps (each line below fixed a real bug)

- `geometry.py`: load, flatten node transforms, Y-up to Z-up, bottom-centre origin, decimated collision proxy, cap the open base, CoACD, flat-base repair.
- **CoACD runs as a separate process with stdin and stdout detached** (`_coacd_job.py`), not through `multiprocessing`. Under an MCP stdio server, `multiprocessing` inherits the stdin pipe and deadlocks on Windows. Native prints would also corrupt JSON-RPC.
- **The hull vertex cap (64) must protect ground-contact vertices.** Otherwise flat bases erode and objects rest tilted. Truncating extra vertices by index also deleted whole regions of a hull.
- **Open-bottom scans** (the phone never sees the underside) get their base capped before decomposition. Without that, CoACD took 77 s instead of 0.8 s.
- `physics.py`: only trust a proxy's own volume and COM if it is a sane closed mesh, otherwise fall back to the hulls. Stability uses a footprint polygon for flat bases and a rocking test (radius of curvature) for curved or pointed bottoms.
- `usd_writer.py`: UsdPhysics schemas only (usd-core has no PhysxSchema). Each hull is a `convexHull` collider with guide purpose. Author mass, not inertia. Set the defaultPrim. Texture paths are relative with forward slashes. trimesh already flips glTF UVs, so don't flip them again.
- Validators: "settled" means no vertical jitter (max |vz| over the last 0.5 s). Smooth rolling is allowed. Curved bases may rest up to 15° off upright on a hull facet.
- `mcp` is pinned below version 2 (FastMCP moved in v2). MCP replies are compact summaries because tokens are the metric.
- Never report a number that hasn't been measured. The benchmark marks those cells "_tomorrow_".
