# Test day runbook (Ubuntu 24.04, RTX 5080, Isaac Sim 6.0)

Goal for the day: three numbers on the team's **real** GLBs:
1. **Does it work?** scan2sim converts them, and they pass physics checks in Isaac Sim (PhysX).
2. **Is it consistent?** The same input gives the same output (determinism).
3. **Is it cheaper?** Tokens, turns, cost and time per asset compared with the current Claude + Blender/Isaac MCP workflow.

Budget: about 30 min setup, 30 min conversion and Isaac checks, 1 to 2 h on the token A/B.

---

## 0. Copy the project over

From the laptop: `D:\Dev\VS Code\scan2sim` (skip `.venv/` and `out/`). Use a git push, USB or `scp -r`. On the box:

```bash
cd ~/scan2sim
```

## 1. Set up (5 min)

Shortcut: `scripts/setup_ubuntu.sh` runs this whole section, points the MCP config at the venv, and finds Isaac's `python.sh`. The manual version:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python tests/make_test_glbs.py tests/scans          # synthetic messy scans
scan2sim bench tests/scans -o out_synthetic --determinism
cat out_synthetic/BENCHMARK.md                       # expect 6/6 MuJoCo, 6/6 deterministic
python tests/mcp_client_test.py tests/scans/mug.glb  # real MCP call over stdio; must print "status": "success"
```

If this matches the laptop run (6/6 pass, 6/6 deterministic, MCP success), the install is good.

**Laptop reference times** (with another program eating CPU, so expect the i9 to be faster): median 4.1s per asset, slowest 33s (the concave mug), and the 1.28M-triangle open-bottom scan in 6s. Determinism is a same-machine claim: compare box runs with box runs, not with laptop hashes.

## 2. Put the real GLBs in place

```bash
mkdir -p scans_real && cp /path/to/team/*.glb scans_real/
```

**Optional per-file settings.** Use these for anything the report warns about, or when you know the true weight. Create a JSON file with the same name next to the GLB:

```bash
echo '{"material": "ceramic", "mass": 0.35}' > scans_real/mug.json
echo '{"scale": 0.01}'                         > scans_real/part_exported_in_cm.json
```

Keys: `material`, `mass` (kg), `scale`, `up` (`y` for glTF), `quality` (`fast`/`balanced`/`fine`). List the materials with `scan2sim materials`.

## 3. Convert and benchmark (minutes)

```bash
scan2sim bench scans_real -o out_real --determinism
cat out_real/BENCHMARK.md
```

For each asset, open `out_real/<name>/report.json` and read `warnings` first. Typical ones:
- *largest dimension is 45 m*: wrong units. Add `{"scale": 0.01}` and re-run.
- *often hollow*: mass is too high. Add `{"mass": <real kg>}`.
- *not stable at rest*: it will tip over when placed. That's correct for a cone or bottle on its side, suspicious otherwise.

## 4. Isaac Sim (PhysX) checks

Find Isaac's Python launcher. It's usually `~/isaacsim/python.sh`; if not, run `find / -name python.sh -path "*isaac*" 2>/dev/null`.

```bash
ISAAC=~/isaacsim/python.sh
$ISAAC isaac/validate_isaac.py --usd-dir out_real --headless
# -> prints a pass/fail table and writes out_real/isaac_results.json
```

To watch one asset drop in the GUI (good for the demo video):

```bash
$ISAAC isaac/validate_isaac.py --usd out_real/<name>/<name>.usd --gui --hold
```

**If it errors** (this script hasn't been run on 6.0 yet), everything version-specific is in the `VERSION-SENSITIVE` block at the top of `isaac/validate_isaac.py`: `fresh_stage()`, `run_physics()`, `stop_physics()`. The likely suspects:
- `run_physics` doesn't advance time: the "alive" test fails for every asset. Fallback: replace the loop with `from isaacsim.core.simulation_manager import SimulationManager; SimulationManager.initialize_physics(); SimulationManager.step(steps=int(seconds*60))`, the call the isaacsim-mcp-server v6 adapter uses.
- Velocities read as `None`: tests still run (jitter detection is weaker). Check that the `/physics/updateToUsd` setting is on.

Also load one USD by hand in the Isaac GUI (File > Open) to check:
- textures show up
- colliders are visible when you turn on guide display
- Physics Inspector shows the mass
- the object drops onto a ground plane.

## 5. Token / time / cost A/B (the headline)

Both arms run as fresh, non-interactive Claude Code sessions on the same GLBs, and Claude Code reports the token usage itself.

**a. Check the CLI flags on this machine** (the script assumes them):

```bash
claude --help | grep -E "output-format|mcp-config|strict-mcp-config|permission-mode"
```

**b. Arm configs:**
- `bench/mcp_scan2sim.json`: set `command` to `$(pwd)/.venv/bin/python`.
- Make `bench/mcp_current.json` from the team's existing Blender and Isaac MCP config. Copy the `mcpServers` block they already use; `claude mcp list` shows what's configured.
- Edit `bench/prompt_current.txt` so it matches **the prompt the team actually uses**. If the comparison isn't fair, the numbers are worthless.
- Keep Isaac Sim running with the MCP extension for the `current` arm (`./scripts/run_isaac_sim.sh` in isaacsim-mcp-server), and Blender running with its MCP add-on.

**Before the A/B:**
- **One Isaac instance per GPU.** Don't run `validate_isaac.py` while the Isaac instance serving the current arm is up. Do step 4 first, close it, then start the MCP-connected Isaac for the A/B, or the reverse.
- **Reset state between runs.** The current arm drives a live Blender/Isaac session, so leftovers from one asset leak into the next. Pass `--reset-cmd "<command that opens a fresh scene>"`. If there's no scripted reset, open a new stage by hand between assets and run one asset at a time.
- **MCP tool timeout.** The mug takes about 30s in one scan2sim call. If Claude Code abandons long MCP calls, raise the limit with `export MCP_TOOL_TIMEOUT=600000` (milliseconds; check the name in `claude --help` or the docs).

**c. Run.** Start with one asset to check both arms work, then do all of them:

```bash
python bench/agent_ab.py --glb-dir scans_real --out out_real/agent_ab --repeats 1 \
  --arm current  bench/mcp_current.json  bench/prompt_current.txt \
  --arm scan2sim bench/mcp_scan2sim.json bench/prompt_scan2sim.txt
cat out_real/agent_ab/AGENT_AB.md
```

It records, per asset and arm: **success** (did a USD actually appear?), turns, **uncached input tokens**, output tokens, cache-read tokens, **cost in USD** and wall time. Medians use successful runs only, and each arm gets a success rate, so a run that quietly failed can't look cheap. Lead with cost and uncached tokens, because cache reads are cheap and inflate both arms. Use `--repeats 2` or more if there's time; the agent-only arm will vary from run to run, and that variation is itself a finding.

**d. Validate the current arm's outputs too**, so success rates compare like for like:

```bash
$ISAAC isaac/validate_isaac.py --usd out_real/agent_ab/current/<name>/<name>.usd --out out_real/agent_ab/current_isaac.json
```

## What has NOT been run yet (be upfront about this)

- `isaac/validate_isaac.py` has never run on Isaac Sim 6.0 (written against the isaacsim-mcp-server adapters).
- `bench/agent_ab.py` has only run against a fake `claude`; the real CLI flags still need checking (step 5a).
- Everything else ran on the laptop tonight: conversion, MuJoCo checks, determinism, and the real MCP stdio call.

## 6. Fill in the final table

Copy the numbers into `out_real/BENCHMARK.md` where it says *tomorrow*:

| | Agent-only (current) | scan2sim |
|---|---|---|
| Median tokens per asset | from AGENT_AB.md | from AGENT_AB.md |
| Median cost per asset | | |
| Median time per asset | | |
| Same output on repeat runs | | from BENCHMARK.md |
| Isaac PhysX pass rate | current_isaac.json | isaac_results.json |

Report only numbers you measured. If something didn't run, write "not measured".
