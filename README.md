# scan2sim

Phone-scanned GLB → **sim-ready USD for Isaac Sim** in seconds. Deterministic, physics-checked, and exposed as one MCP tool for agent workflows.

```
scan.glb ─► load & flatten ─► Z-up, metres, bottom-centre origin ─► decimated collision proxy
        ─► CoACD convex decomposition (seeded) ─► flat-base repair ─► mass / COM / friction
        ─► USD (UsdPhysics only) ─► physics checks (MuJoCo now, PhysX in Isaac) ─► report.json
```

## What "sim-ready" means here

| Problem in a raw scan | What scan2sim does |
|---|---|
| Y-up, odd units, nested node transforms | Bakes every node transform, converts Y-up to Z-up, sets the origin at the bottom-centre, warns (never guesses) on suspicious scale |
| Millions of messy triangles | Keeps the full-resolution visual mesh; decomposes a decimated copy into ≤64-vertex convex hulls (PhysX's limit for dynamic bodies) |
| Decomposition erodes flat bases (objects rest tilted) | Detects flat-bottomed objects from the dense surface and snaps the hull bases back onto the ground plane |
| No mass, centre of mass or friction | Material table, plus volume from a sane closed surface or the hulls; `--mass` override; hollow-object warning |
| "It loaded" ≠ "it behaves" | Rest and drop tests with predicted-vs-simulated stability; same tests in Isaac Sim PhysX |
| Same scan, different result each time | Seeded decomposition, stable hull ordering, geometry hash in every report |

## Use

```bash
pip install -e .
scan2sim make scan.glb -o out --material ceramic --mass 0.35
scan2sim batch scans/ -o out            # per-file overrides via scans/<name>.json
scan2sim bench scans/ -o out --determinism
scan2sim validate out/mug/mug.usd
python -m scan2sim.mcp_server           # MCP: make_sim_ready, batch_sim_ready, validate_usd, list_materials
~/isaacsim/python.sh isaac/validate_isaac.py --usd-dir out --headless
```

USD layout: `/<name>` (RigidBody + Mass) → `visuals/` (textured meshes), `colliders/hull_XX` (convexHull, guide purpose), `PhysicsMaterial` (friction and restitution, bound with purpose `physics`). Inertia isn't authored; PhysX derives it from the colliders.

See [TOMORROW.md](TOMORROW.md) for the test-day runbook and the token A/B.
