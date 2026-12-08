# scan2sim

Phone-scanned GLB → **sim-ready USD for Isaac Sim** in seconds. Deterministic, physics-checked, and exposed as one MCP tool for agent workflows.

```
scan.glb ─► load & flatten ─► Z-up, metres, bottom-centre origin ─► decimated collision proxy
        ─► CoACD convex decomposition (seeded) ─► flat-base repair ─► mass / COM / friction
        ─► USD (UsdPhysics only) ─► physics checks (MuJoCo now, PhysX in Isaac) ─► report.json
```

## Example: bottle

Six views of the bottle (front, back, left, right, top, iso). Branding is blurred.

![Bottle, sheet A](docs/images/bottle_sheet_A.png)

![Bottle, sheet B](docs/images/bottle_sheet_B.png)

## Test results (2026-12-08)

Does the scan2sim toolset help an AI agent turn a phone scan into an accurate multi-part 3D model faster and with fewer tokens? Every test used the same scan, photos and brief. The **baseline** agents had only a shell, Python and headless Blender.

Accuracy: **IoU** is how well the model's outline overlaps the scan from front, side and top (1.0 is perfect). **p90** is the distance within which 90% of surface points match, as a percentage of object size (lower is better). The scan carries floor scraps and background, so no model reaches the formal pass bar; the numbers are for comparing runs.

**Bottle, Opus** (3 runs with scan2sim, 1 baseline run)

| | scan2sim, new recipe (mean of 3) | scan2sim, old recipe (2 runs) | baseline (1 run) |
|---|---|---|---|
| Tokens processed | **2.62M** (1.78 to 3.19M) | 2.59M and 5.81M | 4.85M |
| Wall time | **9.4 min** (6.3 to 12.9) | 10.4 and 14.1 min | 18.8 min |
| Build rounds | 2 to 3 | 4 and 6 | 6 |
| IoU min | 0.649 | 0.665 and 0.669 | 0.647 |
| p90 model→scan | 3.98% | 4.19% and 4.26% | 3.76% |

With the one-call `iterate` step and the gain-based stop rule, scan2sim used about half the tokens and time of the baseline at the same accuracy. Rounds 3 to 6 bought no measurable accuracy.

**AMR (roller-conveyor robot), Sonnet** (2 runs per arm)

| | scan2sim 1 | scan2sim 2 | baseline 1 | baseline 2 | earlier Opus scan2sim |
|---|---|---|---|---|---|
| Tokens processed | 1.55M | 2.40M | 1.60M | 1.58M | 8.37M |
| Wall time | 4.7 min | 6.2 min | 5.5 min | 5.3 min | 23.2 min |
| Rollers (real: 9) | 9 | 9 | 9 | 10 | 9 |
| IoU min / mean | 0.886 / 0.913 | 0.803 / 0.845 | 0.873 / 0.902 | 0.785 / 0.845 | 0.894 |

- scan2sim and the baseline cost about the same on the AMR with Sonnet (1.98M against 1.59M tokens on average, 5.5 against 5.4 min). Two runs per arm is too few to call a winner on cost or accuracy.
- The Sonnet runs used 3 to 5 times fewer tokens and finished 4 to 5 times faster than the earlier Opus scan2sim run, at similar accuracy.
- scan2sim's value on the AMR was consistency: both runs counted the rollers right, wrote a measurements file, and kept every stage (input, cleaned, cropped, final) for inspection.
- Caveat: the baseline agents ran inside the scan2sim folder, so its project notes were loaded into their context automatically.

Next: more runs per arm before drawing cost conclusions, a texture on the reference so logo and strap placement come from the scan, and scoring that ignores floor scraps.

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
