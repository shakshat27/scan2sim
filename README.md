# scan2sim

Turn a phone scan into a clean, multi-part 3D model (and a sim-ready USD for Isaac Sim) with a set of **deterministic tools that an AI agent drives over MCP**. The agent makes the judgment calls by looking at renders and photos; the tools do the measuring, comparing and exporting, so every run is repeatable and cheap to check.

There are two workflows:

1. **Replica**: rebuild a scanned object as a high-fidelity, multi-part model (separate named parts, true cylinders, bevels, PBR materials) in headless Blender, scored against the scan.
2. **Sim-ready**: convert a scan GLB into a physics-checked USD (Z-up, metres, convex-decomposed colliders, mass and friction) for Isaac Sim.

```
phone capture (GLB + photos + depth)
   ─► ingest ─► inspect ─► clean (crop, weld, smooth) ─► ref_clean.glb
   ─► measure once ─► build in Blender ─► iterate: render 6 sides + compare + volume diff (≤4 rounds)
   ─► glb_to_usd ─► multi-part USD
```

## Example: bottle

Six views of a rebuilt bottle (front, back, left, right, top, iso). Branding is blurred.

![Bottle, sheet A](docs/images/bottle_sheet_A.png)

![Bottle, sheet B](docs/images/bottle_sheet_B.png)

### Pipeline stages

Each run keeps every stage: the raw phone scan (input), the cleaned scan, the cropped object, and the final rebuilt model. Branding is blurred.

scan2sim run (Isaac MCP + Blender MCP):

![Stages, scan2sim run](docs/images/bottle_stages_scan2sim.png)

Baseline run (shell, Python and headless Blender, no scan2sim). The first three panels are the same shared scan stages; only the final model differs:

![Stages, baseline run](docs/images/bottle_stages_baseline.png)

## Example: AMR (roller-deck robot)

An 80-frame scan of an autonomous mobile robot with a 9-roller deck, rebuilt as 108 named parts (33k triangles) from the scan and photos in six rounds.

![AMR stages: input, cleaned, cropped, final](docs/images/amr_stages.png)

Final model, close-up and six-side sheet:

![AMR replica close-up](docs/images/amr_replica_closeup.png)

![AMR replica six sides](docs/images/amr_replica_sheet.png)

What matched the photos: the chamfered octagonal body, the front panel layout, 9 rollers on axles (count verified in the capture frame that shows the whole deck), side rails with bolt rows, and the handwheel. Short of the reference: roller and rail finish, the pale yellow, and the wheels (the underside is never seen).

## Quick start

```bash
git clone https://github.com/shakshat27/scan2sim && cd scan2sim
scripts/setup_ubuntu.sh          # venv + install + smoke test (or: pip install -e .)
python -m scan2sim.mcp_server    # MCP server (stdio)
```

Blender (headless) is needed for the replica workflow; Isaac Sim is only needed for the PhysX checks.

## Replica workflow

Full step-by-step recipe, written for an agent: [docs/REPLICA_RECIPE.md](docs/REPLICA_RECIPE.md). Every MCP tool has a CLI equivalent.

| MCP tool | CLI | What it does |
|---|---|---|
| `ingest_capture` | `scan2sim capture` | Ingest a capture folder (photos, depth, GLB): frames, manifest, contact sheet |
| `view_frame` | `scan2sim view` | One capture frame, optionally zoomed, as a small JPG |
| `inspect_scan` | `scan2sim inspect` | Annotated views and clusters of a scan (what the agent looks at first) |
| `clean_scan` | `scan2sim clean` | Crop, weld, smooth and de-yaw into `ref_clean.glb`; flags a suspected floor skirt |
| `sections` | `scan2sim section` | Cross-section outlines and extent profile of the reference (slopes vs steps) |
| `blender_build` | `scan2sim blender` | Run a bpy script headless in a fresh Blender, export GLB |
| `render_views` | `scan2sim render` | Front/back/left/right/top/iso render sheet |
| `compare_to_scan` | `scan2sim compare` | Score a model against the reference: IoU overlay, depth error, p90 distance, gate |
| `missing_volume` | `scan2sim volume` | Regions where the model is missing volume or invented some, in metres |
| `iterate_round` | `scan2sim iterate` | One call per round: build, render, compare, volume diff, and gain vs the last round |
| `glb_to_usd` | `scan2sim usd` | Multi-part GLB to USD, one prim per part with materials |
| | `scan2sim stages` | Four-stage lineup render: input, cleaned, cropped, final |

Key design points:
- **Frame contract**: metres, Z-up, centred on x/y, z=0 at the lowest point; the reference and the build share it.
- **Measure once, build complete, edit in place**: measurements go to `measurements.md` before round 1; later rounds fix errors rather than add detail.
- **Gain-based stop rule**: stop when every side matches the photos and a round that edited the script shows no measurable gain, or after round 3 (cap 4).
- **Volume diff**: each missing or invented region must be classified as a real feature or scan junk, with a reason, before the next round.
- **Reproducible scoring**: `scan2sim.replica_bench` scores finished builds against fixed reference crops so runs are comparable.

## Test results: bottle (Opus 5.5)

Does the scan2sim toolset help an AI agent rebuild a black insulated bottle from a phone scan faster and with fewer tokens? All runs used the same scan, the same 50-photo capture and the same brief. The **baseline** had only a shell, Python and headless Blender. Accuracy is scored against one common reference scan.

- **IoU**: how well the outline matches the scan in front, side and top views (1 = perfect).
- **p90**: the distance within which 90% of surface points match, as a % of the object's size (lower is better). model→scan means "is what was built really there"; scan→model means "was everything built".

| Run | Tokens | Calls | Wall time (model/tools) | Rounds | Parts / tris | IoU min / mean | p90 m→s / s→m |
|---|---|---|---|---|---|---|---|
| scan2sim, new recipe, run 1 | 2.90M | 40 | 9.0 min (8.0/1.0) | 2 | 11 / 29.5k | 0.628 / 0.781 | 4.10% / 5.24% |
| scan2sim, new recipe, run 2 | 3.19M | 44 | 12.9 min (11.9/0.9) | 2 | 11 / 18.1k | 0.671 / 0.810 | 3.86% / 5.66% |
| scan2sim, new recipe, run 3 | 1.78M | 30 | 6.3 min (5.3/1.0) | 3 | 14 / 18.1k | 0.648 / 0.801 | 3.99% / 5.36% |
| **new recipe, mean of 3** | **2.62M** | 38 | **9.4 min** | 2.3 | | 0.649 / 0.797 | 3.98% / 5.42% |
| scan2sim, old recipe, run A | 5.81M | 63 | 14.1 min (11.9/2.1) | 6 | 11 / 35.7k | 0.669 / 0.798 | 4.26% / 5.43% |
| scan2sim, old recipe, first run | 2.59M | 38 | 10.4 min (9.0/1.4) | 4 | 22 / 46.2k | 0.665 / 0.807 | 4.19% / 5.57% |
| Baseline (no scan2sim) | 4.85M | 54 | 18.8 min (17.5/1.3) | 6 | 9 / 54.3k | 0.647 / 0.797 | 3.76% / 5.37% |

**What changed in the new recipe:** one `scan2sim iterate` call per round (build, 6-side render, compare, plus the gain since the last round); measure once into `measurements.md`; round 1 complete; edit the script in place; never re-open an image; stop on "no measurable gain" or after round 3 (cap 4).

**Findings**
- The new recipe averaged 46% fewer tokens than the baseline (2.62M vs 4.85M) and half the time (9.4 vs 18.8 min), at the same accuracy. The spread across runs narrowed from 2.6-5.8M to 1.8-3.2M tokens.
- Most of the old cost came from rounds 3-6, which bought no measurable accuracy (old run A: IoU min 0.719 after round 1, 0.715 at the end).
- Quality is a tie across all runs. Every model has the right profile, cap ring, logo and cord. Two misses in every run: the woven strap is modelled as a thin strip, and the logo's angle around the bottle varies (the reference scan has no colour).
- No run passes the compare gate. The cause is on the scan side (background stuck to the top of the scan), not the models.
- Sample sizes are small (3 runs of the new recipe, 1 baseline), so treat the cost gap as indicative.

## Sim-ready workflow

### What "sim-ready" means here

| Problem in a raw scan | What scan2sim does |
|---|---|
| Y-up, odd units, nested node transforms | Bakes every node transform, converts Y-up to Z-up, sets the origin at the bottom-centre, warns (never guesses) on suspicious scale |
| Millions of messy triangles | Keeps the full-resolution visual mesh; decomposes a decimated copy into ≤64-vertex convex hulls (PhysX's limit for dynamic bodies) |
| Decomposition erodes flat bases (objects rest tilted) | Detects flat-bottomed objects from the dense surface and snaps the hull bases back onto the ground plane |
| No mass, centre of mass or friction | Material table, plus volume from a sane closed surface or the hulls; `--mass` override; hollow-object warning |
| "It loaded" ≠ "it behaves" | Rest and drop tests with predicted-vs-simulated stability; same tests in Isaac Sim PhysX |
| Same scan, different result each time | Seeded decomposition, stable hull ordering, geometry hash in every report |

### Use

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
