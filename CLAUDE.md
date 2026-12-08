# CLAUDE.md

Context for Claude Code sessions on this repo. Read this first.

## What this is (goal as of 2026-12-08)

scan2sim lets an LLM agent turn **any** phone scan (GLB, optionally with the raw photo capture) into an
**exact, high-fidelity, multi-part replica** exported as USD, for industrial scenes. The bar is separate
named parts with a clean finish: true cylinders, bevels, smooth shading and PBR materials. It is not the noisy
scan mesh and not low-poly blocks. **No physics.**

- **The agent decides, the tools stay deterministic.** Claude looks at the scan and the photos and decides
  what the object is, the crop, the measurements, the parts and the materials. The tools only execute.
  Geometric auto-heuristics for object identity failed on real scans.
- **Generic.** Nothing may be tuned to one object. Every fix must be a capability that works for any scan.
- **Blender only** for modelling, always as a fresh headless process (`scan2sim blender`). Never drive or save
  a user's open Blender. Forma was evaluated and rejected by the operator.
- **The workflow** is in `docs/REPLICA_RECIPE.md`, with the agent prompt in `bench/prompt_replica.txt`.

## Owner and environment

- The owner is a robotics intern who is strong in software. Explain robotics concepts in plain English.
- Test machine: Ubuntu 24.04, RTX 5080, Isaac Sim 6.0. Blender 5.2 headless is at
  `~/blender-5.2.2-linux-x64/blender`; override it with `SCAN2SIM_BLENDER`.
- The machine stutters under load, so heavy jobs run at `nice -n 19`.
- **Commits and PRs: the owner is the sole author. Never add Claude co-author lines or "Generated with
  Claude" footers.**

## Tools (CLI `scan2sim ...`, alias `s2s`; MCP `python -m scan2sim.mcp_server`)

| Step | CLI | MCP |
|---|---|---|
| Ingest a photo capture | `capture DIR -o OUT [--glb G]` | `ingest_capture`, `view_frame` |
| Look and choose a crop | `inspect G [--crop ...]` | `inspect_scan` |
| Build the measurement reference | `clean G -o OUT --crop ...` | `clean_scan` |
| Build in Blender (headless) | `blender SCRIPT.py -o OUT.glb` | `blender_build` |
| One round: build + render + compare + gain | `iterate SCRIPT --ref REF -o ROUNDS` | `iterate_round` |
| Six-side render sheet | `render G -o OUT.png` | `render_views` |
| Four-stage lineup | `stages SCAN MODEL --crop ... -o OUT.png` | |
| Score against the scan | `compare MODEL REF -o OUT` | `compare_to_scan` |
| Export USD | `usd G OUT.usda [--name N]` | `glb_to_usd` |

- **Frame contract.** Everything is in metres, Z-up, centred on x/y, with z=0 at the lowest point (the frame
  of `ref_clean.glb`). Imported into Blender, the reference is in the build frame.
- **Scale.** The GLB units are the reference. Capture depth maps are untrusted for scale; on the iPhone
  captures tested they were dense photo depth that compresses with distance. One real dimension from the
  operator can rescale through `clean --scale`.
- **Capture intrinsics.** fx comes from EXIF. If the camera file's `fx` field equals the photo-to-full-frame
  ratio, the photo is a centre crop at native pitch and fx is not scaled. Depth is stored landscape and is
  rotated 90° clockwise to match portrait photos.
- **The `compare` gate** (IoU min ≥ 0.90, depth MAE ≤ 0.03, p90 distances ≤ 3% / 4% of the diagonal) is a
  floor calibrated on one machine scan. Visual fidelity against the photos is the real bar. It also reports a
  mirror check that catches a model built or exported mirrored.

## Test data

- AMR with a roller deck: `capture_amr/`, 80 frames and 4 references, with its GLB inside.
- Black bottle: the GLB is `scans_real/scan_0712.glb`; its capture is outside the repo, at
  `~/Downloads/7_12_2026_1900 (1)`.
- Synthetic: `tests/scans/`.

## Traps (each fixed a real bug)

- Under an MCP stdio server, child processes must have stdin detached and output captured (CoACD, Blender).
  An inherited stdin deadlocks, and native prints corrupt the JSON-RPC stream. `tests/mcp_replica_test.py`
  checks this for Blender.
- Check every side of a result. A model once shipped broken at the back because only the front was viewed.
- Blender scripts: find shader nodes by type, not by name; put colours on node inputs.
- `mcp` is pinned below version 2. Keep MCP replies compact and images small, because tokens cost.
- Never report a number that hasn't been measured.
- Token cost is roughly turns x context, and 65-95% of it was spent in the build-and-check loop, which gained
  no measurable accuracy after rounds 1-2 (2026-12-08 runs). Keep rounds few (the recipe's stop rule), one
  `iterate` call per round, and images small and few.

## Legacy: physics pipeline (kept, not part of the replica workflow)

`make` / `run` / `batch` / `bench` / `validate` (MCP: `make_sim_ready`, `batch_sim_ready`, `validate_usd`,
`list_materials`) convert a scan to sim-ready USD with CoACD hulls and mass, then check it in MuJoCo and Isaac
PhysX (`isaac/validate_isaac.py`, verified on Isaac 6.0). History and its traps are in the git history and in
`CLAUDE.md.20261208-130155.bak`.
