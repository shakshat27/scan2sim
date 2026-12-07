"""MCP server: lets the team's existing Claude workflow call the pipeline as single tools.

Run:  python -m scan2sim.mcp_server        (stdio)
Register in Claude Code:
    claude mcp add scan2sim -- /path/to/.venv/bin/python -m scan2sim.mcp_server
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from . import pipeline
from .physics import MATERIALS

mcp = FastMCP("scan2sim")


def _summary(r: dict) -> dict:
    """Compact reply: tokens are a cost, the full report stays on disk (report_json)."""
    if "error" in r:
        return {"name": r.get("name"), "status": "error", "message": r["error"]}
    v = r.get("validation") or {}
    return {
        "status": "success",
        "name": r["name"],
        "usd": str(Path(r["usd"]).resolve()),
        "report_json": str((Path(r["usd"]).parent / "report.json").resolve()),
        "extent_m": r["geometry"]["extent_m"],
        "hulls": r["geometry"]["num_hulls"],
        "mass_kg": r["physics"]["mass"],
        "mass_source": r["physics"]["mass_source"],
        "stable_upright": r["physics"]["stable_at_rest"],
        "validation_passed": v.get("passed"),
        "seconds": r["timings_s"].get("total_convert"),
        "warnings": r["warnings"],
    }


@mcp.tool()
def make_sim_ready(
    glb_path: str,
    out_dir: str = "out",
    material: str = "plastic",
    mass_kg: float | None = None,
    scale: float = 1.0,
    up_axis: str = "y",
    quality: str = "balanced",
) -> str:
    """Convert one scanned GLB into a sim-ready USD for Isaac Sim (Z-up metres, convex-hull colliders,
    mass, friction, physics material), then run physics checks. Deterministic: same input, same output.

    material: one of list_materials(). Choose from what the object looks like. Pass mass_kg when the
    real weight is known (hollow objects are over-estimated otherwise).
    scale: 0.01 if the report warns the scan is in centimetres.
    Returns a compact JSON summary (USD path, size, hulls, mass, stability, validation, warnings);
    the full report is written next to the USD (report_json).
    """
    try:
        r = pipeline.make_sim_ready(Path(glb_path), Path(out_dir), material=material, mass=mass_kg,
                                    scale=scale, up=up_axis, quality=quality)
        return json.dumps(_summary(r))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def batch_sim_ready(folder: str, out_dir: str = "out", material: str = "plastic", quality: str = "balanced") -> str:
    """Convert every .glb in a folder with the same settings. Returns a short per-asset summary."""
    try:
        reports = pipeline.batch(Path(folder), Path(out_dir), material=material, quality=quality)
        return json.dumps([_summary(r) for r in reports])
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def validate_usd(usd_path: str) -> str:
    """Re-run the MuJoCo rest/drop physics checks on an existing sim-ready USD."""
    from .validate_mujoco import validate

    try:
        return json.dumps(validate(Path(usd_path)))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def list_materials() -> str:
    """Materials with their density (kg/m^3), static/dynamic friction and restitution."""
    return json.dumps({k: dict(zip(["density", "static_friction", "dynamic_friction", "restitution"], v))
                       for k, v in MATERIALS.items()})


if __name__ == "__main__":
    mcp.run()
