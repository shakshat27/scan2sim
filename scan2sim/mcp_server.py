"""MCP server: lets the team's existing Claude workflow call the pipeline as single tools.

Run:  python -m scan2sim.mcp_server        (stdio)
Register in Claude Code:
    claude mcp add scan2sim -- /path/to/.venv/bin/python -m scan2sim.mcp_server
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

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
def inspect_scan(glb_path: str, out_dir: str = "out_inspect", up_axis: str = "y", scale: float = 1.0,
                 crop: list[float] | None = None) -> list:
    """LOOK at a scan before converting it. Returns a JSON summary (extent, textured, spatial clusters
    A, B, C... with boxes, a support-layer hint) and three annotated views (front, side, top; metre grid;
    clusters lettered on the top view). Use them to decide: what the object is, whether the scan also
    contains a table/floor/background, and what the object is made of. Then call make_sim_ready with
    crop=[xmin,ymin,zmin,xmax,ymax,zmax] around the object (same frame and order as the cluster boxes and
    the grid), plus material and an estimated mass_kg (hollow bottles and cups weigh far less than solid).
    Pass crop here too to PREVIEW a crop box (views are of the cropped result) and check it before converting.
    The frame is always that of the uncropped scan.
    """
    from .inspect_scan import inspect_scan as _inspect

    try:
        r = _inspect(Path(glb_path), Path(out_dir), up=up_axis, scale=scale, crop=crop)
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    views = r.pop("views")
    return [json.dumps(r), *[Image(path=p) for p in views.values()]]


@mcp.tool()
def make_sim_ready(
    glb_path: str,
    out_dir: str = "out",
    material: str = "plastic",
    mass_kg: float | None = None,
    scale: float = 1.0,
    up_axis: str = "y",
    quality: str = "balanced",
    crop: list[float] | None = None,
    isolate: bool = False,
) -> str:
    """Convert one scanned GLB into a sim-ready USD for Isaac Sim (Z-up metres, convex-hull colliders,
    mass, friction, physics material), then run physics checks. Deterministic: same input, same output.

    material: one of list_materials(). Choose from what the object looks like. Pass mass_kg when the
    real weight is known (hollow objects are over-estimated otherwise).
    scale: 0.01 if the report warns the scan is in centimetres.
    isolate: EXPERIMENTAL geometric guess at removing table/background (default off). Prefer
    inspect_scan first, then pass crop for the part you decide is the object.
    crop: [xmin, ymin, zmin, xmax, ymax, zmax] metres; keep only this box when the scan includes the
    table or background. Frame: x/y centred on the scan, z=0 at its lowest point.
    Returns a compact JSON summary (USD path, size, hulls, mass, stability, validation, warnings);
    the full report is written next to the USD (report_json).
    """
    try:
        r = pipeline.make_sim_ready(Path(glb_path), Path(out_dir), material=material, mass=mass_kg,
                                    scale=scale, up=up_axis, quality=quality, crop=crop, isolate=isolate)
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


# ============================================================================ replica workflow (no physics)
# Frame contract for every tool below: metres, Z-up, x/y centred, z=0 at the lowest point; that is the frame
# of ref_clean.glb from clean_scan, and the Blender world frame when that file is imported into Blender.


def _small(path: str, max_px: int) -> Image:
    from PIL import Image as PImage

    im = PImage.open(path).convert("RGB")
    im.thumbnail((max_px, max_px))
    out = str(Path(path).with_name(Path(path).stem + f"_{max_px}.jpg"))
    im.save(out, quality=82)
    return Image(path=out)


@mcp.tool()
def ingest_capture(folder: str, out_dir: str = "out_capture", glb_path: str | None = None, max_px: int = 1200) -> list:
    """Read a phone capture folder (keyframe photos, optional depth/camera files, optional reference photos,
    optional GLB) into out_dir: decoded frames, capture.json manifest (camera fx from EXIF, depth alignment)
    and a contact sheet of numbered thumbnails, which is returned as an image. Use view_frame to zoom into
    any frame. Depth maps are flagged untrusted for scale: use them for edges/shape only. Pass glb_path when
    the scan GLB was exported separately from the capture."""
    from .capture import ingest_capture as _ingest

    try:
        r = _ingest(Path(folder), Path(out_dir), glb=Path(glb_path) if glb_path else None)
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    return [json.dumps(r), _small(str(Path(out_dir) / "contact_sheet.jpg"), max_px)]


@mcp.tool()
def view_frame(capture_dir: str, index: int, box: list[float] | None = None, max_px: int = 700) -> list:
    """Look at one capture frame (index from the contact sheet) at higher resolution. box =
    [x0, y0, x1, y1] as fractions 0..1 of the photo zooms into a detail (labels, buttons, fasteners)."""
    from PIL import Image as PImage

    try:
        man = json.loads((Path(capture_dir) / "capture.json").read_text())
        fr = man["frames"][index]
        im = PImage.open(Path(capture_dir) / fr["photo"]).convert("RGB")
        if box:
            W, H = im.size
            im = im.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)))
        im.thumbnail((max_px, max_px))
        out = Path(capture_dir) / "views" / f"f{index}_{'_'.join(f'{b:.2f}' for b in box) if box else 'full'}.jpg"
        out.parent.mkdir(exist_ok=True)
        im.save(out, quality=85)
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    return [json.dumps({"frame": fr["id"], "reference": fr.get("reference"), "px": list(im.size), "path": str(out)}), Image(path=str(out))]


@mcp.tool()
def clean_scan(glb_path: str, out_dir: str = "out_ref", crop: list[float] | None = None, up_axis: str = "y",
               scale: float = 1.0) -> str:
    """Turn the scan into the measurement reference ref_clean.glb: crop (same frame/order as inspect_scan),
    weld, drop specks, light smoothing, de-yaw, z=0 at the lowest point. Geometry only. Decide the crop by
    looking (inspect_scan with crop previews it). Returns size and the path."""
    from .clean_scan import clean_scan as _clean

    try:
        return json.dumps(_clean(Path(glb_path), Path(out_dir), crop=crop, up=up_axis, scale=scale))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def blender_build(script_path: str, out_glb: str) -> str:
    """Run a bpy build script in a FRESH headless Blender and export its meshes to out_glb.
    Script contract: starts from an empty scene; one named object per real part; real primitives with
    enough segments and bevels; materials on Principled BSDF node inputs (find the node by type). It may
    import ref_clean.glb for measuring if it links it into a collection named "REF" (REF is not exported).
    Returns status, part count and the log tail (read errors there)."""
    from .blender_run import run_build

    try:
        return json.dumps(run_build(Path(script_path), Path(out_glb)))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def render_views(glb_path: str, out_png: str, max_px: int = 1100) -> list:
    """Render a GLB from front, back, left, right, top and iso into ONE sheet (Cycles, fresh headless Blender)
    and return it. Always check every side, not only the front."""
    from .blender_run import render_sheet

    try:
        r = render_sheet(Path(glb_path), Path(out_png))
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    if r["status"] != "success":
        return [json.dumps(r)]
    return [json.dumps({"status": "success", "sheet": r["sheet"]}), _small(r["sheet"], max_px)]


@mcp.tool()
def compare_to_scan(model_path: str, ref_glb: str, out_dir: str = "out_compare", max_px: int = 900) -> list:
    """Score a model (GLB or USD) against ref_clean.glb: silhouette IoU (3 views), depth error (5 sides),
    surface distance both ways, a mirror check, and a gate (a FLOOR, not the goal: also judge detail by eye
    against the capture photos). Returns compact JSON and the overlay image (green = both, red = model only,
    blue = scan only)."""
    from .compare import compare

    try:
        r = compare(Path(model_path), Path(ref_glb), Path(out_dir))
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    keep = ("views", "iou_min", "depth_mae_mean", "model_to_scan_pct_diag", "scan_to_model_pct_diag",
            "size_model_m", "size_scan_m", "mirror", "parts", "triangles", "gate", "gate_passed")
    return [json.dumps({k: r[k] for k in keep}), _small(r["overlay"], max_px)]


@mcp.tool()
def sections(ref_glb: str, axis: str = "z", n: int = 6, at: list[float] | None = None, model_path: str | None = None,
             out_dir: str = "out_sections", max_px: int = 900) -> list:
    """Cross-sections of the reference: the exact outline of the scan at chosen heights (axis x, y or z; n evenly
    spaced slices, or `at` = positions in metres), as simplified polygons in the build frame, plus an extent
    profile along the axis (a steady change = slanted face, a step = protruding block or recess). Silhouettes
    hide slanted plates and protrusions; slices do not. Take outlines from here instead of guessing, and slice
    the other axes too. With model_path, the model's slices are drawn in red over the scan's black (script frame,
    unaligned). Returns JSON and a slice sheet image. Use at most 2-3 calls per object (each is ~5k tokens)."""
    from .section import sections as _sections

    try:
        r = _sections(Path(ref_glb), axis, max(1, min(n, 12)), at, Path(model_path) if model_path else None,
                      Path(out_dir))
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    return [json.dumps({k: v for k, v in r.items() if k != "image"}), _small(r["image"], max_px)]


@mcp.tool()
def missing_volume(model_path: str, ref_glb: str, out_dir: str = "out_volume", tol_m: float | None = None) -> str:
    """Where is the model missing volume or has it invented some? After the same alignment as compare_to_scan,
    returns connected regions of scan surface that no model part covers (area, box in metres in the build frame
    AND in the model's own script frame, gap in cm, nearest part) and model parts that mostly lie outside the
    scan (guessed or misplaced). Regions are evidence, not verdicts: classify each as a real feature or scan junk
    (floor, neighbour, never-captured surface) and say why before editing. Needs a CLEAN reference (check
    size_scan_m first: a polluted crop turns floor into 'missing' regions)."""
    from .volume_diff import volume_diff

    try:
        return json.dumps(volume_diff(Path(model_path), Path(ref_glb), Path(out_dir), tol=tol_m))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


@mcp.tool()
def iterate_round(script_path: str, ref_glb: str, rounds_dir: str) -> list:
    """ONE build-and-check round in one call: fresh headless Blender build -> 6-side render -> compare against
    ref_clean.glb -> gain vs the previous round. Round N is written to rounds_dir/rN/. Returns compact JSON
    and ONE small image (render sheet + overlay). On a build error, returns only the error tail.
    Stop when every side matches the photos AND (gain.verdict == "no measurable gain" OR round >= 3)."""
    from .iterate import iterate

    try:
        r = iterate(Path(script_path), Path(ref_glb), Path(rounds_dir))
    except Exception as e:
        return [json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})]
    return [json.dumps(r)] + ([Image(path=r["image"])] if r.get("image") else [])


@mcp.tool()
def glb_to_usd(glb_path: str, out_usd: str, root_name: str | None = None) -> str:
    """Convert the finished multi-part GLB into a USD (one Mesh prim per part, UsdPreviewSurface materials,
    Z-up metres, standing on z=0). Refuses to overwrite an existing file."""
    from .glb_to_usd import convert

    try:
        return json.dumps(convert(Path(glb_path), Path(out_usd), "y", root_name))
    except Exception as e:
        return json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    mcp.run()
