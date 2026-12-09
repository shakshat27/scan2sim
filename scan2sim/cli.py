"""scan2sim command line.

    scan2sim make  scan.glb  -o out/ --material ceramic [--mass 0.35]
    scan2sim batch scans/    -o out/
    scan2sim bench scans/    -o out/ [--determinism]     # writes out/BENCHMARK.md
    scan2sim validate out/mug/mug.usd
    scan2sim materials
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-o", "--out", type=Path, default=Path("out"))
    p.add_argument("--material", default="plastic")
    p.add_argument("--mass", type=float, default=None, help="known mass in kg (overrides density estimate)")
    p.add_argument("--scale", type=float, default=1.0, help="multiply geometry (e.g. 0.01 for cm scans)")
    p.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the input (glTF is y)")
    p.add_argument("--quality", choices=["fast", "balanced", "fine"], default="balanced")
    p.add_argument("--crop", type=float, nargs=6, default=None, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                   help="keep only this box (m, scan-centred frame, z=0 at lowest point); removes table/background")
    p.add_argument("--isolate", action="store_true", help="EXPERIMENTAL automatic table/background removal (default off; use `scan2sim inspect` then --crop)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--usda", action="store_true", help="write human-readable .usda")


def _kwargs(a) -> dict:
    return dict(material=a.material, mass=a.mass, scale=a.scale, up=a.up, quality=a.quality,
                seed=a.seed, validate=not a.no_validate, usda=a.usda, crop=a.crop, isolate=a.isolate)


def _summary_line(r: dict) -> str:
    if "error" in r:
        return f"FAIL  {r['name']}: {r['error']}"
    v = r.get("validation", {})
    ok = "PASS" if v.get("passed") else ("----" if not v else "FAIL")
    g, p = r["geometry"], r["physics"]
    return (f"{ok}  {r['name']:<24} {r['timings_s']['total_convert']:6.1f}s  hulls={g['num_hulls']:<3} "
            f"mass={p['mass']:.3f}kg  stable={p['stable_at_rest']}  -> {r['usd']}")


def _isaac_python() -> str | None:
    import glob
    import os

    for cand in [os.environ.get("SCAN2SIM_ISAAC_PY", ""), *sorted(glob.glob(os.path.expanduser("~/isaac-sim*/python.sh"))),
                 os.path.expanduser("~/isaacsim/python.sh")]:
        if cand and Path(cand).exists() and "moveit" not in cand:
            return cand
    return None


def _run_all(a) -> int:
    """convert -> Isaac PhysX alive/rest/drop -> settled-pose PNG, one summary at the end."""
    import subprocess

    from . import pipeline

    r = pipeline.make_sim_ready(a.glb, a.out, **_kwargs(a))
    print(_summary_line(r))
    for w in r["warnings"]:
        print(f"  warning: {w}")
    if "error" in r or a.no_isaac:
        return 0 if "error" not in r else 1
    py = _isaac_python()
    if not py:
        print("Isaac Sim python.sh not found (set SCAN2SIM_ISAAC_PY); conversion done, Isaac check skipped")
        return 0
    root = Path(__file__).resolve().parent.parent
    usd = Path(r["usd"])
    res = a.out / r["name"] / "isaac_result.json"
    p = subprocess.run(["nice", "-n", "10", py, str(root / "isaac/validate_isaac.py"), "--usd", str(usd), "--headless",
                        "--out", str(res)], capture_output=True, text=True)
    try:
        d = json.loads(res.read_text())["results"][0]
        print("isaac   ", "PASS" if d["passed"] else "FAIL", " ".join(f"{t['name']}={'pass' if t['passed'] else 'FAIL'}" for t in d["tests"]))
    except Exception:
        print("isaac    no result (see Isaac output)")
    png = a.out / r["name"] / "settled.png"
    subprocess.run(["nice", "-n", "10", py, str(root / "isaac/render_check.py"), "--usd", str(usd), "--png", str(png)],
                   capture_output=True, text=True)
    print("render  ", png if png.exists() else "failed")
    ok = res.exists() and json.loads(res.read_text()).get("passed")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scan2sim", description="GLB scan -> sim-ready USD")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="convert one GLB")
    m.add_argument("glb", type=Path)
    _common(m)
    i = sub.add_parser("inspect", help="render annotated views + summary of a scan (what an agent looks at first)")
    i.add_argument("glb", type=Path)
    i.add_argument("-o", "--out", type=Path, default=Path("out_inspect"))
    i.add_argument("--up", choices=["y", "z"], default="y")
    i.add_argument("--scale", type=float, default=1.0)
    i.add_argument("--crop", type=float, nargs=6, default=None, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                   help="preview a crop box (frame of the first inspect)")
    cl = sub.add_parser("clean", help="stage 2: crop + weld + smooth + de-yaw a scan into a measurement reference")
    cl.add_argument("glb", type=Path)
    cl.add_argument("-o", "--out", type=Path, default=Path("out_ref"))
    cl.add_argument("--crop", type=float, nargs=6, default=None, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    cl.add_argument("--up", choices=["y", "z"], default="y")
    cl.add_argument("--scale", type=float, default=1.0)
    ca = sub.add_parser("capture", help="ingest a phone capture folder (photos+depth+GLB): frames, manifest, contact sheet")
    ca.add_argument("folder", type=Path)
    ca.add_argument("-o", "--out", type=Path, default=Path("out_capture"))
    ca.add_argument("--glb", type=Path, default=None, help="scan GLB exported separately (default: first *.glb in the folder)")
    vf = sub.add_parser("view", help="one capture frame (index from the contact sheet), optionally zoomed, as a small JPG")
    vf.add_argument("capture_dir", type=Path)
    vf.add_argument("index", type=int)
    vf.add_argument("--box", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="fractions 0..1 of the photo")
    vf.add_argument("--max-px", type=int, default=700)
    it = sub.add_parser("iterate", help="one round: build + 6-side render + compare + gain vs last round (one call)")
    it.add_argument("script", type=Path)
    it.add_argument("--ref", type=Path, required=True, help="ref_clean.glb from `scan2sim clean`")
    it.add_argument("-o", "--out", type=Path, required=True, help="rounds folder; round N goes to OUT/rN/")
    st = sub.add_parser("stages", help="four-stage lineup render: input, cleaned, cropped, final model")
    st.add_argument("scan", type=Path)
    st.add_argument("model", type=Path)
    st.add_argument("--crop", type=float, nargs=6, required=True, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    st.add_argument("-o", "--out", type=Path, required=True, help="output .png")
    st.add_argument("--photos", type=int, default=0, help="photos used (for the caption)")
    st.add_argument("--res", type=int, nargs=2, default=[2400, 900])
    st.add_argument("--samples", type=int, default=48)
    us = sub.add_parser("usd", help="modeled multi-part GLB -> USD (one prim per part, materials)")
    us.add_argument("glb", type=Path)
    us.add_argument("out", type=Path)
    us.add_argument("--up", choices=["y", "z"], default="y")
    us.add_argument("--name", default=None, help="root prim name (default: file stem)")
    bl = sub.add_parser("blender", help="run a bpy build script headless -> GLB (fresh Blender, never the open one)")
    bl.add_argument("script", type=Path)
    bl.add_argument("-o", "--out", type=Path, required=True, help="output .glb")
    rn = sub.add_parser("render", help="render a GLB from front/back/left/right/top/iso into one sheet")
    rn.add_argument("glb", type=Path)
    rn.add_argument("-o", "--out", type=Path, required=True, help="output .png")
    cp = sub.add_parser("compare", help="score a modeled GLB/USD against the cleaned reference (overlay + gate)")
    cp.add_argument("model", type=Path)
    cp.add_argument("ref", type=Path, help="ref_clean.glb from `scan2sim clean`")
    cp.add_argument("-o", "--out", type=Path, default=Path("out_compare"))
    cp.add_argument("--up", choices=["y", "z"], default="y", help="up axis of a GLB model (USD is always Z)")
    vd = sub.add_parser("volume", help="regions where the model is missing volume or invented some, in metres")
    vd.add_argument("model", type=Path)
    vd.add_argument("--ref", type=Path, required=True, help="ref_clean.glb from `scan2sim clean`")
    vd.add_argument("-o", "--out", type=Path, default=Path("out_volume"))
    vd.add_argument("--tol", type=float, default=None, help="distance in metres that counts as missing (default: auto)")
    vd.add_argument("--up", choices=["y", "z"], default="y", help="up axis of a GLB model (USD is always Z)")
    sc = sub.add_parser("section", help="cross-section outlines and extent profile of the reference")
    sc.add_argument("ref", type=Path, help="ref_clean.glb from `scan2sim clean`")
    sc.add_argument("--axis", choices=["x", "y", "z"], default="z")
    sc.add_argument("--n", type=int, default=6)
    sc.add_argument("--at", type=float, nargs="*", default=None, help="slice positions in metres (overrides --n)")
    sc.add_argument("--model", type=Path, default=None, help="overlay this model's slices in red")
    sc.add_argument("-o", "--out", type=Path, default=Path("out_sections"))
    r = sub.add_parser("run", help="one command: convert + Isaac Sim PhysX check + render PNG")
    r.add_argument("glb", type=Path)
    _common(r)
    r.add_argument("--no-isaac", action="store_true", help="convert only (skip the Isaac check and render)")
    b = sub.add_parser("batch", help="convert every GLB in a folder")
    b.add_argument("folder", type=Path)
    _common(b)
    be = sub.add_parser("bench", help="batch + benchmark table (BENCHMARK.md)")
    be.add_argument("folder", type=Path)
    be.add_argument("--determinism", action="store_true", help="convert everything twice and compare hashes")
    _common(be)
    v = sub.add_parser("validate", help="MuJoCo physics checks on a written USD")
    v.add_argument("usd", type=Path)
    sub.add_parser("materials", help="list known materials")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    from . import pipeline

    if a.cmd == "materials":
        from .physics import MATERIALS

        for k, (d, ms, md, r) in sorted(MATERIALS.items()):
            print(f"{k:<10} density={d:>6.0f} kg/m3  mu_s={ms:.2f} mu_d={md:.2f} e={r:.2f}")
        return 0
    if a.cmd == "validate":
        from .validate_mujoco import validate

        res = validate(a.usd)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if a.cmd == "inspect":
        from .inspect_scan import inspect_scan

        print(json.dumps(inspect_scan(a.glb, a.out, up=a.up, scale=a.scale, crop=a.crop), indent=1))
        return 0
    if a.cmd == "clean":
        from .clean_scan import clean_scan

        print(json.dumps(clean_scan(a.glb, a.out, crop=a.crop, up=a.up, scale=a.scale), indent=1))
        return 0
    if a.cmd == "capture":
        from .capture import ingest_capture

        print(json.dumps(ingest_capture(a.folder, a.out, glb=a.glb), indent=1))
        return 0
    if a.cmd == "view":
        from .mcp_server import view_frame

        print(view_frame(str(a.capture_dir), a.index, a.box, a.max_px)[0])
        return 0
    if a.cmd == "iterate":
        from .iterate import iterate

        r = iterate(a.script, a.ref, a.out)
        print(json.dumps(r))
        return 0 if r["status"] == "success" else 1
    if a.cmd == "stages":
        from .stages import render_stages

        r = render_stages(a.scan, a.model, a.crop, a.out, photos=a.photos, res=tuple(a.res), samples=a.samples)
        print(json.dumps(r, indent=1))
        return 0 if r["status"] == "success" else 1
    if a.cmd == "usd":
        from .glb_to_usd import convert

        print(json.dumps(convert(a.glb, a.out, a.up, a.name), indent=1))
        return 0
    if a.cmd in ("blender", "render"):
        from .blender_run import render_sheet, run_build

        r = run_build(a.script, a.out) if a.cmd == "blender" else render_sheet(a.glb, a.out)
        print(json.dumps(r, indent=1))
        return 0 if r["status"] == "success" else 1
    if a.cmd == "compare":
        from .compare import compare

        r = compare(a.model, a.ref, a.out, up=a.up)
        print(json.dumps({k: r[k] for k in ("views", "iou_mean", "iou_min", "depth_mae_mean", "model_to_scan_pct_diag",
                                             "scan_to_model_pct_diag", "size_model_m", "size_scan_m", "mirror", "parts",
                                             "triangles", "gate", "gate_passed", "overlay")}, indent=1))
        return 0 if r["gate_passed"] else 1
    if a.cmd == "volume":
        from .volume_diff import volume_diff

        print(json.dumps(volume_diff(a.model, a.ref, a.out, up=a.up, tol=a.tol), indent=1))
        return 0
    if a.cmd == "section":
        from .section import sections

        print(json.dumps(sections(a.ref, a.axis, a.n, a.at, a.model, a.out), indent=1))
        return 0
    if a.cmd == "run":
        return _run_all(a)
    if a.cmd == "make":
        r = pipeline.make_sim_ready(a.glb, a.out, **_kwargs(a))
        print(_summary_line(r))
        for w in r["warnings"]:
            print(f"  warning: {w}")
        return 0 if r.get("validation", {}).get("passed", True) else 1
    if a.cmd in ("batch", "bench"):
        reports = pipeline.batch(a.folder, a.out, **_kwargs(a))
        for r in reports:
            print(_summary_line(r))
        if a.cmd == "bench":
            from .bench import write_benchmark

            second = pipeline.batch(a.folder, a.out / "_determinism_run", **_kwargs(a)) if a.determinism else None
            path = write_benchmark(reports, a.out, second)
            print(f"\nbenchmark written to {path}")
        return 0 if all("error" not in r for r in reports) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
