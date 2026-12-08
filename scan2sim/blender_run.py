"""Headless Blender: run a build script -> GLB, and render a GLB from six sides into one sheet.

Never touches a user's open Blender: every call is a fresh `blender -b` process (nice 19, stdin detached,
output captured so nothing leaks into an MCP stdio stream).

Frame contract (same as `scan2sim clean`): Blender world, Z-up, metres. The cleaned reference
(`ref_clean.glb`) imported into Blender lands in exactly the frame the build must use.

Build-script contract:
  * the script starts from an EMPTY scene and creates mesh objects (one object per real part, named);
  * it may import the reference for measuring; put it in a collection named "REF" (it is not exported);
  * the runner exports every remaining mesh object to OUT.glb (glTF, +Y up, modifiers applied).
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

BLENDER = os.environ.get("SCAN2SIM_BLENDER", str(Path.home() / "blender-5.2.2-linux-x64" / "blender"))

_BUILD = textwrap.dedent('''
    import bpy, sys, runpy
    script, out = sys.argv[sys.argv.index("--") + 1:][:2]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runpy.run_path(script, run_name="__main__")
    ref = bpy.data.collections.get("REF")
    for o in list(bpy.data.objects):
        if (ref and o.name in ref.all_objects) or o.type != "MESH":
            o.select_set(False)
        else:
            o.select_set(True)
    n = sum(1 for o in bpy.data.objects if o.select_get())
    if n == 0:
        raise SystemExit("S2S_ERROR build script created no mesh objects")
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True)
    print("S2S_EXPORTED", n, out)
''')

_RENDER = textwrap.dedent('''
    import bpy, sys, math, mathutils
    glb, prefix, res = sys.argv[sys.argv.index("--") + 1:][:3]
    res = int(res)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    lo = mathutils.Vector((1e9,) * 3); hi = mathutils.Vector((-1e9,) * 3)
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ mathutils.Vector(c)
            lo = mathutils.Vector([min(lo[i], w[i]) for i in range(3)])
            hi = mathutils.Vector([max(hi[i], w[i]) for i in range(3)])
    ctr = (lo + hi) / 2; size = hi - lo; diag = size.length
    bpy.ops.mesh.primitive_plane_add(size=diag * 8, location=(ctr.x, ctr.y, lo.z))
    g = bpy.context.active_object
    gm = bpy.data.materials.new("ground"); gm.use_nodes = True
    bsdf = next(n for n in gm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.30, 0.31, 0.33, 1); bsdf.inputs["Roughness"].default_value = 0.9
    g.data.materials.append(gm)
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.0; sun.angle = math.radians(8)
    so = bpy.data.objects.new("sun", sun); bpy.context.collection.objects.link(so)
    so.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))
    w = bpy.data.worlds.new("w"); w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.55, 0.6, 0.7, 1); bg.inputs["Strength"].default_value = 0.9
    sc = bpy.context.scene; sc.world = w
    try:
        sc.render.engine = "CYCLES"
    except TypeError as e:
        print("engine", e)
    sc.cycles.samples = 24; sc.cycles.use_denoising = True; sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = res, int(res * 0.75)
    cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); bpy.context.collection.objects.link(cam)
    sc.camera = cam; cd.lens = 50
    views = {"front": ((0, -1, 0), 10), "back": ((0, 1, 0), 10), "left": ((-1, 0, 0), 10),
             "right": ((1, 0, 0), 10), "top": ((0, -0.001, 0), 89), "iso": ((1, -1.1, 0), 30)}
    for name, (d, elev) in views.items():
        d = mathutils.Vector(d).normalized(); e = math.radians(elev)
        pos = ctr + mathutils.Vector((d.x * math.cos(e), d.y * math.cos(e), math.sin(e))) * diag * 2.1
        cam.location = pos
        cam.rotation_euler = (ctr - pos).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{prefix}_{name}.png"
        bpy.ops.render.render(write_still=True)
    print("S2S_RENDERED", len(objs), tuple(round(x, 4) for x in size))
''')

VIEW_ORDER = ["front", "back", "left", "right", "top", "iso"]


def _run(code: str, args: list[str], timeout: int) -> tuple[int, str]:
    if not Path(BLENDER).exists():
        raise FileNotFoundError(f"Blender not found at {BLENDER} (set SCAN2SIM_BLENDER)")
    cmd = ["nice", "-n", "19", BLENDER, "-b", "--factory-startup", "--python-expr", code, "--", *args]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    log = (p.stdout or "") + (p.stderr or "")
    return p.returncode, log


def _tail(log: str, n: int = 25) -> str:
    keep = [l for l in log.splitlines() if l.strip() and not l.startswith(("Fra:", "Blender quit"))]
    return "\n".join(keep[-n:])


def run_build(script: Path, out_glb: Path, timeout: int = 600) -> dict:
    """Run a bpy build script headless and export its mesh objects to out_glb."""
    script, out_glb = Path(script).resolve(), Path(out_glb).resolve()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    code, log = _run(_BUILD, [str(script), str(out_glb)], timeout)
    ok = code == 0 and "S2S_EXPORTED" in log and out_glb.exists()
    parts = None
    for l in log.splitlines():
        if l.startswith("S2S_EXPORTED"):
            parts = int(l.split()[1])
    return {"status": "success" if ok else "error", "glb": str(out_glb) if ok else None, "parts": parts,
            "log_tail": _tail(log)}


def render_sheet(glb: Path, out_png: Path, res: int = 420, timeout: int = 900) -> dict:
    """Render a GLB from front/back/left/right/top/iso (Cycles CPU) and tile into one labelled sheet."""
    glb, out_png = Path(glb).resolve(), Path(out_png).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prefix = out_png.with_suffix("")
    code, log = _run(_RENDER, [str(glb), str(prefix), str(res)], timeout)
    shots = [Path(f"{prefix}_{v}.png") for v in VIEW_ORDER]
    if code != 0 or not all(s.exists() for s in shots):
        return {"status": "error", "log_tail": _tail(log)}
    ims = [Image.open(s).convert("RGB") for s in shots]
    w, h = ims[0].size
    sheet = Image.new("RGB", (3 * w, 2 * h), "white")
    dr = ImageDraw.Draw(sheet)
    for k, (v, im) in enumerate(zip(VIEW_ORDER, ims)):
        x, y = (k % 3) * w, (k // 3) * h
        sheet.paste(im, (x, y))
        dr.rectangle([x, y, x + 8 * len(v) + 8, y + 14], fill="black")
        dr.text((x + 4, y + 1), v, fill="white")
    sheet.save(out_png)
    for s in shots:
        s.unlink()
    return {"status": "success", "sheet": str(out_png), "log_tail": _tail(log, 3)}
