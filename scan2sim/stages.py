"""Four-stage lineup render: 1 INPUT (raw scan) -> 2 CLEANED -> 3 CROPPED -> 4 FINAL (modeled), in one scene.

    scan2sim stages SCAN.glb MODEL.glb --crop XMIN YMIN ZMIN XMAX YMAX ZMAX -o lineup.png [--photos N]

The crop is in the frame of `scan2sim inspect` (x/y centred on the scan, z=0 at its lowest point, metres).
Stage 2 keeps the scan's texture: it merges duplicate vertices (welded seams), shades smooth and applies a
light smoothing pass. Stage 3 deletes everything outside the crop box. Fresh headless Blender, Cycles CPU.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from .blender_run import _run, _tail

_SCRIPT = textwrap.dedent(r'''
    import bpy, bmesh, sys, json, math, mathutils
    cfg = json.loads(sys.argv[sys.argv.index("--") + 1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    def import_glb(path):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        new = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in new if o.type == "MESH"]
        for o in new:
            o.select_set(False)
        return new, meshes

    def bounds(objs):
        lo = mathutils.Vector((1e9,) * 3); hi = mathutils.Vector((-1e9,) * 3)
        for o in objs:
            for c in o.bound_box:
                w = o.matrix_world @ mathutils.Vector(c)
                lo = mathutils.Vector([min(lo[i], w[i]) for i in range(3)])
                hi = mathutils.Vector([max(hi[i], w[i]) for i in range(3)])
        return lo, hi

    def tris(objs):
        return sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)

    def join(meshes, name):
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        o = bpy.context.view_layer.objects.active
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        o.name = name
        o.select_set(False)
        return o

    def place(objs, x):
        """Move a group so its bbox is centred on (x, 0) and stands on z=0."""
        lo, hi = bounds(objs)
        d = mathutils.Vector((x - (lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z))
        roots = [o for o in objs if o.parent is None]
        for o in roots:
            o.location += d
        return hi - lo

    # ---- stage 1: raw scan
    _, m1 = import_glb(cfg["scan"])
    s1 = join(m1, "S1_input")
    raw_tris = tris([s1])
    # normalise into the inspect frame (x/y centred on the scan, z=0 at lowest point)
    lo, hi = bounds([s1])
    s1.location -= mathutils.Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    bpy.ops.object.select_all(action="DESELECT"); s1.select_set(True); bpy.context.view_layer.objects.active = s1
    bpy.ops.object.transform_apply(location=True); s1.select_set(False)

    # ---- stage 2: cleaned copy (weld, smooth normals, light smoothing), texture kept
    s2 = s1.copy(); s2.data = s1.data.copy(); s2.name = "S2_cleaned"; sc.collection.objects.link(s2)
    bm = bmesh.new(); bm.from_mesh(s2.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=cfg["weld"])
    bm.to_mesh(s2.data); bm.free()
    for p in s2.data.polygons:
        p.use_smooth = True
    mod = s2.modifiers.new("smooth", "SMOOTH"); mod.factor = 0.5; mod.iterations = 3
    bpy.ops.object.select_all(action="DESELECT"); s2.select_set(True); bpy.context.view_layer.objects.active = s2
    bpy.ops.object.modifier_apply(modifier="smooth"); s2.select_set(False)

    # ---- stage 3: cropped copy of the cleaned scan
    s3 = s2.copy(); s3.data = s2.data.copy(); s3.name = "S3_cropped"; sc.collection.objects.link(s3)
    x0, y0, z0, x1, y1, z1 = cfg["crop"]
    bm = bmesh.new(); bm.from_mesh(s3.data)
    out = [v for v in bm.verts if not (x0 <= v.co.x <= x1 and y0 <= v.co.y <= y1 and z0 <= v.co.z <= z1)]
    bmesh.ops.delete(bm, geom=out, context="VERTS")
    bm.to_mesh(s3.data); bm.free()
    crop_tris = tris([s3])

    # ---- stage 4: modeled result
    new4, m4 = import_glb(cfg["model"])
    parts, model_tris = len(m4), tris(m4)

    # ---- layout: spacing from the largest footprint
    groups = [[s1], [s2], [s3], new4]
    sizes = [bounds(g)[1] - bounds(g)[0] for g in groups]
    gap = max(max(s.x for s in sizes), 0.3 * max(s.y for s in sizes)) * 1.35
    xs = [(i - 1.5) * gap for i in range(4)]
    for g, x in zip(groups, xs):
        place(g, x)
    big = max(max(s.x, s.y) for s in sizes); H = max(s.z for s in sizes)

    # ---- floor, world, light
    bpy.ops.mesh.primitive_plane_add(size=gap * 12, location=(0, 0, 0))
    fl = bpy.context.active_object; fm = bpy.data.materials.new("floor"); fm.use_nodes = True
    b = next(n for n in fm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.055, 0.055, 0.065, 1); b.inputs["Roughness"].default_value = 0.85
    fl.data.materials.append(fm)
    w = bpy.data.worlds.new("w"); w.use_nodes = True; sc.world = w
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.06, 0.06, 0.075, 1); bg.inputs["Strength"].default_value = 1.0
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.2; sun.angle = math.radians(6)
    so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(38), math.radians(-12), math.radians(-28))
    fill = bpy.data.lights.new("fill", "AREA"); fill.energy = 120 * gap * gap; fill.size = gap * 4
    fo = bpy.data.objects.new("fill", fill); sc.collection.objects.link(fo)
    fo.location = (0, -gap * 3, gap * 3); fo.rotation_euler = (math.radians(45), 0, 0)

    # ---- labels on the floor in front of each stage
    caps = cfg["captions"]
    caps = [c.format(raw_tris=f"{raw_tris/1000:.0f}k", crop_tris=f"{crop_tris/1000:.0f}k",
                     parts=parts, model_tris=f"{model_tris/1000:.0f}k") for c in caps]
    titles = ["1  INPUT", "2  CLEANED", "3  CROPPED", "4  FINAL"]
    tm = bpy.data.materials.new("text"); tm.use_nodes = True
    tb = next(n for n in tm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    tb.inputs["Base Color"].default_value = (0.82, 0.82, 0.85, 1); tb.inputs["Roughness"].default_value = 0.6
    ylab = -max(s.y for s in sizes) / 2 - big * 0.18
    for x, t, c in zip(xs, titles, caps):
        for txt, size, dy in ((t, big * 0.13, 0.0), (c, big * 0.042, -big * 0.11)):
            cu = bpy.data.curves.new("t", "FONT"); cu.body = txt; cu.size = size; cu.align_x = "CENTER"
            cu.extrude = size * 0.02
            ob = bpy.data.objects.new("label", cu); sc.collection.objects.link(ob)
            ob.location = (x, ylab + dy, 0.002); ob.data.materials.append(tm)

    # ---- camera: front, elevated, all four in frame
    cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam)
    sc.camera = cam; cd.lens = 40
    span = gap * 4.0
    elev = math.radians(cfg["elev"])
    dist = span * 1.24
    tgt = mathutils.Vector((0, ylab * 0.30, 0.0))
    cam.location = tgt + mathutils.Vector((0, -math.cos(elev) * dist, math.sin(elev) * dist))
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()

    try:
        sc.render.engine = "CYCLES"
    except TypeError as e:
        print("engine", e)
    sc.cycles.samples = cfg["samples"]; sc.cycles.use_denoising = True; sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = cfg["res"]
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in bpy.types.ColorManagedViewSettings.bl_rna.properties["view_transform"].enum_items] else sc.view_settings.view_transform
    sc.render.filepath = cfg["out"]
    bpy.ops.render.render(write_still=True)
    print("S2S_STAGES", json.dumps({"raw_tris": raw_tris, "crop_tris": crop_tris, "parts": parts, "model_tris": model_tris}))
''')

DEFAULT_CAPTIONS = [
    "Phone scan | {raw_tris} tris, everything the scan caught",
    "Welded seams, smooth normals, light smoothing",
    "Object isolated: crop box | {crop_tris} tris",
    "Rebuilt in Blender from scan{photos} | {parts} parts, {model_tris} tris",
]


def render_stages(scan: Path, model: Path, crop: list[float], out_png: Path, photos: int = 0,
                  res: tuple[int, int] = (2400, 900), samples: int = 48, elev: float = 50.0,
                  weld: float = 0.001, timeout: int = 1800) -> dict:
    out_png = Path(out_png).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    caps = [c.replace("{photos}", f" + {photos} photos" if photos else "") for c in DEFAULT_CAPTIONS]
    cfg = {"scan": str(Path(scan).resolve()), "model": str(Path(model).resolve()), "crop": list(crop),
           "out": str(out_png), "captions": caps, "res": list(res), "samples": samples, "elev": elev, "weld": weld}
    code, log = _run(_SCRIPT, [json.dumps(cfg)], timeout)
    stats = None
    for l in log.splitlines():
        if l.startswith("S2S_STAGES"):
            stats = json.loads(l.split(" ", 1)[1])
    ok = code == 0 and out_png.exists() and stats is not None
    return {"status": "success" if ok else "error", "png": str(out_png) if ok else None, "stats": stats,
            "log_tail": _tail(log, 4 if ok else 25)}
