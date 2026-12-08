"""Convert a modeled multi-part GLB (e.g. a `scan2sim blender` build) into a USD: one Mesh prim per named
part, one UsdPreviewSurface per material, Z-up metres, standing on z=0 and centred on x/y. Visual only.

    scan2sim usd MODEL.glb OUT.usda [--up y|z] [--name RootPrim]     (root defaults to the file stem)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

Y_TO_Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)


def safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return ("_" + s) if not s or s[0].isdigit() else s


def convert(glb: Path, out: Path, up: str = "y", root: str | None = None) -> dict:
    root = safe(root or Path(glb).stem)
    if Path(out).exists():
        raise FileExistsError(f"{out} exists; choose a new name (never overwrite silently)")
    sc = trimesh.load(glb, force="scene", process=False)
    base = Y_TO_Z if up == "y" else np.eye(4)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    top = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(top.GetPrim())
    UsdGeom.Scope.Define(stage, f"/{root}/Looks")
    mats, used = {}, set()
    items = []
    for node in sorted(sc.graph.nodes_geometry):
        T, g = sc.graph[node]
        geom = sc.geometry[g]
        if not isinstance(geom, trimesh.Trimesh) or not len(geom.faces):
            continue
        m = geom.copy()
        m.apply_transform(base @ T)
        items.append((node, m, geom))
    # stand on z=0, centred on x/y (the module's bounding box)
    lo = np.min([m.bounds[0] for _, m, _ in items], axis=0)
    hi = np.max([m.bounds[1] for _, m, _ in items], axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    ntri = 0
    for node, m, geom in items:
        name = safe(node)
        k = 1
        while name in used:
            k += 1
            name = f"{safe(node)}_{k}"
        used.add(name)
        mesh = UsdGeom.Mesh.Define(stage, f"/{root}/{name}")
        v = np.asarray(m.vertices) + shift
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(m.faces, np.int32).ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        vn = np.asarray(m.vertex_normals, np.float32)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vn))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mat = getattr(geom.visual, "material", None)
        mname = safe(getattr(mat, "name", None) or "default")
        col = (0.7, 0.7, 0.7)
        metallic, rough = 0.0, 0.6
        if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
            col = tuple(float(x) / 255.0 for x in mat.baseColorFactor[:3])
            metallic = float(getattr(mat, "metallicFactor", 0.0) or 0.0)
            rough = float(getattr(mat, "roughnessFactor", 0.6) or 0.6)
        if mname not in mats:
            mp = f"/{root}/Looks/{mname}"
            um = UsdShade.Material.Define(stage, mp)
            sh = UsdShade.Shader.Define(stage, mp + "/Surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
            um.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            mats[mname] = um
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mats[mname])
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        ntri += len(m.faces)
    stage.GetRootLayer().Save()
    return {"usd": str(out), "parts": len(items), "materials": len(mats), "triangles": ntri,
            "size_m": [round(float(x), 3) for x in (hi - lo)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("glb", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--up", default="y", choices=["y", "z"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; choose a new name (backup rule: never overwrite silently)")
    print(convert(a.glb, a.out, a.up, a.name))
