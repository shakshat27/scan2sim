"""Write a sim-ready USD using only core UsdPhysics schemas (no PhysxSchema dependency).

Layout (defaultPrim = /<name>):

    /<name>                    Xform, RigidBodyAPI, MassAPI(mass)
        /visuals/part_XX       Mesh (render), UsdPreviewSurface material
        /colliders/hull_XX     Mesh (purpose=guide), CollisionAPI, MeshCollisionAPI(convexHull)
        /Looks/...             render materials
        /PhysicsMaterial       UsdPhysics.MaterialAPI (friction, restitution), bound with purpose 'physics'

Inertia is deliberately NOT authored: PhysX derives it from the colliders and the mass,
which avoids wrong principal axes (a classic source of jitter).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from . import __version__
from .geometry import LoadedAsset
from .physics import PhysicsProps


def write_usd(
    out_path: Path,
    asset: LoadedAsset,
    hulls: list[trimesh.Trimesh],
    phys: PhysicsProps,
    extra_metadata: dict | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tex_dir = out_path.parent / "textures"

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root_path = Sdf.Path(f"/{asset.name}")
    root = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root.GetPrim())

    meta = {"scan2sim_version": __version__, "material": phys.material, "mass_source": phys.mass_source}
    meta.update({k: str(v) for k, v in (extra_metadata or {}).items()})
    root.GetPrim().SetCustomData(meta)

    # Rigid body + mass.
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(float(phys.mass))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*phys.center_of_mass))

    # Visuals.
    UsdGeom.Scope.Define(stage, root_path.AppendChild("visuals"))
    UsdGeom.Scope.Define(stage, root_path.AppendChild("Looks"))
    for part in asset.parts:
        _write_visual(stage, root_path, part.name, part.mesh, tex_dir, out_path.parent)

    # Physics material.
    pmat_path = root_path.AppendChild("PhysicsMaterial")
    pmat = UsdShade.Material.Define(stage, pmat_path)
    pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
    pm.CreateStaticFrictionAttr(float(phys.static_friction))
    pm.CreateDynamicFrictionAttr(float(phys.dynamic_friction))
    pm.CreateRestitutionAttr(float(phys.restitution))

    # Colliders: one convex hull per child, never a triangle mesh (PhysX rejects those on dynamic bodies).
    col_scope = root_path.AppendChild("colliders")
    UsdGeom.Scope.Define(stage, col_scope)
    for i, h in enumerate(hulls):
        mesh = _define_mesh(stage, col_scope.AppendChild(f"hull_{i:02d}"), h.vertices, h.faces)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            pmat, UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
        )

    stage.GetRootLayer().Save()
    return out_path


def _define_mesh(stage, path, vertices, faces) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo, hi = v.min(axis=0), v.max(axis=0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    return mesh


def _write_visual(stage, root_path, name, tm: trimesh.Trimesh, tex_dir: Path, usd_dir: Path) -> None:
    mesh = _define_mesh(stage, root_path.AppendChild("visuals").AppendChild(name), tm.vertices, tm.faces)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(tm.vertex_normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    image, color = None, (0.7, 0.7, 0.7)
    vis = tm.visual
    uv = getattr(vis, "uv", None)
    if isinstance(vis, trimesh.visual.TextureVisuals):
        mat = vis.material
        image = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        factor = getattr(mat, "baseColorFactor", None)
        if factor is None:
            factor = getattr(mat, "diffuse", None)
        if factor is not None:
            f = np.asarray(factor, dtype=np.float64).reshape(-1)[:3]
            color = tuple((f / 255.0 if f.max() > 1.0 else f).tolist())
    elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "vertex":
        vc = np.asarray(vis.vertex_colors[:, :3], dtype=np.float32) / 255.0
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
        )
        pv.Set(Vt.Vec3fArray.FromNumpy(vc))

    if uv is not None and len(uv) == len(tm.vertices):
        # trimesh already converts glTF UVs (top-left origin) to the OpenGL/USD convention on load,
        # so no V flip here.
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    else:
        image = None

    mat_path = root_path.AppendChild("Looks").AppendChild(f"{name}_mat")
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path.AppendChild("PreviewSurface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)

    if image is not None:
        tex_dir.mkdir(parents=True, exist_ok=True)
        tex_file = tex_dir / f"{name}.png"
        image.convert("RGBA" if image.mode in ("RGBA", "LA", "P") else "RGB").save(tex_file)
        rel = tex_file.relative_to(usd_dir).as_posix()  # relative + forward slashes: portable Windows <-> Linux

        reader = UsdShade.Shader.Define(stage, mat_path.AppendChild("stReader"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, mat_path.AppendChild("diffuseTexture"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{rel}")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        diffuse.Set(Gf.Vec3f(*color))
        if isinstance(tm.visual, trimesh.visual.ColorVisuals):
            reader = UsdShade.Shader.Define(stage, mat_path.AppendChild("colorReader"))
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(reader.ConnectableAPI(), "result")

    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
