"""Generate deliberately messy GLBs that mimic phone-scan problems, until real scans arrive.

    python tests/make_test_glbs.py tests/scans
"""

import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def checker(n=256, squares=8):
    a = ((np.indices((n, n)) // (n // squares)).sum(axis=0) % 2).astype(np.uint8)
    rgb = np.stack([a * 200 + 30, a * 80 + 60, 255 - a * 200], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb)


def textured_box():
    """Plain textured box, glTF Y-up metres: the easy case."""
    m = trimesh.creation.box(extents=[0.20, 0.10, 0.15])
    m.unmerge_vertices()  # in place: per-face vertices so the UV layout can differ per face
    uv = np.c_[(m.vertices[:, 0] + 0.1) / 0.2, (m.vertices[:, 1] + 0.05) / 0.1 * 0.5 + (m.vertices[:, 2] > 0) * 0.5]
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=checker()))
    return trimesh.Scene(m)


def mug():
    """Concave (hollow cup + handle): needs real convex decomposition. Modelled Z-up then turned Y-up like glTF."""
    outer = trimesh.creation.cylinder(radius=0.045, height=0.10, sections=64)
    inner = trimesh.creation.cylinder(radius=0.040, height=0.10, sections=64)
    inner.apply_translation([0, 0, 0.007])
    try:
        cup = outer.difference(inner)
    except Exception:  # no boolean backend: build the shell manually
        ann = trimesh.creation.annulus(r_min=0.040, r_max=0.045, height=0.10, sections=64)
        base = trimesh.creation.cylinder(radius=0.045, height=0.007, sections=64)
        base.apply_translation([0, 0, -0.05 + 0.0035])
        cup = trimesh.util.concatenate([ann, base])
    handle = trimesh.creation.torus(major_radius=0.025, minor_radius=0.006, major_sections=48, minor_sections=16)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    handle.apply_translation([0.055, 0, 0])
    m = trimesh.util.concatenate([cup, handle])
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # Z-up -> Y-up
    m.visual.face_colors = [230, 230, 220, 255]
    return trimesh.Scene(m)


def chair_in_cm():
    """Nested scene graph in CENTIMETRES (a classic export mistake): tests transform baking + scale warning."""
    s = trimesh.Scene()
    seat = trimesh.creation.box(extents=[45, 4, 45])
    s.add_geometry(seat, node_name="seat", geom_name="seat", transform=trimesh.transformations.translation_matrix([0, 45, 0]))
    for i, (x, z) in enumerate([(-20, -20), (20, -20), (-20, 20), (20, 20)]):
        leg = trimesh.creation.box(extents=[3, 45, 3])
        s.add_geometry(leg, node_name=f"leg{i}", geom_name=f"leg{i}", parent_node_name="seat",
                       transform=trimesh.transformations.translation_matrix([x, -22.5, z]))
    back = trimesh.creation.box(extents=[45, 45, 3])
    s.add_geometry(back, node_name="back", geom_name="back", parent_node_name="seat",
                   transform=trimesh.transformations.translation_matrix([0, 24, -21]))
    return s


def noisy_scan_blob():
    """~330k-triangle noisy 'scan' with holes (not watertight): tests decimation, repair and speed."""
    m = trimesh.creation.icosphere(subdivisions=7, radius=0.08)
    rng = np.random.default_rng(1)
    v = m.vertices * np.array([1.0, 0.7, 0.9])
    v += rng.normal(scale=0.0008, size=v.shape)
    m = trimesh.Trimesh(v, m.faces, process=False)
    keep = np.ones(len(m.faces), bool)
    keep[rng.choice(len(m.faces), size=2000, replace=False)] = False  # punch holes
    m.update_faces(keep)
    m.visual.vertex_colors = (np.c_[np.abs(m.vertex_normals), np.ones(len(m.vertices))] * 255).astype(np.uint8)
    return trimesh.Scene(m)


def tippy_cone():
    """Cone standing on its tip: must be reported as NOT stable at rest."""
    m = trimesh.creation.cone(radius=0.05, height=0.12, sections=48)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))  # tip down (Z-up)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # -> Y-up
    m.visual.face_colors = [200, 60, 60, 255]
    return trimesh.Scene(m)


def table_scan_1m():
    """The realistic case: ~1M-triangle textured scan of a kettle-like object sitting on a table,
    underside MISSING (the phone never saw it), a flat-ish base, noise, glTF Y-up."""
    body = trimesh.creation.icosphere(subdivisions=8, radius=1.0)  # ~1.3M faces
    v = body.vertices.copy()
    z = v[:, 2]
    r = 0.07 + 0.025 * np.cos(np.clip(z, -1, 1) * 1.4)             # bulbous profile
    v[:, :2] *= r[:, None]
    v[:, 2] = (z + 1) / 2 * 0.18                                     # 18 cm tall
    rng = np.random.default_rng(3)
    v += rng.normal(scale=0.0005, size=v.shape)
    m = trimesh.Trimesh(v, body.faces, process=False)
    m.update_faces(m.triangles_center[:, 2] > 0.004)                 # cut away the unseen underside
    m.remove_unreferenced_vertices()
    uv = np.c_[(np.arctan2(m.vertices[:, 1], m.vertices[:, 0]) / (2 * np.pi)) % 1.0, m.vertices[:, 2] / 0.18]
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=checker(512, 16)))
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # -> Y-up
    return trimesh.Scene(m)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in [("textured_box", textured_box), ("mug", mug), ("chair_in_cm", chair_in_cm),
                     ("noisy_scan_blob", noisy_scan_blob), ("tippy_cone", tippy_cone), ("table_scan_1m", table_scan_1m)]:
        path = out / f"{name}.glb"
        fn().export(path)
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/scans"))
