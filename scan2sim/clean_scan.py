"""Stage 2 of the real2sim workflow: turn a cropped scan into a clean MEASUREMENT REFERENCE.

weld seams -> drop floating specks -> light Taubin smoothing (keeps volume) -> de-yaw (the scan is rarely
aligned to the axes; the dominant wall direction is rotated onto x/y) -> z=0 at the lowest point.
Deterministic. Output is geometry only (no texture); it is what the builder measures and what the
comparison gate scores a model against.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from .geometry import load_glb


def dominant_yaw_deg(mesh: trimesh.Trimesh) -> float:
    """Yaw (deg, in (-45, 45]) of the dominant wall direction, from area-weighted face normals of the
    near-vertical faces folded modulo 90 degrees."""
    n = mesh.face_normals
    wall = np.abs(n[:, 2]) < 0.35
    if wall.sum() < 20:
        return 0.0
    a = np.arctan2(n[wall, 1], n[wall, 0])
    w = mesh.area_faces[wall]
    z = (w * np.exp(4j * a)).sum()
    return float(np.degrees(np.angle(z) / 4.0))


def clean_scan(glb: Path, out_dir: Path, crop: list[float] | None = None, up: str = "y", scale: float = 1.0,
               smooth_iters: int = 10, deyaw: bool = True) -> dict:
    glb, out_dir = Path(glb), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset = load_glb(glb, up=up, scale=scale, crop=crop, isolate=False)
    raw = asset.combined()
    n_raw = len(raw.faces)
    m = trimesh.Trimesh(raw.vertices, raw.faces, process=True)  # merges coincident vertices (welds seams)
    n_weld = len(m.vertices)
    # drop floating specks: connected pieces smaller than 1 % of the biggest
    comps = m.split(only_watertight=False)
    big = max(len(c.faces) for c in comps)
    keep = [c for c in comps if len(c.faces) >= 0.01 * big]
    m = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
    if smooth_iters:
        trimesh.smoothing.filter_taubin(m, iterations=smooth_iters)
    yaw = dominant_yaw_deg(m) if deyaw else 0.0
    if abs(yaw) > 0.05:
        c = m.vertices[:, :2].mean(axis=0)
        m.apply_translation([-c[0], -c[1], 0])
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-yaw), [0, 0, 1]))
    m.apply_translation(-np.array([(m.bounds[0][0] + m.bounds[1][0]) / 2, (m.bounds[0][1] + m.bounds[1][1]) / 2,
                                   m.bounds[0][2]]))
    m.fix_normals()
    # floor-skirt check: a reference whose lowest slab is much wider than its middle usually still holds the floor
    z = m.vertices[:, 2]
    h = float(z.max() - z.min()) or 1.0

    def _foot(sel) -> float:
        v = m.vertices[sel]
        return float(np.ptp(v[:, 0]) * np.ptp(v[:, 1])) if len(v) > 10 else 0.0

    low, mid = _foot(z < 0.08 * h), _foot((z > 0.25 * h) & (z < 0.75 * h))
    ratio = round(low / mid, 2) if mid > 0 else None
    skirt = bool(ratio is not None and ratio > 1.25)
    out = out_dir / "ref_clean.glb"
    # export in glTF Y-up so any viewer/loader (load_glb included) reads it back the same way
    mm = m.copy()
    mm.apply_transform(np.linalg.inv(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)))
    mm.export(out)
    info = {
        "ref": str(out),
        "frame": "metres (scan units), Z-up, x/y centred, z=0 at lowest point, de-yawed",
        "faces_raw": n_raw, "faces_clean": int(len(m.faces)), "verts_after_weld": int(n_weld),
        "specks_removed": len(comps) - len(keep),
        "yaw_removed_deg": round(yaw, 3),
        "size_m": [round(float(v), 4) for v in m.extents],
        "footprint_low_vs_mid": ratio,
        "floor_skirt_suspected": skirt,
    }
    if skirt:
        info["hint"] = ("the lowest slab is much wider than the middle: the floor or a neighbour is probably still "
                        "inside the crop. Raise the crop's lower z limit or tighten x/y, and preview all sides again.")
    (out_dir / "clean.json").write_text(json.dumps(info, indent=1))
    return info
