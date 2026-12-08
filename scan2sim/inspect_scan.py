"""Perception step for an agent: show what a scan contains so the AGENT can decide what the object is,
which part of the scan to keep, and what it is made of. Nothing here decides; it only describes.

Writes three annotated views (front / side / top, orthographic, textured colours, metre grid in the same
frame that `crop` uses) and returns a small JSON-able summary: extents, texture, and spatial clusters with
their boxes. Pure numpy + PIL, no GPU, deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import load_glb

# view name -> (horizontal axis, vertical axis, depth axis, depth sign so larger = nearer the viewer)
VIEWS = {
    "front": (0, 2, 1, -1),  # looking along +y: x right, z up
    "side": (1, 2, 0, 1),    # looking along -x: y right, z up
    "top": (0, 1, 2, 1),     # looking down: x right, y up
}


def _face_colours(mesh) -> np.ndarray:
    try:
        vc = mesh.visual.to_color().vertex_colors[:, :3].astype(float)
        return vc[mesh.faces].mean(axis=1)
    except Exception:
        return np.full((len(mesh.faces), 3), 170.0)


def _clusters(cent: np.ndarray, area: np.ndarray, h: float):
    from scipy import ndimage

    vox = np.floor((cent - cent.min(axis=0)) / h).astype(int)
    grid = np.zeros(vox.max(axis=0) + 3, bool)
    grid[vox[:, 0] + 1, vox[:, 1] + 1, vox[:, 2] + 1] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3, 3), bool))
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    fl = lab[vox[:, 0] + 1, vox[:, 1] + 1, vox[:, 2] + 1]
    return fl, n


def _nice_step(span: float) -> float:
    for s in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        if span / s <= 12:
            return s
    return 1.0


def _render(verts, faces, colours, normals, view, size, box_lo, box_hi, labels=None) -> Image.Image:
    ax, ay, ad, sign = VIEWS[view]
    pad = 46
    span_x, span_y = box_hi[ax] - box_lo[ax], box_hi[ay] - box_lo[ay]
    sc = (size - 2 * pad) / max(span_x, span_y, 1e-9)
    W, H = int(span_x * sc) + 2 * pad, int(span_y * sc) + 2 * pad

    def px(p):
        return (pad + (p[..., ax] - box_lo[ax]) * sc, H - pad - (p[..., ay] - box_lo[ay]) * sc)

    img = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(img)
    step = _nice_step(max(span_x, span_y))
    for axis, lo_, hi_ in ((ax, box_lo[ax], box_hi[ax]), (ay, box_lo[ay], box_hi[ay])):
        t = np.ceil(lo_ / step) * step
        while t <= hi_ + 1e-9:
            if axis == ax:
                x = pad + (t - box_lo[ax]) * sc
                d.line([(x, pad), (x, H - pad)], fill=(220, 220, 220))
                d.text((x - 12, H - pad + 4), f"{t:.2f}", fill=(90, 90, 90))
            else:
                y = H - pad - (t - box_lo[ay]) * sc
                d.line([(pad, y), (W - pad, y)], fill=(220, 220, 220))
                d.text((4, y - 5), f"{t:.2f}", fill=(90, 90, 90))
            t += step
    names = "xyz"
    d.text((W // 2 - 20, H - 14), f"{names[ax]} (m)", fill=(0, 0, 0))
    d.text((4, 4), f"{view}: {names[ay]} (m) up, {names[ax]} right", fill=(0, 0, 0))

    order = np.argsort(sign * verts[faces].mean(axis=1)[:, ad])  # far to near
    light = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    shade = 0.55 + 0.45 * np.abs(normals @ light)
    X, Y = px(verts)
    for i in order:
        f = faces[i]
        c = tuple(int(v) for v in np.clip(colours[i] * shade[i], 0, 255))
        d.polygon([(X[f[0]], Y[f[0]]), (X[f[1]], Y[f[1]]), (X[f[2]], Y[f[2]])], fill=c)
    if labels:
        for name, centre in labels:
            cx, cy = px(np.asarray(centre))
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(220, 0, 0), width=2)
            d.text((cx - 3, cy - 5), name, fill=(220, 0, 0))
    return img


def inspect_scan(glb: Path, out_dir: Path, up: str = "y", scale: float = 1.0, size: int = 640,
                 crop: list[float] | None = None) -> dict:
    """Render views of the scan (normalised frame: x/y centred, z=0 at its lowest point) and summarise it."""
    glb, out_dir = Path(glb), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset = load_glb(glb, up=up, scale=scale, crop=crop, isolate=False)
    verts, faces, cols, nrm, cent, area = [], [], [], [], [], []
    base = 0
    for p in asset.parts:
        m = p.mesh
        verts.append(np.asarray(m.vertices))
        faces.append(np.asarray(m.faces) + base)
        base += len(m.vertices)
        cols.append(_face_colours(m))
        nrm.append(np.asarray(m.face_normals))
        cent.append(m.triangles_center)
        area.append(m.area_faces)
    verts, faces, cols, nrm, cent, area = (np.vstack(verts), np.vstack(faces), np.vstack(cols),
                                           np.vstack(nrm), np.vstack(cent), np.concatenate(area))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = hi - lo

    # clusters: spatial groups of faces, lettered by area (A = biggest). The agent decides which is the object.
    h = max(float(ext.max()) / 100.0, 1e-3)
    fl, n = _clusters(cent, area, h)
    ca = np.bincount(fl, weights=area, minlength=n + 1)
    ca[0] = 0
    order = [int(c) for c in np.argsort(-ca) if ca[c] > 0][:8]
    clusters, labels = [], []
    for k, c in enumerate(order):
        sel = cent[fl == c]
        name = "ABCDEFGH"[k]
        clo, chi = sel.min(axis=0), sel.max(axis=0)
        clusters.append({"id": name, "area_share": round(float(ca[c] / area.sum()), 3),
                         "faces": int((fl == c).sum()),
                         "box": [round(float(v), 3) for v in [*clo, *chi]],  # [xmin,ymin,zmin,xmax,ymax,zmax] = crop format
                         "size_m": [round(float(v), 3) for v in chi - clo]})
        labels.append((name, (clo + chi) / 2))
    # near-horizontal layer low in the scan, a hint that a table/floor is in the scan
    flat = np.abs(nrm[:, 2]) > 0.8
    support = None
    if flat.sum() > 20:
        hist = np.bincount(np.floor((cent[flat, 2] - lo[2]) / h).astype(int), weights=area[flat])
        k = int(np.argmax(np.convolve(hist, np.ones(3), mode="same")))
        share = float(np.convolve(hist, np.ones(3), mode="same")[k] / area.sum())
        if share > 0.08:
            support = {"z_m": round(float(lo[2] + (k + 0.5) * h), 3), "area_share": round(share, 3)}

    views = {}
    for v in VIEWS:
        img = _render(verts, faces, cols, nrm, v, size, lo, hi, labels if v == "top" else None)
        path = out_dir / f"{asset.name}_{v}{'_crop' if crop else ''}.png"
        img.save(path)
        views[v] = str(path)
    return {
        "name": asset.name,
        "frame": "metres, Z-up; x/y centred on the scan, z=0 at its lowest point (the frame `crop` uses)",
        "extent_m": [round(float(v), 3) for v in ext],
        "faces": int(len(faces)),
        "textured": bool(asset.parts[0].mesh.visual.kind == "texture"),
        "support_layer": support,
        "clusters": clusters,
        "views": views,
        "warnings": asset.warnings,
    }
