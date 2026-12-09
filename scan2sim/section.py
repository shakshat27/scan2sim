"""Cross-sections and extent profile of the reference: the exact outline of the scan at chosen heights.

    scan2sim section ref_clean.glb --axis z --n 8 [--at 0.2 0.35] [--model model.glb] -o OUT

Silhouette views hide slanted plates and protruding blocks: a slanted face looks like a rectangle from the
front. A slice does not. It gives the real outline (as a simplified polygon, in metres, in the build frame),
and the extent profile shows where the footprint grows or shrinks along the axis (a slope is a steady change,
a protrusion is a step). With `--model`, the model's own slices are drawn in red over the scan's in black, in
the model's script frame (the build frame is the reference frame; no alignment is applied).
Deterministic; nothing here depends on the object.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .compare import _sample, load_model

AX = {"x": 0, "y": 1, "z": 2}
MAX_LOOPS = 6
MAX_VERTS = 40


def _rdp(p: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker on an open polyline (n,2)."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    n = np.hypot(*ab)
    v = p - a
    d = np.abs(ab[0] * v[:, 1] - ab[1] * v[:, 0]) / n if n > 1e-12 else np.hypot(v[:, 0], v[:, 1])
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([_rdp(p[: i + 1], eps)[:-1], _rdp(p[i:], eps)])
    return np.vstack([a, b])


def _loops(mesh: trimesh.Trimesh, axis: int, pos: float):
    """Closed/open outlines of the slice at axis=pos as lists of (n,2) arrays in the two other axes."""
    segs = trimesh.intersections.mesh_plane(mesh, np.eye(3)[axis], np.eye(3)[axis] * pos)
    if segs is None or len(segs) == 0:
        return []
    keep = [i for i in range(3) if i != axis]
    s = np.asarray(segs)[:, :, keep]
    # chain segments into polylines by endpoint matching
    key = lambda q: tuple(np.round(q, 5))
    ends: dict = {}
    for i, (a, b) in enumerate(s):
        ends.setdefault(key(a), []).append((i, 0))
        ends.setdefault(key(b), []).append((i, 1))
    used = np.zeros(len(s), bool)
    out = []
    for i0 in range(len(s)):
        if used[i0]:
            continue
        used[i0] = True
        line = [s[i0][0], s[i0][1]]
        for tail in (True, False):
            while True:
                q = line[-1] if tail else line[0]
                nxt = next(((j, e) for j, e in ends.get(key(q), []) if not used[j]), None)
                if nxt is None:
                    break
                j, e = nxt
                used[j] = True
                r = s[j][1 - e]
                line.append(r) if tail else line.insert(0, r)
        out.append(np.array(line))
    return out


def _slice(mesh, axis, pos, eps):
    res = []
    for L in _loops(mesh, axis, pos):
        if len(L) < 4:
            continue
        ext = L.max(0) - L.min(0)
        if max(ext) < 0.02:  # speckle
            continue
        x, y = L[:, 0], L[:, 1]
        area = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        simp = _rdp(L, eps)
        if len(simp) > MAX_VERTS:
            simp = _rdp(L, eps * 2.5)
        res.append({"area_m2": round(area, 4), "bbox_min": [round(float(v), 3) for v in L.min(0)],
                    "bbox_max": [round(float(v), 3) for v in L.max(0)],
                    "polygon": [[round(float(a), 3), round(float(b), 3)] for a, b in simp[:MAX_VERTS]]})
    res.sort(key=lambda r: -r["area_m2"])
    return res[:MAX_LOOPS]


def _profile(pts: np.ndarray, axis: int, lo: float, hi: float, bins: int = 24) -> list[dict]:
    keep = [i for i in range(3) if i != axis]
    edges = np.linspace(lo, hi, bins + 1)
    rows = []
    for k in range(bins):
        sel = (pts[:, axis] >= edges[k]) & (pts[:, axis] < edges[k + 1])
        if sel.sum() < 30:
            continue
        q = pts[sel][:, keep]
        rows.append({"at": round(float((edges[k] + edges[k + 1]) / 2), 3),
                     "min": [round(float(v), 3) for v in np.percentile(q, 1, axis=0)],
                     "max": [round(float(v), 3) for v in np.percentile(q, 99, axis=0)]})
    return rows


def _draw(slices_ref, slices_mod, axis, positions, bounds, out_png):
    keep = [i for i in range(3) if i != axis]
    lo, hi = bounds[0][keep], bounds[1][keep]
    n = len(positions)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    cell = 300
    W, H = cols * cell, rows * (cell + 18)
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    pad = 14
    sc = (cell - 2 * pad) / max(float((hi - lo).max()), 1e-6)

    def tx(p, cx, cy):
        return (cx + pad + (p[0] - lo[0]) * sc, cy + cell - pad - (p[1] - lo[1]) * sc)

    for i, pos in enumerate(positions):
        cx, cy = (i % cols) * cell, (i // cols) * (cell + 18)
        dr.rectangle([cx, cy, cx + cell - 1, cy + cell + 17], outline=(200, 200, 200))
        dr.text((cx + 4, cy + 2), f"{'xyz'[axis]}={pos:.3f}   (axes {'xyz'[keep[0]]} right, {'xyz'[keep[1]]} up)", fill=(0, 0, 0))
        for sl, col in ((slices_ref[i], (0, 0, 0)), (slices_mod[i] if slices_mod else [], (220, 30, 30))):
            for loop in sl:
                pl = [tx(p, cx, cy + 18) for p in loop["polygon"]]
                if len(pl) > 1:
                    dr.line(pl + ([pl[0]] if len(pl) > 2 else []), fill=col, width=2)
    img.save(out_png)


def sections(ref: Path, axis: str = "z", n: int = 8, at: list[float] | None = None, model: Path | None = None,
             out_dir: Path | None = None, up: str = "y", eps: float = 0.008) -> dict:
    a = AX[axis]
    rmesh = trimesh.util.concatenate([m for _, m in load_model(Path(ref), up="y")])
    lo, hi = float(rmesh.bounds[0][a]), float(rmesh.bounds[1][a])
    positions = [float(v) for v in at] if at else [float(v) for v in np.linspace(lo, hi, n + 2)[1:-1]]
    ref_sl = [_slice(rmesh, a, p, eps) for p in positions]
    mod_sl = None
    if model:
        mmesh = trimesh.util.concatenate([m for _, m in load_model(Path(model), up=up)])
        mod_sl = [_slice(mmesh, a, p, eps) for p in positions]
    res = {"axis": axis, "frame": "metres, Z-up, x/y centred, z=0 lowest; polygon points are the other two axes in "
                                  "x,y,z order", "scan_bounds_m": [[round(float(v), 3) for v in rmesh.bounds[0]],
                                                                    [round(float(v), 3) for v in rmesh.bounds[1]]],
           "extent_profile": _profile(_sample([rmesh], 30000, seed=5), a, lo, hi),
           "slices": [{"at": round(p, 3), "scan": s, **({"model": mod_sl[i]} if mod_sl else {})}
                      for i, (p, s) in enumerate(zip(positions, ref_sl))]}
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"sections_{axis}.png"
        _draw(ref_sl, mod_sl, a, positions, rmesh.bounds, png)
        res["image"] = str(png.resolve())
        (out_dir / f"sections_{axis}.json").write_text(json.dumps(res, indent=1))
    return res
