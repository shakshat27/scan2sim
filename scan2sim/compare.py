"""Quality gate for modeled assets: score a model (GLB or USD) against the cleaned scan reference.

Aligns the model to the reference (small translation + yaw search, no scaling: scale errors must show),
then measures
  * silhouette IoU from front / right / top,
  * depth-map error from six sides (front, back, left, right, top; catches chamfers, recesses, panels),
  * surface distance both ways (model->scan = accuracy, scan->model = completeness), as % of the diagonal,
  * part count and triangle count (information: detail level).
and writes an overlay sheet (green = both, red = model only, blue = scan only). Deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial import cKDTree

Y_TO_Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)

# name -> (horizontal axis, sign, depth axis, viewer side). viewer side -1: viewer at the low end of the depth axis.
VIEWS = {
    "front": (0, 1, 1, -1),
    "back": (0, -1, 1, +1),
    "right": (1, 1, 0, +1),
    "left": (1, -1, 0, -1),
    "top": (0, 1, 2, +1),
}
VERT = {"front": 2, "back": 2, "right": 2, "left": 2, "top": 1}


# ----------------------------------------------------------------------------- loading
def _box(size):
    return trimesh.creation.box(extents=size)


def _usd_parts(path: Path) -> list[tuple[str, trimesh.Trimesh]]:
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    parts = []
    for p in st.Traverse():
        img = UsdGeom.Imageable(p)
        if not img or img.ComputePurpose() in ("guide", "proxy") or img.ComputeVisibility() == "invisible":
            continue
        m = None
        if p.IsA(UsdGeom.Cube):
            s = float(UsdGeom.Cube(p).GetSizeAttr().Get())
            m = _box([s, s, s])
        elif p.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(p)
            r, h = float(c.GetRadiusAttr().Get()), float(c.GetHeightAttr().Get())
            m = trimesh.creation.cylinder(radius=r, height=h, sections=48)
            ax = str(c.GetAxisAttr().Get() or "Z")
            if ax == "X":
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            elif ax == "Y":
                m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        elif p.IsA(UsdGeom.Mesh):
            mm = UsdGeom.Mesh(p)
            pts = np.array(mm.GetPointsAttr().Get() or [], float)
            cnt = np.array(mm.GetFaceVertexCountsAttr().Get() or [], int)
            idx = np.array(mm.GetFaceVertexIndicesAttr().Get() or [], int)
            if len(pts) and len(cnt):
                tris, o = [], 0
                for k in cnt:
                    for j in range(1, k - 1):
                        tris.append([idx[o], idx[o + j], idx[o + j + 1]])
                    o += k
                m = trimesh.Trimesh(pts, tris, process=False)
        if m is None or len(m.faces) == 0:
            continue
        M = np.array(cache.GetLocalToWorldTransform(p))
        m.apply_transform(M.T)  # USD matrices are row-vector convention
        parts.append((p.GetName(), m))
    return parts


def load_model(path: Path, up: str = "y") -> list[tuple[str, trimesh.Trimesh]]:
    path = Path(path)
    if path.suffix.lower() in (".usd", ".usda", ".usdc"):
        return _usd_parts(path)
    sc = trimesh.load(path, force="scene", process=False)
    parts = []
    base = Y_TO_Z if up == "y" else np.eye(4)
    for node in sorted(sc.graph.nodes_geometry):
        T, g = sc.graph[node]
        geom = sc.geometry[g]
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces):
            m = geom.copy()
            m.apply_transform(base @ T)
            parts.append((node, m))
    return parts


# ----------------------------------------------------------------------------- geometry helpers
def _sample(meshes: list[trimesh.Trimesh], n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    areas = np.array([m.area for m in meshes])
    out = []
    for m, a in zip(meshes, areas):
        k = max(1, int(n * a / areas.sum()))
        out.append(trimesh.sample.sample_surface(m, k, seed=int(rng.integers(1 << 31)))[0])
    return np.vstack(out)


def _yaw(pts, deg, c):
    t = np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = pts.copy()
    q[:, :2] = (pts[:, :2] - c) @ R.T + c
    return q


def align(model_pts: np.ndarray, ref_pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (dx,dy,dz), yaw_deg, centre. Translation and yaw only, minimising the trimmed mean distance."""
    tree = cKDTree(ref_pts)
    c = (model_pts.min(axis=0)[:2] + model_pts.max(axis=0)[:2]) / 2
    rc = (np.percentile(ref_pts[:, :2], 2, axis=0) + np.percentile(ref_pts[:, :2], 98, axis=0)) / 2
    t0 = np.array([rc[0] - c[0], rc[1] - c[1], np.percentile(ref_pts[:, 2], 1) - model_pts[:, 2].min()])

    def cost(x):
        q = _yaw(model_pts, x[3], c) + x[:3]
        d = np.sort(tree.query(q)[0])
        return float(d[: int(0.8 * len(d))].mean())

    best = None
    for yaw0 in (0.0, -2.0, 2.0):
        r = minimize(cost, [*t0, yaw0], method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:3], float(best.x[3]), c


def _trimmed(model_pts, ref_pts, d, yaw, c) -> float:
    q = _yaw(model_pts, yaw, c) + d
    dd = np.sort(cKDTree(ref_pts).query(q)[0])
    return float(dd[: int(0.8 * len(dd))].mean())


def mirror_check(model_pts: np.ndarray, ref_pts: np.ndarray, base_cost: float) -> dict:
    """Score mirrored copies (x and y flipped about the model centre). A mirror that fits clearly better
    means the model was built or exported mirrored."""
    out = {"fit_mm": round(base_cost * 1000, 2)}
    c = (model_pts.min(0) + model_pts.max(0)) / 2
    for ax, name in ((0, "mirror_x"), (1, "mirror_y")):
        q = model_pts.copy()
        q[:, ax] = 2 * c[ax] - q[:, ax]
        d, yaw, cc = align(q, ref_pts)
        out[name + "_fit_mm"] = round(_trimmed(q, ref_pts, d, yaw, cc) * 1000, 2)
    best = min(out["mirror_x_fit_mm"], out["mirror_y_fit_mm"])
    out["warning"] = ("model fits the scan clearly better MIRRORED: check the build/export handedness"
                      if best < 0.8 * out["fit_mm"] else None)
    return out


def _apply(meshes, d, yaw, c):
    out = []
    t = np.radians(yaw)
    R = np.eye(4)
    R[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    for m in meshes:
        mm = m.copy()
        mm.apply_translation([-c[0], -c[1], 0])
        mm.apply_transform(R)
        mm.apply_translation([c[0] + d[0], c[1] + d[1], d[2]])
        out.append(mm)
    return out


# ----------------------------------------------------------------------------- rasterising
def _raster(V, F, view, lo, hi, res=360):
    ax, sg, ad, side = VIEWS[view]
    av = VERT[view]
    if view == "top":
        av = 1
    span_h, span_v = hi[ax] - lo[ax], hi[av] - lo[av]
    sc = (res - 8) / max(span_h, span_v)
    H, Wd = int(span_v * sc) + 8, int(span_h * sc) + 8
    h = V[:, ax] * sg
    hlo = lo[ax] if sg == 1 else -hi[ax]
    X = 4 + (h - hlo) * sc
    Y = H - 4 - (V[:, av] - lo[av]) * sc
    dist = (V[:, ad] - lo[ad]) if side == -1 else (hi[ad] - V[:, ad])
    ext = max(hi[ad] - lo[ad], 1e-9)
    tri_d = dist[F].mean(axis=1) / ext
    img = Image.new("I", (Wd, H), 0)
    d = ImageDraw.Draw(img)
    for i in np.argsort(-tri_d):  # far to near
        f = F[i]
        d.polygon([(X[f[0]], Y[f[0]]), (X[f[1]], Y[f[1]]), (X[f[2]], Y[f[2]])], fill=int(1 + tri_d[i] * 60000))
    return np.asarray(img, dtype=np.int64), ext


def compare(model_path: Path, ref_glb: Path, out_dir: Path, up: str = "y", ref_up: str = "y") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = load_model(model_path, up=up)
    if not parts:
        raise ValueError("model has no geometry")
    ref_parts = load_model(ref_glb, up=ref_up)
    rmesh = trimesh.util.concatenate([m for _, m in ref_parts])
    mm = [m for _, m in parts]
    mpts, rpts = _sample(mm, 6000), _sample([rmesh], 12000)
    d, yaw, c = align(mpts, rpts)
    mirror = mirror_check(mpts, rpts, _trimmed(mpts, rpts, d, yaw, c))
    mm = _apply(mm, d, yaw, c)
    mmesh = trimesh.util.concatenate(mm)
    diag = float(np.linalg.norm(rmesh.extents))

    a, b = _sample(mm, 8000, 1), _sample([rmesh], 16000, 2)
    dm = cKDTree(b).query(a)[0]  # model -> scan (accuracy)
    ds = cKDTree(a).query(b)[0]  # scan -> model (completeness)
    lo = np.minimum(rmesh.bounds[0], mmesh.bounds[0]) - 0.02 * diag
    hi = np.maximum(rmesh.bounds[1], mmesh.bounds[1]) + 0.02 * diag

    views, sheet = {}, []
    for v in VIEWS:
        dr, ext = _raster(rmesh.vertices, rmesh.faces, v, lo, hi)
        dmod, _ = _raster(mmesh.vertices, mmesh.faces, v, lo, hi)
        sr, sm = dr > 0, dmod > 0
        iou = float((sr & sm).sum() / max((sr | sm).sum(), 1))
        both = sr & sm
        mae = float(np.abs(dr[both] - dmod[both]).mean() / 60000) if both.any() else 1.0
        views[v] = {"iou": round(iou, 4), "depth_mae": round(mae, 4)}
        rgb = np.zeros(sr.shape + (3,), np.uint8) + 245
        rgb[sr & ~sm] = (60, 90, 230)
        rgb[sm & ~sr] = (230, 60, 60)
        rgb[both] = (70, 190, 90)
        sheet.append(Image.fromarray(rgb))
    W = max(i.width for i in sheet)
    Hh = max(i.height for i in sheet)
    cols = 3
    S = Image.new("RGB", (cols * W, 2 * Hh), (255, 255, 255))
    dr_ = ImageDraw.Draw(S)
    for k, (v, im) in enumerate(zip(VIEWS, sheet)):
        S.paste(im, ((k % cols) * W, (k // cols) * Hh))
        dr_.text(((k % cols) * W + 6, (k // cols) * Hh + 4), f"{v} IoU {views[v]['iou']:.3f}", fill=(0, 0, 0))
    S.save(out_dir / "overlay.png")

    res = {
        "model": str(model_path),
        "alignment": {"dx_dy_dz": [round(float(x), 4) for x in d], "yaw_deg": round(yaw, 3)},
        "views": views,
        "iou_mean": round(float(np.mean([x["iou"] for x in views.values()])), 4),
        "iou_min": round(float(min(x["iou"] for x in views.values())), 4),
        "depth_mae_mean": round(float(np.mean([x["depth_mae"] for x in views.values()])), 4),
        "model_to_scan_pct_diag": {"median": round(float(np.median(dm) / diag * 100), 3),
                                   "p90": round(float(np.percentile(dm, 90) / diag * 100), 3)},
        "scan_to_model_pct_diag": {"median": round(float(np.median(ds) / diag * 100), 3),
                                   "p90": round(float(np.percentile(ds, 90) / diag * 100), 3)},
        "size_model_m": [round(float(x), 3) for x in mmesh.extents],
        "size_scan_m": [round(float(x), 3) for x in rmesh.extents],
        "mirror": mirror,
        "parts": len(parts),
        "triangles": int(sum(len(m.faces) for m in mm)),
        "overlay": str(out_dir / "overlay.png"),
    }
    res["gate"] = {
        "iou_min>=0.90": res["iou_min"] >= 0.90,
        "depth_mae_mean<=0.03": res["depth_mae_mean"] <= 0.03,
        "model_to_scan_p90<=3%": res["model_to_scan_pct_diag"]["p90"] <= 3.0,
        "scan_to_model_p90<=4%": res["scan_to_model_pct_diag"]["p90"] <= 4.0,
    }
    res["gate_passed"] = all(res["gate"].values())
    (out_dir / "compare.json").write_text(json.dumps(res, indent=1))
    return res
