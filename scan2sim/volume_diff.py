"""Where is the model missing volume, and where did it invent some? Deterministic, per region, in metres.

    scan2sim volume MODEL.glb --ref ref_clean.glb -o OUT

The overlay of `compare` shows blue (scan only) and red (model only) per view, which an agent cannot turn into
edits. This tool answers in 3D instead, after the same translation+yaw alignment `compare` uses:

  * missing: scan surface points farther than `tol` from every model part, grouped into connected regions.
    Each region reports its size, its box in the build frame (and in the model's own script frame, since the
    alignment shifts the model by a few cm), how far the scan is from the model there, and the nearest part.
  * invented: model parts whose surface lies mostly farther than `tol` from the scan (guessed or misplaced
    parts), with how far outside they are.

Nothing here is tuned to an object. A region is evidence, not a verdict: the agent classifies each one as a
real feature or scan junk (floor, neighbour, never-captured surface) and says why.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .compare import _apply, _sample, align, load_model

MIN_AREA_CM2 = 15.0   # regions smaller than this are scan speckle
LINK_M = 0.04         # points closer than this belong to one region


def _labelled_samples(parts: list[tuple[str, trimesh.Trimesh]], n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    areas = np.array([m.area for _, m in parts])
    pts, names = [], []
    for (name, m), a in zip(parts, areas):
        k = max(8, int(n * a / areas.sum()))
        p = trimesh.sample.sample_surface(m, k, seed=int(rng.integers(1 << 31)))[0]
        pts.append(p)
        names += [name] * len(p)
    return np.vstack(pts), np.array(names)


def _to_script_frame(p: np.ndarray, d: np.ndarray, yaw: float, c: np.ndarray) -> np.ndarray:
    """Invert compare._apply: aligned = R(yaw)(m - c) + c + d (z: + dz)."""
    q = p.copy()
    q[:, :2] -= c + d[:2]
    t = np.radians(-yaw)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q[:, :2] = q[:, :2] @ R.T + c
    q[:, 2] -= d[2]
    return q


def _regions(pts: np.ndarray, link: float) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros(0, int)
    pairs = cKDTree(pts).query_pairs(link, output_type="ndarray")
    n = len(pts)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _r(x, k=3):
    return [round(float(v), k) for v in x]


def volume_diff(model_path: Path, ref_glb: Path, out_dir: Path | None = None, up: str = "y", ref_up: str = "y",
                tol: float | None = None, top: int = 12) -> dict:
    parts = load_model(Path(model_path), up=up)
    if not parts:
        raise ValueError("model has no geometry")
    rmesh = trimesh.util.concatenate([m for _, m in load_model(Path(ref_glb), up=ref_up)])
    mm = [m for _, m in parts]
    d, yaw, c = align(_sample(mm, 6000), _sample([rmesh], 12000))
    aligned = _apply(mm, d, yaw, c)
    aparts = [(n, m) for (n, _), m in zip(parts, aligned)]

    ref_pts = _sample([rmesh], 40000, seed=3)
    mod_pts, mod_names = _labelled_samples(aparts, 40000, seed=4)
    t_mod, t_ref = cKDTree(mod_pts), cKDTree(ref_pts)
    d_scan = t_mod.query(ref_pts)[0]               # scan point -> nearest model point
    d_model = t_ref.query(mod_pts)[0]              # model point -> nearest scan point
    diag = float(np.linalg.norm(rmesh.extents))
    tol_m = float(tol) if tol else max(0.02, 2.0 * float(np.median(d_scan)))
    area_per_pt = rmesh.area / len(ref_pts) * 1e4  # cm^2 of scan surface each sample stands for

    lo, hi = rmesh.bounds
    span = np.maximum(hi - lo, 1e-9)
    miss = d_scan > tol_m
    mp = ref_pts[miss]
    lab = _regions(mp, LINK_M)
    regions = []
    for k in np.unique(lab):
        sel = mp[lab == k]
        area = len(sel) * area_per_pt
        if area < MIN_AREA_CM2:
            continue
        ctr = sel.mean(axis=0)
        gap = d_scan[miss][lab == k]
        near = mod_names[t_mod.query(ctr)[1]]
        sp = _to_script_frame(sel, d, yaw, c)
        regions.append({
            "area_cm2": round(area, 1),
            "centre_build_m": _r(ctr),
            "box_build_m": [_r(sel.min(0)), _r(sel.max(0))],
            "box_script_m": [_r(sp.min(0)), _r(sp.max(0))],
            "size_m": _r(sel.max(0) - sel.min(0)),
            "pos_in_bbox_0to1": _r((ctr - lo) / span, 2),
            "mean_gap_cm": round(float(gap.mean()) * 100, 1),
            "max_gap_cm": round(float(gap.max()) * 100, 1),
            "nearest_part": str(near),
        })
    regions.sort(key=lambda r: -r["area_cm2"])

    invented = []
    far = d_model > tol_m
    for name in dict.fromkeys(mod_names):
        sel = mod_names == name
        frac = float(far[sel].mean())
        if frac >= 0.5:
            invented.append({"part": str(name), "frac_outside_scan": round(frac, 2),
                             "mean_gap_cm": round(float(d_model[sel].mean()) * 100, 1),
                             "centre_build_m": _r(mod_pts[sel].mean(0))})
    invented.sort(key=lambda r: -r["mean_gap_cm"])

    res = {
        "tol_m": round(tol_m, 4),
        "alignment_shift_m": _r(d, 4),
        "alignment_yaw_deg": round(yaw, 3),
        "scan_size_m": _r(rmesh.extents),
        "frames": "box_build_m = reference/build frame (metres, Z-up). box_script_m = same box in the model's own "
                  "coordinates (use these when editing the build script).",
        "missing_total_cm2": round(sum(r["area_cm2"] for r in regions), 1),
        "missing_regions": regions[:top],
        "missing_regions_omitted": max(0, len(regions) - top),
        "invented_parts": invented[:top],
        "note": "Regions are evidence, not verdicts: classify each as a real feature or scan junk "
                "(floor, neighbour, never-captured surface) and say why before editing.",
    }
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "volume_diff.json").write_text(json.dumps(res, indent=1))
    return res
