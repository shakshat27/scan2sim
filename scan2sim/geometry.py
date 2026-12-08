"""Load, flatten and normalise a scanned GLB, and build its collision geometry.

Conventions of the output: metres, Z-up, origin at the bottom-centre of the
object's bounding box (so the asset sits on z=0 when placed at the origin).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

log = logging.getLogger(__name__)

# glTF is Y-up; Isaac Sim stages are Z-up. +90 deg about X maps +Y -> +Z.
Y_UP_TO_Z_UP = np.array(
    [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)

# PhysX convex hulls are limited to 255 vertices; 64 is PhysX's own default.
MAX_HULL_VERTICES = 64


@dataclass
class Part:
    """One visual sub-mesh with its own material/texture."""

    name: str
    mesh: trimesh.Trimesh


@dataclass
class LoadedAsset:
    name: str
    parts: list[Part]
    warnings: list[str] = field(default_factory=list)
    source_faces: int = 0

    def combined(self) -> trimesh.Trimesh:
        """All parts as one geometry-only mesh (no visuals)."""
        meshes = [trimesh.Trimesh(p.mesh.vertices, p.mesh.faces, process=False) for p in self.parts]
        return trimesh.util.concatenate(meshes)

    @property
    def bounds(self) -> np.ndarray:
        return np.array(self.combined().bounds)


def load_glb(path: Path, up: str = "y", scale: float = 1.0, crop: list[float] | None = None,
             isolate: bool = False) -> LoadedAsset:
    """Load a GLB/glTF, bake every node transform into its vertices and convert to Z-up metres."""
    path = Path(path)
    scene = trimesh.load(path, force="scene", process=False)
    parts: list[Part] = []
    warnings: list[str] = []

    # Bake nested node transforms (common in scans exported by phone apps).
    for i, node in enumerate(sorted(scene.graph.nodes_geometry)):
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        mesh = geom.copy()
        mesh.apply_transform(transform)
        parts.append(Part(name=f"part_{i:02d}", mesh=mesh))

    if not parts:
        raise ValueError(f"{path.name}: no triangle geometry found")

    source_faces = int(sum(len(p.mesh.faces) for p in parts))

    base = np.eye(4)
    if up.lower() == "y":
        base = Y_UP_TO_Z_UP
    elif up.lower() != "z":
        raise ValueError("up must be 'y' or 'z'")
    if scale != 1.0:
        base = trimesh.transformations.scale_matrix(scale) @ base
    for p in parts:
        p.mesh.apply_transform(base)
        _clean_visual_mesh(p.mesh)

    asset = LoadedAsset(name=_safe_name(path.stem), parts=parts, warnings=warnings, source_faces=source_faces)
    _recentre(asset)
    if crop is not None:
        _crop(asset, crop)
        _recentre(asset)
    elif isolate:
        if _isolate(asset):
            _recentre(asset)
    _check_scale(asset)
    return asset


def _isolate(asset: LoadedAsset) -> bool:
    """Automatically keep only the object of a scan that also captured its surroundings.

    Phone scans usually include the table or floor the object stood on, background fragments and
    floating specks. No coordinates are needed:
      1. support surface: the widest near-horizontal layer near the bottom, accepted only if it
         extends well beyond what stands on it (so a box's top face or a mug's inner floor, which do
         not, are never mistaken for a table); its faces are removed;
      2. fragments: faces are grouped into spatial clusters (occupied voxels, joined across small
         gaps); the biggest cluster is the object, and only clusters that are large relative to it
         or sit beside it are kept as its parts;
      3. safety: if that would discard most of the scan, nothing is changed.
    Deterministic (no randomness). Returns True if faces were removed."""
    from scipy import ndimage

    parts = asset.parts
    cent = np.vstack([p.mesh.triangles_center for p in parts])
    area = np.concatenate([p.mesh.area_faces for p in parts])
    nz = np.concatenate([p.mesh.face_normals[:, 2] for p in parts])
    n = len(cent)
    if n < 50:
        return False
    lo, hi = cent.min(axis=0), cent.max(axis=0)
    ext = hi - lo
    big = float(ext.max())
    if big <= 0:
        return False
    h = max(big / 100.0, 1e-3)  # voxel size
    keep = np.ones(n, bool)
    notes = []

    def clusters(idx):
        """Spatial clusters of the faces idx: occupied voxels, joined across gaps of about a voxel."""
        cl = cent[idx]
        vox = np.floor((cl - cl.min(axis=0)) / h).astype(int)
        grid = np.zeros(vox.max(axis=0) + 3, bool)
        grid[vox[:, 0] + 1, vox[:, 1] + 1, vox[:, 2] + 1] = True
        grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3, 3), bool))
        lab, nlab = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
        return lab[vox[:, 0] + 1, vox[:, 1] + 1, vox[:, 2] + 1], nlab

    # 1. support surface: widest near-horizontal layer low in the scan -----------------------
    plane_z = None
    up = np.abs(nz) > 0.8  # either winding: scans have arbitrary face orientation
    if up.sum() > 20:
        zb = np.floor((cent[:, 2] - lo[2]) / h).astype(int)
        hist = np.bincount(zb[up], weights=area[up], minlength=zb.max() + 2)
        layer = np.convolve(hist, np.ones(3), mode="same")  # +-1 voxel
        k = int(np.argmax(layer))
        pz = lo[2] + (k + 0.5) * h
        in_layer = up & (np.abs(cent[:, 2] - pz) <= 1.5 * h)
        if area[in_layer].sum() >= 0.10 * area.sum() and pz - lo[2] <= 0.35 * ext[2] + 2 * h:
            plane_z = pz
            plane_span = float(np.ptp(cent[in_layer][:, :2], axis=0).max())

    # 2. clusters: the object is the cluster resting on the support (else the biggest) ---------
    def pick(idx, touch_z):
        fl, nlab = clusters(idx)
        cl = cent[idx]
        ca = np.bincount(fl, weights=area[idx], minlength=nlab + 1)
        ca[0] = 0
        zmin = np.full(nlab + 1, np.inf)
        np.minimum.at(zmin, fl, cl[:, 2])
        cand = ca.copy()
        if touch_z is not None:
            cand[zmin > touch_z + 4 * h] = 0  # floating things cannot be the object
        main = int(np.argmax(cand))
        return fl, nlab, ca, main, cand[main] > 0

    idx_all = np.arange(n)
    removed_plane = False
    if plane_z is not None:
        idx = np.nonzero(cent[:, 2] > plane_z + 1.5 * h)[0]
        if len(idx) >= 50:
            fl, nlab, ca, main, found = pick(idx, plane_z)
            if found:
                mc = cent[idx][fl == main]
                if plane_span >= 1.5 * float(np.ptp(mc[:, :2], axis=0).max()):
                    removed_plane = True  # the layer is far wider than what stands on it: a table
    if removed_plane:
        keep &= cent[:, 2] > plane_z + 1.5 * h
        notes.append(f"support surface at z={plane_z - lo[2]:.3f} m removed")
        idx = np.nonzero(keep)[0]
        fl, nlab, ca, main, _ = pick(idx, plane_z)
    else:
        idx = idx_all
        fl, nlab, ca, main, _ = pick(idx, None)
    cl = cent[idx]
    mc = cl[fl == main]
    mlo, mhi = mc.min(axis=0), mc.max(axis=0)
    pad = 0.25 * (mhi - mlo)
    kept_lab = {main}
    for c in range(1, nlab + 1):
        if c == main or ca[c] == 0:
            continue
        centre = cl[fl == c].mean(axis=0)
        beside = bool(((centre >= mlo - pad) & (centre <= mhi + pad)).all())
        if ca[c] >= 0.2 * ca[main] or (beside and ca[c] >= 0.02 * ca[main]):
            kept_lab.add(c)
    ok = np.isin(fl, list(kept_lab))
    if (~ok).any():
        keep[idx[~ok]] = False
        notes.append(f"{nlab - len(kept_lab)} detached fragment(s) removed")

    # 3. safety ------------------------------------------------------------------------------
    if keep.all():
        return False
    if area[keep].sum() < 0.15 * area.sum() or keep.sum() < 50:
        asset.warnings.append("auto-isolate would have removed most of the scan, so it was skipped "
                              "(use crop to select the object by hand)")
        return False
    start = 0
    for p in parts:
        m = len(p.mesh.faces)
        p.mesh.update_faces(keep[start:start + m])
        p.mesh.remove_unreferenced_vertices()
        start += m
    asset.parts = [p for p in parts if len(p.mesh.faces)]
    asset.warnings.append(f"auto-isolate kept {int(keep.sum())} of {n} faces: " + "; ".join(notes))
    return True


def _crop(asset: LoadedAsset, box: list[float]) -> None:
    """Keep only faces whose centroid lies in box = [xmin, ymin, zmin, xmax, ymax, zmax] (metres, in the
    normalised frame: x/y centred on the scan, z=0 at its lowest point). Removes the table, background
    and floaters that a phone scan picks up around the object."""
    if len(box) != 6 or not all(box[i] < box[i + 3] for i in range(3)):
        raise ValueError("crop must be [xmin, ymin, zmin, xmax, ymax, zmax] with min < max")
    lo, hi = np.array(box[:3], float), np.array(box[3:], float)
    kept, before = [], 0
    for p in asset.parts:
        before += len(p.mesh.faces)
        c = p.mesh.triangles_center
        p.mesh.update_faces(((c >= lo) & (c <= hi)).all(axis=1))
        p.mesh.remove_unreferenced_vertices()
        if len(p.mesh.faces):
            kept.append(p)
    if not kept:
        raise ValueError("crop box removed every face; check it against the scan's extents")
    asset.parts = kept
    after = sum(len(p.mesh.faces) for p in kept)
    asset.warnings.append(f"crop kept {after} of {before} faces")


def _clean_visual_mesh(mesh: trimesh.Trimesh) -> None:
    """Drop NaN/degenerate faces without merging vertices (merging breaks UV seams)."""
    finite = np.isfinite(mesh.vertices).all(axis=1)
    if not finite.all():
        mesh.update_vertices(finite)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()


def _recentre(asset: LoadedAsset) -> None:
    lo, hi = asset.bounds
    offset = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for p in asset.parts:
        p.mesh.apply_translation(offset)


def _check_scale(asset: LoadedAsset) -> None:
    """Warn, never auto-rescale: scans are usually metres and big objects are plausible."""
    ext = asset.bounds[1] - asset.bounds[0]
    biggest = float(ext.max())
    if biggest > 5.0:
        asset.warnings.append(
            f"largest dimension is {biggest:.2f} m; if this is a tabletop object the scan is "
            f"probably in cm (use --scale 0.01) or mm (--scale 0.001)"
        )
    elif biggest < 0.01:
        asset.warnings.append(f"largest dimension is {biggest * 1000:.2f} mm; check units (--scale)")


def _safe_name(stem: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in stem)
    if not out or out[0].isdigit():
        out = "asset_" + out
    return out


# ---------------------------------------------------------------- collision


@dataclass
class CollisionResult:
    hulls: list[trimesh.Trimesh]
    method: str  # "coacd" | "convex_hull_fallback"
    decimated_faces: int
    watertight_input: bool
    seconds: float = 0.0
    note: str = ""


def collision_proxy(asset: LoadedAsset, target_faces: int = 20000) -> trimesh.Trimesh:
    """Geometry-only, merged, decimated copy used for decomposition and physics estimates."""
    m = asset.combined()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    if len(m.faces) > target_faces:
        import fast_simplification

        reduction = 1.0 - target_faces / len(m.faces)
        v, f = fast_simplification.simplify(
            np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64), target_reduction=reduction
        )
        m = trimesh.Trimesh(v, f, process=True)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)  # small holes only
    if not m.is_watertight:
        m = cap_open_base(m)
    trimesh.repair.fix_normals(m)
    return m


def cap_open_base(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close the big hole a phone scan leaves where the object sat on the table.

    Finds boundary loops whose vertices all lie in the bottom 15% of the object and closes each with a
    flat fan at the loop's lowest height. Open shells make convex decomposition slow and wrong (it
    decomposes a thin skin), and without a base the object has no flat footprint to stand on.
    """
    from collections import defaultdict

    edges = m.edges_sorted
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    if len(boundary) == 0:
        return m
    adj = defaultdict(list)
    for a, b in boundary:
        adj[a].append(b)
        adj[b].append(a)
    zmin, zmax = m.vertices[:, 2].min(), m.vertices[:, 2].max()
    limit = zmin + 0.15 * (zmax - zmin)
    seen, new_v, new_f = set(), [], []
    n0 = len(m.vertices)
    for start in list(adj):
        if start in seen:
            continue
        # walk the loop
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [x for x in adj[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        if len(loop) < 8:
            continue
        pts = m.vertices[loop]
        if pts[:, 2].max() > limit:
            continue  # a hole in the side or top: leave it, the hulls cover it
        base_z = float(pts[:, 2].min())
        centre = np.r_[pts[:, :2].mean(axis=0), base_z]
        flat = np.c_[pts[:, :2], np.full(len(pts), base_z)]
        ci = n0 + len(new_v)
        new_v.append(centre)
        ring = []
        for p in flat:  # flattened copy of the ring so the cap is planar
            ring.append(n0 + len(new_v))
            new_v.append(p)
        for i in range(len(loop)):
            new_f.append([ci, ring[i], ring[(i + 1) % len(ring)]])
            new_f.append([loop[i], loop[(i + 1) % len(loop)], ring[(i + 1) % len(ring)]])
            new_f.append([loop[i], ring[(i + 1) % len(ring)], ring[i]])
    if not new_f:
        return m
    out = trimesh.Trimesh(np.vstack([m.vertices, new_v]), np.vstack([m.faces, new_f]), process=True)
    out.merge_vertices()
    return out


def decompose(
    proxy: trimesh.Trimesh,
    threshold: float = 0.05,
    max_hulls: int = 16,
    seed: int = 0,
    timeout: float = 180.0,
    mcts: tuple[int, int, int] = (30, 10, 2),
    resolution: int = 500,
) -> CollisionResult:
    """Convex decomposition with CoACD (seeded => deterministic), in a subprocess with a timeout.

    Falls back to a single convex hull if CoACD fails or exceeds the timeout.
    """
    import time

    t0 = time.perf_counter()
    params = dict(
        threshold=threshold,
        max_convex_hull=max_hulls,
        max_ch_vertex=MAX_HULL_VERTICES,
        seed=seed,
        preprocess_mode="auto",
        preprocess_resolution=30,
        resolution=resolution,
        mcts_iterations=mcts[0],
        mcts_nodes=mcts[1],
        mcts_max_depth=mcts[2],
    )
    import json
    import subprocess
    import sys
    import tempfile

    raw, note = None, ""
    with tempfile.TemporaryDirectory(prefix="scan2sim_") as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(src, vertices=np.asarray(proxy.vertices, dtype=np.float64),
                 faces=np.asarray(proxy.faces, dtype=np.int32))
        try:
            # stdin/stdout detached: safe under an MCP stdio server (no inherited pipe, no stray prints).
            p = subprocess.run(
                [sys.executable, "-m", "scan2sim._coacd_job", str(src), str(dst), json.dumps(params)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=timeout, text=True,
            )
            if p.returncode == 0 and dst.exists():
                with np.load(dst) as d:  # close before the temp dir is removed (Windows file locks)
                    raw = [(np.array(d[f"v{i}"]), np.array(d[f"f{i}"])) for i in range(int(d["n"]))]
            else:
                note = f"CoACD failed (exit {p.returncode}): {(p.stderr or '').strip()[-300:]}"
        except subprocess.TimeoutExpired:
            note = f"CoACD did not finish within {timeout:.0f}s"

    hulls: list[trimesh.Trimesh] = []
    if raw:
        for v, f in raw:
            h = _clean_hull(trimesh.Trimesh(v, f, process=True))
            if h is not None:
                hulls.append(h)
    method = "coacd"
    if not hulls:
        method = "convex_hull_fallback"
        note = note or "CoACD returned no usable hulls"
        h = _clean_hull(proxy.convex_hull)
        hulls = [h] if h is not None else []
    # Stable ordering so output is byte-identical across runs.
    hulls.sort(key=lambda h: tuple(np.round(h.centroid, 6)) + (round(float(h.volume), 9),))
    return CollisionResult(
        hulls=hulls,
        method=method,
        decimated_faces=int(len(proxy.faces)),
        watertight_input=bool(proxy.is_watertight),
        seconds=time.perf_counter() - t0,
        note=note,
    )


def snap_base(
    hulls: list[trimesh.Trimesh], proxy: trimesh.Trimesh, height: float
) -> tuple[list[trimesh.Trimesh], int, bool]:
    """Restore a flat base on flat-bottomed objects.

    Convex decomposition plus the 64-vertex hull cap erode the bottom of an object: the base hull keeps
    only a few ground vertices (often along one edge), so the asset rests tilted or rocks. Scanned objects
    were resting on a table, so if the dense scan surface has a wide flat footprint we snap the hulls'
    near-ground vertices onto z=0 and re-cap them while protecting the ground ring.
    Curved/pointed bottoms (balls, cones) are left untouched.
    Returns (hulls, vertices snapped, base_is_flat).
    """
    pv = np.asarray(proxy.vertices)
    zmin = pv[:, 2].min()
    foot = pv[pv[:, 2] <= zmin + max(0.001, 0.005 * height)][:, :2]
    xy_ext = float(np.ptp(pv[:, :2], axis=0).max())
    flat = len(foot) >= 3 and float(np.ptp(foot, axis=0).max()) > 0.3 * xy_ext
    if not flat:
        return hulls, 0, False
    band = max(0.001, 0.03 * height)
    out, moved = [], 0
    for h in hulls:
        v = np.array(h.vertices)
        mask = v[:, 2] < band
        if mask.any():
            moved += int(mask.sum())
            v[mask, 2] = 0.0
            nh = _clean_hull(trimesh.Trimesh(v, h.faces, process=False), protect_ground=True)
            out.append(nh if nh is not None else h)
        else:
            out.append(h)
    return out, moved, True


def _clean_hull(h: trimesh.Trimesh, protect_ground: bool = False) -> trimesh.Trimesh | None:
    """Re-hull, enforce the PhysX vertex cap, and drop slivers PhysX would reject."""
    try:
        h = h.convex_hull
    except Exception:
        return None
    if len(h.vertices) > MAX_HULL_VERTICES:
        # Keep the vertices farthest along a fixed set of directions: deterministic and shape-preserving.
        h = _cap_vertices(h, MAX_HULL_VERTICES, protect_ground=protect_ground)
    if h is None or h.volume < 1e-9 or len(h.vertices) < 4:
        return None
    return h


def _cap_vertices(h: trimesh.Trimesh, cap: int, protect_ground: bool = False) -> trimesh.Trimesh | None:
    v = np.asarray(h.vertices)
    keep_ground = np.array([], dtype=int)
    if protect_ground:
        # Keep up to a third of the budget for the ground ring, evenly spread by angle.
        g = np.where(v[:, 2] <= 1e-9)[0]
        if len(g) > 0:
            c = v[g, :2].mean(axis=0)
            ang = np.arctan2(v[g, 1] - c[1], v[g, 0] - c[0])
            g = g[np.argsort(ang)]
            n = min(len(g), cap // 3)
            keep_ground = g[np.linspace(0, len(g) - 1, n).round().astype(int)]
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(cap * 4, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    proj = v @ dirs.T
    extreme = [i for i in dict.fromkeys(proj.argmax(axis=0).tolist()) if i not in set(keep_ground.tolist())]
    keep = np.array(list(keep_ground) + extreme[: max(0, cap - len(keep_ground))], dtype=int)
    try:
        return trimesh.Trimesh(h.vertices[keep]).convex_hull
    except Exception:
        return None
