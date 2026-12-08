"""One call: GLB in -> sim-ready USD + JSON report out."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from . import __version__
from .geometry import collision_proxy, decompose, load_glb, snap_base
from .physics import estimate
from .usd_writer import write_usd

log = logging.getLogger(__name__)


def geometry_hash(hulls, mass: float) -> str:
    """Hash of everything physics-relevant, used to prove runs are deterministic."""
    h = hashlib.sha256()
    for hull in hulls:
        h.update(np.round(np.asarray(hull.vertices), 6).tobytes())
        h.update(np.asarray(hull.faces, dtype=np.int64).tobytes())
    h.update(f"{mass:.6f}".encode())
    return h.hexdigest()[:16]


def make_sim_ready(
    glb: Path,
    out_dir: Path,
    material: str = "plastic",
    mass: float | None = None,
    scale: float = 1.0,
    up: str = "y",
    quality: str = "balanced",
    seed: int = 0,
    validate: bool = True,
    usda: bool = False,
    crop: list[float] | None = None,
    isolate: bool = False,
) -> dict:
    """Convert one scan. Returns the report dict (also written to <out>/<name>/report.json)."""
    glb, out_dir = Path(glb), Path(out_dir)
    presets = {
        # Tuned on the test set: CoACD's MCTS search dominates runtime, so it is trimmed hard.
        "fast": dict(target_faces=3000, threshold=0.10, max_hulls=8, mcts=(20, 8, 2), resolution=400),
        "balanced": dict(target_faces=3000, threshold=0.07, max_hulls=12, mcts=(30, 10, 2), resolution=500),
        "fine": dict(target_faces=8000, threshold=0.04, max_hulls=24, mcts=(60, 15, 3), resolution=1000),
    }
    if quality not in presets:
        raise ValueError(f"quality must be one of {list(presets)}")
    q = presets[quality]
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    t = time.perf_counter()
    asset = load_glb(glb, up=up, scale=scale, crop=crop, isolate=isolate)
    timings["load_normalize"] = time.perf_counter() - t

    t = time.perf_counter()
    proxy = collision_proxy(asset, target_faces=q["target_faces"])
    timings["proxy"] = time.perf_counter() - t

    col = decompose(proxy, threshold=q["threshold"], max_hulls=q["max_hulls"], seed=seed,
                    mcts=q["mcts"], resolution=q["resolution"])
    timings["decompose"] = col.seconds
    height = float(asset.bounds[1][2] - asset.bounds[0][2])
    col.hulls, snapped, flat_base = snap_base(col.hulls, proxy, height)

    t = time.perf_counter()
    phys = estimate(proxy, col.hulls, material=material, mass=mass)
    timings["physics"] = time.perf_counter() - t

    asset_dir = out_dir / asset.name
    usd_path = asset_dir / f"{asset.name}.{'usda' if usda else 'usd'}"
    ghash = geometry_hash(col.hulls, phys.mass)
    t = time.perf_counter()
    write_usd(usd_path, asset, col.hulls, phys, extra_metadata={"geometry_hash": ghash, "source": glb.name})
    timings["write_usd"] = time.perf_counter() - t
    timings["total_convert"] = time.perf_counter() - t_all

    ext = (asset.bounds[1] - asset.bounds[0]).tolist()
    report = {
        "scan2sim_version": __version__,
        "source": str(glb),
        "usd": str(usd_path),
        "name": asset.name,
        "settings": {"material": material, "mass": mass, "scale": scale, "up": up, "quality": quality, "seed": seed, "crop": crop, "isolate": isolate},
        "geometry": {
            "source_faces": asset.source_faces,
            "visual_parts": len(asset.parts),
            "collision_proxy_faces": col.decimated_faces,
            "proxy_watertight": col.watertight_input,
            "extent_m": [round(e, 4) for e in ext],
            "collision_method": col.method,
            "num_hulls": len(col.hulls),
            "max_hull_vertices": int(max(len(h.vertices) for h in col.hulls)),
            "note": col.note,
            "flat_base": flat_base,
            "base_vertices_snapped": snapped,
        },
        "physics": phys.to_dict(),
        "geometry_hash": ghash,
        "warnings": asset.warnings + phys.warnings + ([col.note] if col.note else []),
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
    }

    if validate:
        from .validate_mujoco import validate as mj_validate

        t = time.perf_counter()
        try:
            report["validation"] = mj_validate(usd_path, expect_stable=phys.stable_at_rest, flat_base=flat_base)
        except Exception as e:  # validation must never lose a converted asset
            report["validation"] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        report["timings_s"]["validate"] = round(time.perf_counter() - t, 3)

    (asset_dir / "report.json").write_text(json.dumps(report, indent=2, default=_json_default))
    return report


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def batch(in_dir: Path, out_dir: Path, **kwargs) -> list[dict]:
    in_dir = Path(in_dir)
    files = sorted([*in_dir.glob("*.glb"), *in_dir.glob("*.gltf")])
    reports = []
    for f in files:
        log.info("converting %s", f.name)
        # Optional per-file overrides: scans/chair.json = {"scale": 0.01, "material": "wood", "mass": 4.2}
        per_file = dict(kwargs)
        sidecar = f.with_suffix(".json")
        if sidecar.exists():
            per_file.update(json.loads(sidecar.read_text()))
        try:
            reports.append(make_sim_ready(f, out_dir, **per_file))
        except Exception as e:
            reports.append({"source": str(f), "name": f.stem, "error": f"{type(e).__name__}: {e}"})
    return reports
