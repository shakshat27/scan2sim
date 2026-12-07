"""Physics smoke tests on the *written USD* (not in-memory data), using MuJoCo.

PhysX in Isaac Sim is the engine that matters (see isaac/validate_isaac.py); this runs anywhere
without a GPU so every asset gets a sanity check the moment it is produced.

Tests:
  rest  - place upright on the ground, simulate 2 s: must not drift, tip (if expected stable) or explode
  drop  - drop from 0.3 m in 3 seeded random orientations, simulate 3 s: must settle, not sink, not explode
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

DT = 0.002


@dataclass
class TestResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)


def read_physics_asset(usd_path: Path) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError("USD has no defaultPrim")
    mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
    hulls, friction, restitution = [], 0.5, 0.0
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            m = np.array(xf, dtype=np.float64)  # row-vector convention
            pts = (np.c_[pts, np.ones(len(pts))] @ m)[:, :3]
            hulls.append(pts)
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            if mat:
                api = UsdPhysics.MaterialAPI(mat.GetPrim())
                friction = api.GetDynamicFrictionAttr().Get() or friction
                restitution = api.GetRestitutionAttr().Get() or restitution
    if not hulls:
        raise ValueError("USD has no colliders")
    return {"mass": float(mass), "hulls": hulls, "friction": float(friction), "restitution": float(restitution)}


def _hull_volume(pts: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    return float(ConvexHull(pts).volume)


def build_model(asset: dict, z0: float, quat=(1, 0, 0, 0)) -> mujoco.MjModel:
    vols = [_hull_volume(h) for h in asset["hulls"]]
    density = asset["mass"] / sum(vols)
    meshes, geoms = [], []
    for i, h in enumerate(asset["hulls"]):
        verts = " ".join(f"{x:.6f}" for x in h.reshape(-1))
        meshes.append(f'<mesh name="h{i}" vertex="{verts}"/>')
        geoms.append(
            f'<geom type="mesh" mesh="h{i}" density="{density:.6f}" friction="{asset["friction"]:.3f} 0.005 0.0001"/>'
        )
    q = " ".join(f"{x:.6f}" for x in quat)
    xml = f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default><geom solref="0.005 1" solimp="0.95 0.99 0.001"/></default>
  <asset>{''.join(meshes)}</asset>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" friction="1 0.005 0.0001"/>
    <body name="obj" pos="0 0 {z0:.6f}" quat="{q}">
      <freejoint/>
      {''.join(geoms)}
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _min_z(model, data, asset) -> float:
    # MuJoCo re-centres each mesh on its own centroid/inertia frame, so use the compiled mesh
    # vertices with each geom's world pose rather than the original hull points.
    zmin = np.inf
    for g in range(model.ngeom):
        mid = model.geom_dataid[g]
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0:
            continue
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        verts = model.mesh_vert[a:a + n]
        R = data.geom_xmat[g].reshape(3, 3)
        zmin = min(zmin, float((verts @ R.T + data.geom_xpos[g])[:, 2].min()))
    return zmin


def _tilt_deg(data) -> float:
    R = data.xmat[1].reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def rest_test(asset: dict, expect_stable: bool, seconds: float = 2.0, max_tilt: float = 5.0) -> TestResult:
    # A 1 degree initial tilt: a stable object rights itself, an unstable one (cone on its tip) cannot
    # balance on numerical perfection.
    tilt0 = np.radians(1.0) / 2
    model = build_model(asset, z0=0.001, quat=(np.cos(tilt0), np.sin(tilt0), 0, 0))
    data = mujoco.MjData(model)
    start = data.qpos[:3].copy()
    max_speed = 0.0
    for _ in range(int(seconds / DT)):
        mujoco.mj_step(model, data)
        max_speed = max(max_speed, float(np.linalg.norm(data.qvel[:3])))
    drift = float(np.linalg.norm(data.qpos[:2] - start[:2]))
    tilt = _tilt_deg(data)
    exploded = max_speed > 5.0 or not np.isfinite(data.qpos).all()
    if expect_stable:
        passed = not exploded and drift < 0.01 and tilt < max_tilt
    else:  # we predicted it tips: pass if the simulator agrees (it moved) and stayed sane
        passed = not exploded and tilt >= 5.0
    return TestResult(
        "rest",
        passed,
        {"expected_stable": expect_stable, "drift_m": round(drift, 5), "tilt_deg": round(tilt, 2),
         "max_speed": round(max_speed, 3), "exploded": exploded},
    )


def drop_test(asset: dict, height: float = 0.3, trials: int = 3, seconds: float = 3.0) -> TestResult:
    rng = np.random.default_rng(0)
    runs = []
    for t in range(trials):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        model = build_model(asset, z0=height + _radius(asset), quat=q)
        data = mujoco.MjData(model)
        max_speed, min_z, tail_vz = 0.0, np.inf, 0.0
        steps = int(seconds / DT)
        tail_start = steps - int(0.5 / DT)
        for s in range(steps):
            mujoco.mj_step(model, data)
            max_speed = max(max_speed, float(np.linalg.norm(data.qvel[:3])))
            if s >= tail_start:
                tail_vz = max(tail_vz, abs(float(data.qvel[2])))
            if s % 10 == 0:
                min_z = min(min_z, _min_z(model, data, asset))
        final_speed = float(np.linalg.norm(data.qvel[:3]))
        final_ang = float(np.linalg.norm(data.qvel[3:]))
        free_fall = np.sqrt(2 * 9.81 * (height + 2 * _radius(asset)))
        exploded = max_speed > 2.5 * free_fall + 1 or not np.isfinite(data.qpos).all()
        vz = tail_vz  # max |vz| over the last 0.5 s: an oscillating body can read ~0 at any one instant
        # "calm": at rest, or rolling smoothly (a cone on its side rolls in circles forever; that is
        # correct physics, not a defect). Jitter/bouncing shows up as vertical velocity.
        rolling = final_speed >= 0.02
        settled = vz < 0.02 and final_speed < 0.5
        rest_z = _min_z(model, data, asset)
        # Judge sinking on the resting state; the impact transient is reported but only fails if gross.
        sank = rest_z < -0.003 or min_z < -0.02
        runs.append({"trial": t, "settled": settled, "rolling": rolling, "sank": sank, "exploded": exploded,
                     "resting_min_z": round(rest_z, 5), "impact_min_z": round(min_z, 5),
                     "final_speed": round(final_speed, 4), "tail_max_vz": round(vz, 4)})
    passed = all(r["settled"] and not r["sank"] and not r["exploded"] for r in runs)
    return TestResult("drop", passed, {"trials": runs})


def _radius(asset) -> float:
    pts = np.vstack(asset["hulls"])
    return float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())


def validate(usd_path: Path, expect_stable: bool = True, flat_base: bool = True) -> dict:
    """flat_base=False: curved bottoms settle onto a neighbouring collision facet, so allow 15 deg."""
    asset = read_physics_asset(Path(usd_path))
    results = [rest_test(asset, expect_stable, max_tilt=5.0 if flat_base else 15.0), drop_test(asset)]
    return {
        "engine": f"mujoco {mujoco.__version__}",
        "passed": all(r.passed for r in results),
        "tests": [asdict(r) for r in results],
    }
