"""Physics checks for scan2sim USDs inside Isaac Sim (PhysX). Run with Isaac Sim's bundled Python:

    ~/isaacsim/python.sh isaac/validate_isaac.py --usd-dir out/ --headless
    ~/isaacsim/python.sh isaac/validate_isaac.py --usd out/mug/mug.usd --gui      # watch it

Imports only the standard library, pxr and omni.* (it runs in Isaac's Python, not the scan2sim venv).
Every call that may differ between Isaac Sim versions lives in the "VERSION-SENSITIVE" section, so a
fix on the day touches one place.

Tests per asset (same definitions as scan2sim/validate_mujoco.py):
  rest  - placed on the ground with a 1 degree tilt for 2 s: no drift/tip if predicted stable, no explosion
  drop  - dropped from 0.3 m in 3 seeded orientations for 3 s: settles, does not sink, does not explode
  alive - the body actually falls under gravity (catches assets PhysX silently ignored)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--usd", type=Path, action="append", default=[], help="asset USD (repeatable)")
ap.add_argument("--usd-dir", type=Path, help="scan2sim output folder: tests every <name>/<name>.usd[a]")
ap.add_argument("--out", type=Path, default=None, help="JSON results (default: <usd-dir or .>/isaac_results.json)")
gui = ap.add_mutually_exclusive_group()
gui.add_argument("--headless", action="store_true", default=True)
gui.add_argument("--gui", action="store_true")
ap.add_argument("--hold", action="store_true", help="with --gui: keep the window open at the end")
args, _unknown = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402  (must come before any omni import)

app = SimulationApp({"headless": not args.gui})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

OBJ = "/World/obj"
PHYSICS_HZ = 60.0

# Every pose/velocity below is read back from USD, so make sure PhysX writes results to USD.
_settings = carb.settings.get_settings()
for _key in ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd"):
    try:
        _settings.set(_key, True)
    except Exception as _e:  # pragma: no cover
        print(f"[isaac-validate] could not set {_key}: {_e}")


# ============================================================ VERSION-SENSITIVE (fix here on the day)


def isaac_version() -> str:
    try:
        from isaacsim.core.version import get_version

        v = get_version()
        return ".".join(str(x) for x in v[:3]) if isinstance(v, (tuple, list)) else str(v)
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


def fresh_stage() -> Usd.Stage:
    ctx = omni.usd.get_context()
    ctx.new_stage()
    app.update()
    return ctx.get_stage()


def run_physics(seconds: float) -> float:
    """Advance physics by `seconds` of simulated time. Returns the simulated time actually advanced.

    Uses timeline play + app.update(): the method the isaacsim-mcp-server V5 adapter verified works
    in a standalone/step-only setting. The loop is bounded by simulated time (not frame count), so it
    stays correct whatever the per-frame dt is.
    """
    tl = omni.timeline.get_timeline_interface()
    t0 = tl.get_current_time()
    tl.play()
    frames, max_frames = 0, int(seconds * PHYSICS_HZ * 4) + 10
    while tl.get_current_time() - t0 < seconds and frames < max_frames:
        app.update()
        frames += 1
    tl.pause()
    return tl.get_current_time() - t0


def physx_position(path: str):
    """Pose straight from PhysX (not USD), used to tell 'body not simulated' from 'USD write-back off'."""
    try:
        import omni.physx

        r = omni.physx.get_physx_interface().get_rigidbody_transformation(path)
        if r and r.get("ret_val", True):
            p = r["position"]
            return [float(p[0]), float(p[1]), float(p[2])]
    except Exception:
        pass
    return None


def stop_physics() -> None:
    omni.timeline.get_timeline_interface().stop()
    app.update()


# ============================================================ scene


def build_scene(usd_path: Path, pos, quat_wxyz) -> Usd.Stage:
    stage = fresh_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")

    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.CreateSizeAttr(1.0)
    gx = UsdGeom.Xformable(ground)
    gx.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    gx.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    gmat = UsdShade.Material.Define(stage, "/World/groundMaterial")
    gm = UsdPhysics.MaterialAPI.Apply(gmat.GetPrim())
    gm.CreateStaticFrictionAttr(1.0)
    gm.CreateDynamicFrictionAttr(1.0)
    gm.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(gmat, materialPurpose="physics")

    obj = stage.DefinePrim(OBJ, "Xform")
    obj.GetReferences().AddReference(str(usd_path.resolve()))
    x = UsdGeom.Xformable(obj)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_wxyz))
    app.update()
    return stage


def body_prim(stage: Usd.Stage) -> Usd.Prim:
    """The rigid body to track: OBJ itself, or (articulated assets whose root is a plain Xform) the first
    descendant with RigidBodyAPI named Base, else the first one found."""
    obj = stage.GetPrimAtPath(OBJ)
    if obj.HasAPI(UsdPhysics.RigidBodyAPI):
        return obj
    bodies = [q for q in Usd.PrimRange(obj) if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    return next((q for q in bodies if q.GetName() == "Base"), bodies[0] if bodies else obj)


def state(stage: Usd.Stage) -> dict:
    prim = body_prim(stage)
    obj_prim = stage.GetPrimAtPath(OBJ)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = m.ExtractTranslation()
    zx, zy, zz = m[2][0], m[2][1], m[2][2]  # body z-axis in world (row-vector convention)
    n = math.sqrt(zx * zx + zy * zy + zz * zz) or 1.0
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, zz / n))))
    # lowest collider vertex in world space. The aligned bbox of a tilted body reaches below the
    # real lowest point, which made every tilted resting object look like it sank.
    low = float("inf")
    for q in Usd.PrimRange(obj_prim):
        mq = UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) if q.IsA(UsdGeom.Xformable) else None
        if q.IsA(UsdGeom.Mesh) and "/colliders/" in q.GetPath().pathString:
            for pt in UsdGeom.Mesh(q).GetPointsAttr().Get() or []:
                low = min(low, mq.Transform(Gf.Vec3d(pt))[2])
        elif mq is not None and q.HasAPI(UsdPhysics.CollisionAPI) and "/colliders/" not in q.GetPath().pathString:
            # primitive-based assets: Cube / Cylinder / Mesh prims that carry CollisionAPI themselves
            pts = []
            if q.IsA(UsdGeom.Cube):
                h = UsdGeom.Cube(q).GetSizeAttr().Get() / 2
                pts = [(sx * h, sy * h, sz * h) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            elif q.IsA(UsdGeom.Cylinder):
                c = UsdGeom.Cylinder(q)
                r, hh, ax = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get() / 2, c.GetAxisAttr().Get()
                for k in range(16):
                    u, v = r * math.cos(2 * math.pi * k / 16), r * math.sin(2 * math.pi * k / 16)
                    for e in (-hh, hh):
                        pts.append({"X": (e, u, v), "Y": (u, e, v)}.get(ax, (u, v, e)))
            elif q.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(q).GetPointsAttr().Get() or []
            for pt in pts:
                low = min(low, mq.Transform(Gf.Vec3d(*[float(t) for t in pt]))[2])
    vel = prim.GetAttribute("physics:velocity").Get() if prim.GetAttribute("physics:velocity") else None
    ang = prim.GetAttribute("physics:angularVelocity").Get() if prim.GetAttribute("physics:angularVelocity") else None
    finite = all(math.isfinite(v) for v in (pos[0], pos[1], pos[2]))
    return {
        "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "tilt_deg": tilt,
        "min_z": low if low != float("inf") else float("nan"),
        "speed": math.sqrt(sum(float(v) ** 2 for v in vel)) if vel is not None else None,
        "vz": float(vel[2]) if vel is not None else None,
        "ang_speed_deg": math.sqrt(sum(float(v) ** 2 for v in ang)) if ang is not None else None,
        "finite": finite,
    }


def radius(usd_path: Path) -> float:
    st = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    r = cache.ComputeWorldBound(st.GetDefaultPrim()).ComputeAlignedRange()
    d = r.GetMax() - r.GetMin()
    return 0.5 * math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)


def quat_axis_angle(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def random_quat(rng: random.Random):
    q = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(x * x for x in q))
    return tuple(x / n for x in q)


# ============================================================ tests


def rest_test(usd: Path, expect_stable: bool, max_tilt: float | None = 5.0, sink_tol: float = 0.003) -> dict:
    stage = build_scene(usd, (0, 0, 0.001), quat_axis_angle((1, 0, 0), 1.0))
    s0 = state(stage)
    simulated = run_physics(2.0)
    s1 = state(stage)
    stop_physics()
    drift = math.hypot(s1["pos"][0] - s0["pos"][0], s1["pos"][1] - s0["pos"][1])
    exploded = not s1["finite"] or (s1["speed"] or 0) > 5 or s1["pos"][2] > 1.0
    if expect_stable:
        # max_tilt None (curved base): which facet a rounded body rests on is arbitrary, so tilt is not judged
        passed = (not exploded and drift < 0.01 and (max_tilt is None or s1["tilt_deg"] < max_tilt)
                  and s1["min_z"] > -sink_tol)
    else:
        passed = not exploded and s1["tilt_deg"] >= 5
    return {"name": "rest", "passed": passed, "expected_stable": expect_stable, "simulated_s": round(simulated, 3),
            "drift_m": round(drift, 5), "tilt_deg": round(s1["tilt_deg"], 2), "min_z": round(s1["min_z"], 5),
            "exploded": exploded}


def drop_test(usd: Path, height=0.3, trials=3, sink_tol: float = 0.003) -> tuple[dict, dict]:
    rng = random.Random(0)
    r = radius(usd)
    runs, alive = [], None
    for t in range(trials):
        z0 = height + r
        stage = build_scene(usd, (0, 0, z0), random_quat(rng))
        start = state(stage)
        run_physics(0.25)
        early = state(stage)
        if alive is None:
            fell = start["pos"][2] - early["pos"][2]
            px = physx_position(body_prim(stage).GetPath().pathString)
            px_fell = (start["pos"][2] - px[2]) if px else None
            note = ""
            if fell <= 0.05:
                if px_fell is not None and px_fell > 0.05:
                    note = "PhysX moved the body but USD did not update: physics write-back to USD is off (harness issue, not the asset)"
                else:
                    note = "body did not fall: PhysX did not simulate it as a rigid body"
            alive = {"name": "alive", "passed": fell > 0.05, "fell_in_0.25s_m": round(fell, 4),
                     "physx_fell_m": round(px_fell, 4) if px_fell is not None else None, "note": note}
        run_physics(2.25)
        # wait for the body to settle: judge the last 0.5 s window, and if it is still moving give it
        # more time (a big heavy body tumbling from a random pose needs longer than 2.75 s), up to 8 s more
        for _window in range(17):
            tail_vz = 0.0
            prev_z = state(stage)["pos"][2]
            for _ in range(10):
                run_physics(0.05)
                st_ = state(stage)
                # vertical speed from the actual position change: a sleeping PhysX body keeps its stale
                # last velocity in USD (measured 2026-12-08: box at rest reads vz=0.024 forever)
                tail_vz = max(tail_vz, abs(st_["pos"][2] - prev_z) / 0.05)
                prev_z = st_["pos"][2]
            if tail_vz < 0.02:
                break
        end = state(stage)
        end["vz"] = tail_vz
        stop_physics()
        exploded = not end["finite"] or end["pos"][2] > z0 + 0.1 or (end["speed"] or 0) > 20
        # calm = at rest or rolling smoothly; jitter/bouncing shows up as vertical velocity
        settled = end["vz"] is None or (abs(end["vz"]) < 0.02 and (end["speed"] or 0) < 0.5)
        sank = end["min_z"] < -sink_tol
        runs.append({"trial": t, "settled": settled, "sank": sank, "exploded": exploded,
                     "resting_min_z": round(end["min_z"], 5), "final_speed": end["speed"]})
    passed = all(x["settled"] and not x["sank"] and not x["exploded"] for x in runs)
    return {"name": "drop", "passed": passed, "trials": runs}, alive


def report_flags(usd: Path) -> tuple[bool, bool]:
    """(expected stable at rest, flat base) from scan2sim's report.json next to the USD."""
    rep = usd.parent / "report.json"
    if rep.exists():
        try:
            r = json.loads(rep.read_text())
            return bool(r["physics"]["stable_at_rest"]), bool(r["geometry"].get("flat_base", True))
        except Exception:
            pass
    return True, True


def validate(usd: Path) -> dict:
    t = time.perf_counter()
    try:
        stable, flat = report_flags(usd)
        # flat base: 3 mm. Curved base rests on a hull vertex/edge, where PhysX showed 4-7 mm of point
        # penetration (measured 2026-12-08 on a sphere and a blob), so allow 1 cm there.
        tol = 0.003 if flat else 0.01
        drop, alive = drop_test(usd, sink_tol=tol)
        tests = [alive, rest_test(usd, stable, max_tilt=5.0 if flat else None, sink_tol=tol), drop]
        res = {"usd": str(usd), "passed": all(x["passed"] for x in tests), "tests": tests}
    except Exception as e:
        res = {"usd": str(usd), "passed": False, "error": f"{type(e).__name__}: {e}"}
    res["seconds"] = round(time.perf_counter() - t, 2)
    return res


def main() -> int:
    usds = list(args.usd)
    if args.usd_dir:
        for d in sorted(p for p in args.usd_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            for ext in ("usd", "usda", "usdc"):
                f = d / f"{d.name}.{ext}"
                if f.exists():
                    usds.append(f)
                    break
    if not usds:
        print("no USDs given (use --usd or --usd-dir)")
        return 2

    version = isaac_version()
    results = []
    for u in usds:
        print(f"[isaac-validate] {u.name} ...", flush=True)
        r = validate(u)
        results.append(r)
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[isaac-validate] {status} {u.name} ({r['seconds']}s) {r.get('error', '')}", flush=True)

    out = args.out or ((args.usd_dir or Path(".")) / "isaac_results.json")
    summary = {"isaac_sim_version": version, "passed": sum(r["passed"] for r in results), "total": len(results),
               "results": results}
    out.write_text(json.dumps(summary, indent=2))

    print(f"\nIsaac Sim {version}: {summary['passed']}/{summary['total']} assets passed  ->  {out}")
    print("| Asset | alive | rest | drop |\n|---|---|---|---|")
    for r in results:
        if "error" in r:
            print(f"| {Path(r['usd']).stem} | ERROR: {r['error']} | | |")
            continue
        t = {x["name"]: ("pass" if x["passed"] else "FAIL") for x in r["tests"]}
        print(f"| {Path(r['usd']).stem} | {t['alive']} | {t['rest']} | {t['drop']} |")

    if args.gui and args.hold:
        while app.is_running():
            app.update()
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        app.close()
    sys.exit(code)
