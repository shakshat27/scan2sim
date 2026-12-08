"""Drop a scan2sim USD onto a ground plane in Isaac Sim, let it settle, and save a PNG.

    ~/isaac-sim-standalone-6.0.0-linux-x86_64/python.sh isaac/render_check.py --usd out/mug/mug.usd --png mug.png
"""
import argparse
import math
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--usd", type=Path, required=True)
ap.add_argument("--png", type=Path, required=True)
ap.add_argument("--drop", type=float, default=0.3)
ap.add_argument("--seconds", type=float, default=3.0)
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
g = UsdGeom.Cube.Define(stage, "/World/ground")
g.CreateSizeAttr(1.0)
gx = UsdGeom.Xformable(g)
gx.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
gx.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.1))
UsdPhysics.CollisionAPI.Apply(g.GetPrim())
light = UsdLux.DistantLight.Define(stage, "/World/sun")
light.CreateIntensityAttr(3000)
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(600)

obj = stage.DefinePrim("/World/obj", "Xform")
obj.GetReferences().AddReference(str(a.usd.resolve()))
bb = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(obj).ComputeAlignedRange()
size = bb.GetMax() - bb.GetMin()
r = 0.5 * math.sqrt(sum(s * s for s in size))
x = UsdGeom.Xformable(obj)
x.ClearXformOpOrder()
x.AddTranslateOp().Set(Gf.Vec3d(0, 0, a.drop + r))
x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.9, 0.3, 0.2, 0.1).GetNormalized())

d = max(size) * 3.0 + 0.3
cam = rep.create.camera(position=(d, -d, d * 0.7), look_at=(0, 0, max(size[2], 0.05) * 0.4))
rp = rep.create.render_product(cam, (1024, 768))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])

for _ in range(10):
    app.update()
tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(int(a.seconds * 60)):
    app.update()
tl.pause()
for _ in range(30):  # let the renderer catch up with the final pose
    app.update()
rep.orchestrator.step(rt_subframes=16)
img = ann.get_data()
arr = np.asarray(img)[..., :3]
a.png.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(arr.astype("uint8")).save(a.png)
print("saved", a.png, arr.shape, "mean", float(arr.mean()))
app.close()
