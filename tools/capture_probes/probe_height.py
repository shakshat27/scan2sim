import json, glob, sys, numpy as np
from PIL import Image
sys.path.insert(0, "/home/msi/ros2_ws/scan2sim")
K = "/home/msi/ros2_ws/scan2sim/capture_amr/images_amr/capture/keyframes"
FX = 810.0
rng = np.random.default_rng(0)
def cloud(i):
    dep = np.asarray(Image.open(f"{K}/depth/{i}.png")).astype(float)
    h, w = dep.shape
    v, u = np.mgrid[0:h:3, 0:w:3]; z = dep[::3, ::3]
    P = np.stack([(u - w/2) * z / FX, (v - h/2) * z / FX, z], -1).reshape(-1, 3)
    return P[:, [1, 0, 2]]
def hplanes(P, g, thr=10.0, it=400, n=6):
    """horizontal planes (normal within 6 deg of gravity): list of (height_mm along -g, inliers)"""
    out, rest = [], P
    for _ in range(n):
        if len(rest) < 400: break
        best = None
        for _ in range(it):
            s = rest[rng.choice(len(rest), 3, replace=False)]
            nr = np.cross(s[1]-s[0], s[2]-s[0]); L = np.linalg.norm(nr)
            if L < 1e-6: continue
            nr /= L
            if abs(nr @ g) < np.cos(np.radians(6)): continue
            inl = np.abs((rest - s[0]) @ nr) < thr
            if best is None or inl.sum() > best.sum(): best = inl
        if best is None or best.sum() < 300: break
        out.append((float(np.median(-(rest[best] @ g))), int(best.sum())))
        rest = rest[~best]
    return out
ids = [f.split('/')[-1][:-4] for f in sorted(glob.glob(K + "/depth/*.png"))]
diffs = []
for i in ids[::2]:
    gj = json.load(open(f"{K}/gravity/{i}.json")); g = np.array([gj["x"], gj["y"], gj["z"]]); g /= np.linalg.norm(g)
    pl = hplanes(cloud(i), g)
    if len(pl) < 2: continue
    hs = sorted(pl)
    floor = hs[0]
    for hgt, n in hs[1:]:
        diffs.append(hgt - floor[0])
diffs = np.array(diffs)
hist, edges = np.histogram(diffs, bins=np.arange(0, 900, 20))
print("plane height above lowest plane (mm), histogram peaks:")
for k in np.argsort(-hist)[:8]: print(f"  {edges[k]:.0f}-{edges[k+1]:.0f} mm: {hist[k]}")
# GLB side
from scan2sim.geometry import load_glb
from pathlib import Path
a = load_glb(Path("/home/msi/Downloads/7_12_2026.glb"))
m = a.combined()
c = m.triangles_center; nz = m.face_normals[:, 2]; ar = m.area_faces
hor = np.abs(nz) > 0.95
hz, ez = np.histogram(c[hor, 2], bins=np.arange(0, 0.75, 0.01), weights=ar[hor])
print("GLB horizontal-face height peaks (m):")
for k in np.argsort(-hz)[:8]: print(f"  {ez[k]:.2f}-{ez[k+1]:.2f}: area {hz[k]:.4f}")
