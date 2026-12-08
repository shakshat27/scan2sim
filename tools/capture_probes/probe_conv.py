import json, glob, itertools, numpy as np
from PIL import Image
K = "/home/msi/ros2_ws/scan2sim/capture_amr/images_amr/capture/keyframes"
ids = [f.split('/')[-1][:-4] for f in sorted(glob.glob(K + "/depth/*.png"))]
rng = np.random.default_rng(0)

def ransac_planes(P, n=3, thr=12.0, it=300):
    out, rest = [], P
    for _ in range(n):
        if len(rest) < 500: break
        best = None
        for _ in range(it):
            s = rest[rng.choice(len(rest), 3, replace=False)]
            nrm = np.cross(s[1] - s[0], s[2] - s[0]); L = np.linalg.norm(nrm)
            if L < 1e-6: continue
            nrm /= L; d = np.abs((rest - s[0]) @ nrm)
            inl = d < thr
            if best is None or inl.sum() > best.sum(): best = inl
        out.append(best); rest_idx = ~best
        out[-1] = (rest, best); rest = rest[rest_idx]
    return out

def backproject(dep, fx, hyp):
    h, w = dep.shape
    v, u = np.mgrid[0:h:4, 0:w:4]
    z = dep[::4, ::4].astype(float)
    x = (u - w / 2) * z / fx; y = (v - h / 2) * z / fx
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    perm, sg = hyp
    return P[:, perm] * np.array(sg)

hyps = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
sel = ids[::2]
# segment planes once with a mid fx in raw (u,v,z) coords; plane membership is nearly fx-independent
data = []
for i in sel:
    dep = np.asarray(Image.open(f"{K}/depth/{i}.png")).astype(float)
    g = json.load(open(f"{K}/gravity/{i}.json")); g = np.array([g["x"], g["y"], g["z"]])
    h, w = dep.shape
    v, u = np.mgrid[0:h:4, 0:w:4]
    z = dep[::4, ::4]
    raw = np.stack([u.ravel(), v.ravel(), z.ravel()], -1).astype(float)
    P0 = backproject(dep, 600.0, ((0, 1, 2), (1, 1, 1)))
    planes = []
    for rest, inl in ransac_planes(P0):
        # map inliers back to raw (u,v,z) via nearest match on P0 coordinates
        planes.append(rest[inl])
    data.append((dep, g, planes))

def plane_normal(Q):
    c = Q - Q.mean(0); return np.linalg.svd(c, full_matrices=False)[2][-1]

results = []
for hyp in [((1, 0, 2), (1, 1, 1)), ((1, 0, 2), (1, -1, -1))]:
    for fx in range(640, 1101, 20):
        devs = []
        for dep, g, planes in data:
            best = 90
            for Q in planes:
                # Q is in hypothesis-identity coords at fx=600: rescale x,y to fx then apply hyp
                Qr = Q.copy(); Qr[:, :2] *= 600.0 / fx
                Qh = Qr[:, hyp[0]] * np.array(hyp[1])
                n = plane_normal(Qh)
                ang = np.degrees(np.arccos(min(1, abs(n @ g) / np.linalg.norm(g))))
                best = min(best, ang)
            devs.append(best)
        results.append((float(np.median(devs)), hyp, fx))
results.sort(key=lambda r: r[0])
for r in sorted(results, key=lambda r: (r[1][1], r[2])): print(round(r[0], 2), r[1][1], r[2])
print("worst", results[-1][0])
