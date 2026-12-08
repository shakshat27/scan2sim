import json, sys, numpy as np, trimesh
from PIL import Image
from scipy.spatial import cKDTree
sys.path.insert(0, "/home/msi/ros2_ws/scan2sim")
from pathlib import Path
from scan2sim.geometry import load_glb
K = "/home/msi/ros2_ws/scan2sim/capture_amr/images_amr/capture/keyframes"
FX = float(sys.argv[1]) if len(sys.argv) > 1 else 810.0
a = load_glb(Path("/home/msi/Downloads/7_12_2026.glb")); m = a.combined()
G = trimesh.sample.sample_surface(m, 60000, seed=0)[0]
tree = cKDTree(G)
def cloud(i, fx):
    dep = np.asarray(Image.open(f"{K}/depth/{i}.png")).astype(float) / 1000.0
    h, w = dep.shape
    v, u = np.mgrid[0:h:4, 0:w:4]; z = dep[::4, ::4]
    P = np.stack([(u - w/2) * z / fx, (v - h/2) * z / fx, z], -1).reshape(-1, 3)[:, [1, 0, 2]]
    P = P[P[:, 2] < 2.5]
    gj = json.load(open(f"{K}/gravity/{i}.json")); g = np.array([gj["x"], gj["y"], gj["z"]]); g /= np.linalg.norm(g)
    # rotate so that gravity -> -Z
    zc = -g; xc = np.cross([0, 0, 1.0], zc) if abs(zc[2]) < 0.9 else np.array([1.0, 0, 0])
    xc -= zc * (xc @ zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    return P @ R.T
def fit(P):
    best = None
    for yaw in np.radians(np.arange(0, 360, 20)):
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Q0 = P @ Rz.T
        Q0 = Q0 - np.median(Q0, 0) + np.median(G, 0)
        sc, R, t = 1.0, np.eye(3), np.zeros(3)
        for it in range(60):
            Q = sc * Q0 @ R.T + t
            d, idx = tree.query(Q)
            keep = d < np.percentile(d, 70)
            A, B = Q0[keep], G[idx[keep]]
            ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb
            U, S_, Vt = np.linalg.svd(B0.T @ A0)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            R = U @ D @ Vt
            sc = np.trace(np.diag(S_) @ D) / (A0 ** 2).sum()
            t = mb - sc * R @ ma
        d = tree.query(sc * Q0 @ R.T + t)[0]
        res = float(np.median(d))
        if best is None or res < best[0]: best = (res, sc, np.degrees(yaw))
    return best
ids = ["1796648702247648", "1796648801255735", "1796648822261368", "1796648900267143", "1796648753239479", "1796648858263112"]
out = []
for i in ids:
    r = fit(cloud(i, FX)); out.append(r[1])
    print(i, "median residual %.4f m" % r[0], "GLB units per metre: %.4f" % r[1])
print("fx", FX, "scale median %.4f spread %.4f" % (np.median(out), np.std(out)))
