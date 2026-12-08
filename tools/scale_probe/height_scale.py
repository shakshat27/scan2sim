"""Scale probe: deck-top height above floor, measured identically in the GLB and in metric depth frames."""
import json, sys, numpy as np, trimesh
from PIL import Image
rng = np.random.default_rng(0)
CAP, GLB, FX = sys.argv[1], sys.argv[2], float(sys.argv[3])

def fit_plane(P):
    c = P.mean(0); n = np.linalg.svd(P - c, full_matrices=False)[2][-1]; return c, n

def ransac(P, thr, it=300):
    best = None
    for _ in range(it):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1]-s[0], s[2]-s[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        inl = np.abs((P - s[0]) @ (n/L)) < thr
        if best is None or inl.sum() > best.sum(): best = inl
    return best

def heights(P, N, W, floor_mask):
    c, n = fit_plane(P[floor_mask])
    h = (P - c) @ n
    if np.median(h[~floor_mask]) < 0: n, h = -n, -h
    hor = np.abs(N @ n) > 0.95
    return h, hor

def top_peak(h, hor, W, lo, hi, bw):
    sel = hor & (h > lo) & (h < hi)
    bins = np.arange(lo, hi + bw, bw)
    hist, e = np.histogram(h[sel], bins=bins, weights=W[sel])
    k = np.argmax(hist)
    # refine: weighted mean within +-1 bin
    m = sel & (h > e[max(k-1,0)]) & (h < e[min(k+2,len(e)-1)])
    return float(np.average(h[m], weights=W[m])), float(hist[k] / max(hist.sum(), 1e-9))

# --- GLB (scan units)
m = trimesh.load(GLB, force="mesh")
C, N, A = m.triangles_center, m.face_normals, m.area_faces
low = (np.abs(N[:, 1]) > 0.95) & (C[:, 1] < 0.3)
fm = np.zeros(len(C), bool); idx = np.where(low)[0]; fm[idx[ransac(C[low], 0.01)]] = True
h, hor = heights(C, N, A, fm)
g_top, g_frac = top_peak(h, hor, A, 0.25, 0.8, 0.005)
print(f"GLB deck-top above floor: {g_top:.4f} units (peak share {g_frac:.2f})")

# --- depth frames (metric)
man = json.load(open(f"{CAP}/capture.json"))
src = man["source"]; out = []
for f in man["frames"]:
    d = np.rot90(np.asarray(Image.open(f"{src}/{f['depth']}")).astype(float) / 1000.0, -1)
    H, Wd = d.shape; y, x = np.mgrid[0:H, 0:Wd]
    P = np.stack([(x-(Wd-1)/2)*d/FX, (y-(H-1)/2)*d/FX, d], -1)
    dx = P[2:, 1:-1] - P[:-2, 1:-1]; dy = P[1:-1, 2:] - P[1:-1, :-2]
    Nn = np.cross(dx, dy); L = np.linalg.norm(Nn, axis=-1, keepdims=True); Nn = Nn / np.maximum(L, 1e-12)
    P = P[1:-1, 1:-1].reshape(-1, 3)[::3]; Nn = Nn.reshape(-1, 3)[::3]
    z = P[:, 2]; ok = (z > 0.2) & (z < 3.0); P, Nn = P[ok], Nn[ok]
    Wt = z[ok]**2  # pixel footprint ~ z^2
    # floor = plane (among RANSAC candidates) with nearly all points on one side
    s = rng.choice(len(P), min(len(P), 20000), replace=False); Q = P[s]
    best = None; rest = np.ones(len(Q), bool)
    for _ in range(5):
        if rest.sum() < 500: break
        ii = np.where(rest)[0]; inl = ransac(Q[ii], 0.03)
        c, n = fit_plane(Q[ii][inl]); sd = (Q - c) @ n
        cam = np.sign(-c @ n)  # camera is at the origin; the floor has (nearly) everything on the camera side
        other = (sd * cam < -0.03).mean()
        if inl.sum() > 0.08 * len(Q) and (best is None or other < best[0]): best = (other, c, n)
        rest[ii[inl]] = False
    if best is None or best[0] > 0.03: continue
    _, c, n = best
    fm = np.abs((P - c) @ n) < 0.03
    if -c @ n < 0: n = -n
    hh = (P - c) @ n
    hr = np.abs(Nn @ n) > 0.95
    near = P[:, 2] < 2.0; hh, hr, Wt = hh[near], hr[near], Wt[near]
    try:
        t, fr = top_peak(hh, hr, Wt, 0.25, 0.8, 0.005)
    except Exception:
        continue
    out.append((f["index"], t, fr, fm.mean()))
a = np.array([o[1] for o in out]); q = np.array([o[2] for o in out])
good = q > 0.15
print(f"depth frames used {good.sum()}/{len(out)}")
print("metric deck-top heights (m): median %.4f  IQR %.4f-%.4f" % (np.median(a[good]), *np.percentile(a[good], [25, 75])))
s = g_top / a[good]
print("GLB units per metre: median %.4f  IQR %.4f-%.4f" % (np.median(s), *np.percentile(s, [25, 75])))
for o in out: print("  frame %2d top %.4f share %.2f floorfrac %.2f" % o)
