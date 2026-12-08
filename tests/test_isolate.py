"""Does auto-isolate find the object on its own? Contaminate clean scans with what phone scans pick up
(crumpled ground sheet, background wall fragment, floating specks) and compare against the clean
object. No coordinates are given to the tool.

    python tests/test_isolate.py [clean_glb ...]      # default: the small synthetic scans
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scan2sim.geometry import load_glb  # noqa: E402


def sheet(size, centre, rng, noise, rise=0.0):
    """Wavy ground sheet in the glTF x-z plane (y up) at height centre[1]."""
    n = 40
    xs = np.linspace(-size / 2, size / 2, n)
    X, Z = np.meshgrid(xs, xs)
    Y = noise * np.sin(X * 25) * np.cos(Z * 19) + rng.normal(0, noise * 0.15, X.shape) + rise * X
    V = np.stack([X + centre[0], Y + centre[1], Z + centre[2]], -1).reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            F += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return trimesh.Trimesh(V, F, process=False)


def dirty_scene(clean_glb: Path, seed: int):
    rng = np.random.default_rng(seed)
    sc = trimesh.load(clean_glb, force="scene", process=False)
    lo, hi = sc.bounds
    diag = float(np.linalg.norm(hi - lo))
    c = (lo + hi) / 2
    base = float(lo[1])
    dirt = []
    # crumpled support sheet slightly above the object's base, 4x its size, with a tilt
    dirt.append(sheet(4 * diag, (c[0], base + 0.004 * diag, c[2]), rng, 0.01 * diag, rise=0.02))
    # background wall fragment behind
    w = sheet(2.5 * diag, (0, 0, 0), rng, 0.01 * diag)
    w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    w.apply_translation((c[0], base + 1.2 * diag, c[2] - 2.0 * diag))
    dirt.append(w)
    # floating specks
    for _ in range(25):
        s = trimesh.creation.icosphere(subdivisions=1, radius=0.02 * diag)
        s.apply_translation(c + rng.uniform(-1.5, 1.5, 3) * diag * np.array([1, 0.6, 1]) + [0, 0.5 * diag, 0])
        if np.linalg.norm((s.centroid - c)[[0, 2]]) > 0.9 * diag:  # keep specks clear of the object
            dirt.append(s)
    for i, d in enumerate(dirt):
        sc.add_geometry(d, node_name=f"dirt_{i}", geom_name=f"dirt_{i}")
    return sc


def main() -> int:
    files = [Path(f) for f in sys.argv[1:]] or [Path("tests/scans") / f"{n}.glb" for n in ("mug", "textured_box", "tippy_cone")]
    out = Path("out_isolate_test")
    out.mkdir(exist_ok=True)
    ok_all = True
    print(f"{'object':16} {'clean dims (m)':24} {'dirty->isolated dims (m)':34} {'faces kept':>10}  result")
    for f in files:
        clean = load_glb(f, isolate=False)
        cd = clean.bounds[1] - clean.bounds[0]
        for seed in (1, 2, 3):
            sc = dirty_scene(f, seed)
            g = out / f"{f.stem}_dirty{seed}.glb"
            sc.export(g)
            raw = load_glb(g, isolate=False)
            iso = load_glb(g)
            idim = iso.bounds[1] - iso.bounds[0]
            rel = np.abs(idim - cd) / np.maximum(cd, 1e-6)
            faces = sum(len(p.mesh.faces) for p in iso.parts)
            clean_faces = sum(len(p.mesh.faces) for p in clean.parts)
            ok = bool((rel < 0.10).all()) and 0.9 <= faces / clean_faces <= 1.1
            ok_all &= ok
            print(f"{f.stem + '#' + str(seed):16} {np.round(cd, 3)!s:24} {np.round(raw.bounds[1] - raw.bounds[0], 2)!s:>16}->{np.round(idim, 3)!s:16} "
                  f"{faces:>5}/{clean_faces:<5}  {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
