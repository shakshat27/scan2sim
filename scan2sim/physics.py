"""Mass, centre of mass, friction and a static resting-stability check."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, Delaunay

# density kg/m^3, static friction, dynamic friction, restitution.
# Values are typical textbook figures; friction is against a generic hard surface.
MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "plastic": (1050.0, 0.45, 0.35, 0.35),
    "wood": (700.0, 0.50, 0.40, 0.30),
    "steel": (7850.0, 0.60, 0.45, 0.20),
    "aluminum": (2700.0, 0.55, 0.45, 0.20),
    "ceramic": (2400.0, 0.60, 0.50, 0.10),
    "glass": (2500.0, 0.55, 0.45, 0.10),
    "rubber": (1100.0, 1.00, 0.90, 0.70),
    "cardboard": (250.0, 0.50, 0.40, 0.10),
    "fabric": (300.0, 0.70, 0.60, 0.05),
    "foam": (60.0, 0.80, 0.70, 0.20),
    "concrete": (2400.0, 0.70, 0.60, 0.10),
}
# Materials whose real objects are usually hollow shells: solid-volume mass is an over-estimate.
HOLLOW_PRONE = {"cardboard", "ceramic", "glass", "plastic", "aluminum"}


@dataclass
class PhysicsProps:
    material: str
    density: float
    mass: float
    mass_source: str  # "user" | "density*watertight_volume" | "density*hull_volume"
    volume: float
    center_of_mass: list[float]
    static_friction: float
    dynamic_friction: float
    restitution: float
    stable_at_rest: bool
    stability_margin_m: float
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def estimate(
    proxy: trimesh.Trimesh,
    hulls: list[trimesh.Trimesh],
    material: str = "plastic",
    mass: float | None = None,
) -> PhysicsProps:
    material = material.lower()
    if material not in MATERIALS:
        raise ValueError(f"unknown material '{material}'. Known: {', '.join(sorted(MATERIALS))}")
    density, mu_s, mu_d, rest = MATERIALS[material]
    warnings: list[str] = []

    hull_vol = float(sum(h.volume for h in hulls))
    # Only trust the proxy's own volume/COM if it is a sane closed surface: repaired scans can be
    # "watertight" with flipped patches, giving nonsense volume and an off-centre COM.
    trusted = False
    if proxy.is_watertight and proxy.is_winding_consistent and proxy.volume > 0:
        hv = float(proxy.convex_hull.volume)
        trusted = proxy.volume <= hv * 1.001 and proxy.volume >= 0.02 * hv
    if trusted:
        volume, source = float(proxy.volume), "density*watertight_volume"
        com = np.asarray(proxy.center_mass)
    else:
        volume, source = hull_vol, "density*hull_volume"
        com = _hull_com(hulls)
        warnings.append("scan surface is not a clean closed mesh; volume and centre of mass come from the "
                        "convex pieces (slight over-estimate)")

    if mass is not None:
        final_mass, source = float(mass), "user"
    else:
        final_mass = density * volume
        if material in HOLLOW_PRONE:
            warnings.append(
                f"'{material}' objects are often hollow; solid-volume mass {final_mass:.3f} kg may be too "
                f"high. Pass --mass if you know the real weight."
            )

    stable, margin = resting_stability([proxy], com)  # dense proxy surface, not sparse hull vertices
    if not stable:
        warnings.append("centre of mass is outside the support footprint: object will tip over when placed upright")

    return PhysicsProps(
        material=material,
        density=density,
        mass=round(final_mass, 6),
        mass_source=source,
        volume=round(volume, 9),
        center_of_mass=[round(float(x), 6) for x in com],
        static_friction=mu_s,
        dynamic_friction=mu_d,
        restitution=rest,
        stable_at_rest=stable,
        stability_margin_m=round(margin, 5),
        warnings=warnings,
    )


def _hull_com(hulls: list[trimesh.Trimesh]) -> np.ndarray:
    vols = np.array([h.volume for h in hulls])
    coms = np.array([h.center_mass for h in hulls])
    return (coms * vols[:, None]).sum(axis=0) / vols.sum()


def resting_stability(hulls: list[trimesh.Trimesh], com: np.ndarray, contact_tol: float | None = None) -> tuple[bool, float]:
    """Does the COM project inside the footprint of the points touching the ground (z ~ 0)?

    Returns (stable, signed margin in metres: distance from COM projection to the footprint edge,
    negative when outside).
    """
    pts = np.vstack([h.vertices for h in hulls])
    height = float(pts[:, 2].max() - pts[:, 2].min())
    tol = contact_tol if contact_tol is not None else max(0.002, 0.01 * height)
    base = pts[pts[:, 2] <= pts[:, 2].min() + tol][:, :2]
    p = np.asarray(com[:2])
    # Curved or pointed bottoms touch the ground in a tiny patch, which a footprint polygon cannot judge.
    # Use rocking stability instead: estimate the bottom's radius of curvature R from how fast the
    # surface rises around the lowest point (R ~ a^2 / 2d); stable iff the COM is over the lowest point
    # and below the centre of curvature (com height < R). A ball-ish blob passes, a cone on its tip fails.
    span = float(np.ptp(base, axis=0).max()) if len(base) else 0.0
    if len(base) < 3 or span < 0.05 * max(height, 1e-6):
        zmin = pts[:, 2].min()
        lowest = pts[pts[:, 2].argmin(), :2]
        depth = max(0.03 * height, 0.002)
        patch = pts[pts[:, 2] <= zmin + depth][:, :2]
        a = float(np.linalg.norm(patch - lowest, axis=1).max()) if len(patch) else 0.0
        r_curv = a * a / (2 * depth)
        com_h = float(com[2] - zmin)
        off = float(np.linalg.norm(lowest - p))
        tol = max(0.003, 0.03 * height)
        ok = off < tol and com_h < r_curv
        return ok, float(min(tol - off, r_curv - com_h))
    try:
        hull = ConvexHull(base)
    except Exception:  # collinear contact points: a knife edge
        return False, 0.0
    poly = base[hull.vertices]
    inside = Delaunay(poly).find_simplex(p) >= 0
    # distance to the nearest edge
    d = min(_seg_dist(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))
    return bool(inside), float(d if inside else -d)


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))
