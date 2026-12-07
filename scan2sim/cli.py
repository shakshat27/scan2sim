"""scan2sim command line.

    scan2sim make  scan.glb  -o out/ --material ceramic [--mass 0.35]
    scan2sim batch scans/    -o out/
    scan2sim bench scans/    -o out/ [--determinism]     # writes out/BENCHMARK.md
    scan2sim validate out/mug/mug.usd
    scan2sim materials
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-o", "--out", type=Path, default=Path("out"))
    p.add_argument("--material", default="plastic")
    p.add_argument("--mass", type=float, default=None, help="known mass in kg (overrides density estimate)")
    p.add_argument("--scale", type=float, default=1.0, help="multiply geometry (e.g. 0.01 for cm scans)")
    p.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the input (glTF is y)")
    p.add_argument("--quality", choices=["fast", "balanced", "fine"], default="balanced")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--usda", action="store_true", help="write human-readable .usda")


def _kwargs(a) -> dict:
    return dict(material=a.material, mass=a.mass, scale=a.scale, up=a.up, quality=a.quality,
                seed=a.seed, validate=not a.no_validate, usda=a.usda)


def _summary_line(r: dict) -> str:
    if "error" in r:
        return f"FAIL  {r['name']}: {r['error']}"
    v = r.get("validation", {})
    ok = "PASS" if v.get("passed") else ("----" if not v else "FAIL")
    g, p = r["geometry"], r["physics"]
    return (f"{ok}  {r['name']:<24} {r['timings_s']['total_convert']:6.1f}s  hulls={g['num_hulls']:<3} "
            f"mass={p['mass']:.3f}kg  stable={p['stable_at_rest']}  -> {r['usd']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scan2sim", description="GLB scan -> sim-ready USD")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="convert one GLB")
    m.add_argument("glb", type=Path)
    _common(m)
    b = sub.add_parser("batch", help="convert every GLB in a folder")
    b.add_argument("folder", type=Path)
    _common(b)
    be = sub.add_parser("bench", help="batch + benchmark table (BENCHMARK.md)")
    be.add_argument("folder", type=Path)
    be.add_argument("--determinism", action="store_true", help="convert everything twice and compare hashes")
    _common(be)
    v = sub.add_parser("validate", help="MuJoCo physics checks on a written USD")
    v.add_argument("usd", type=Path)
    sub.add_parser("materials", help="list known materials")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    from . import pipeline

    if a.cmd == "materials":
        from .physics import MATERIALS

        for k, (d, ms, md, r) in sorted(MATERIALS.items()):
            print(f"{k:<10} density={d:>6.0f} kg/m3  mu_s={ms:.2f} mu_d={md:.2f} e={r:.2f}")
        return 0
    if a.cmd == "validate":
        from .validate_mujoco import validate

        res = validate(a.usd)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if a.cmd == "make":
        r = pipeline.make_sim_ready(a.glb, a.out, **_kwargs(a))
        print(_summary_line(r))
        for w in r["warnings"]:
            print(f"  warning: {w}")
        return 0 if r.get("validation", {}).get("passed", True) else 1
    if a.cmd in ("batch", "bench"):
        reports = pipeline.batch(a.folder, a.out, **_kwargs(a))
        for r in reports:
            print(_summary_line(r))
        if a.cmd == "bench":
            from .bench import write_benchmark

            second = pipeline.batch(a.folder, a.out / "_determinism_run", **_kwargs(a)) if a.determinism else None
            path = write_benchmark(reports, a.out, second)
            print(f"\nbenchmark written to {path}")
        return 0 if all("error" not in r for r in reports) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
