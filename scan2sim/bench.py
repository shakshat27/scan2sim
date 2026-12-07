"""Benchmark table: scan2sim numbers measured here, agent-only column left for tomorrow's timing."""

from __future__ import annotations

import json
import platform
import statistics
from datetime import datetime
from pathlib import Path


def write_benchmark(reports: list[dict], out_dir: Path, second_run: list[dict] | None = None) -> Path:
    out_dir = Path(out_dir)
    ok = [r for r in reports if "error" not in r]
    second = {r["name"]: r.get("geometry_hash") for r in (second_run or []) if "error" not in r}

    lines = [
        "# scan2sim benchmark",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} on {platform.node()} ({platform.system()}, Python {platform.python_version()}).",
        "",
        "## Per asset",
        "",
        "| Asset | Source tris | Hulls | Mass (kg) | Stable upright | MuJoCo checks | Isaac checks | Convert time | Deterministic | Agent-only time |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        if "error" in r:
            lines.append(f"| {r['name']} | | | | | ERROR: {r['error']} | | | | |")
            continue
        g, p = r["geometry"], r["physics"]
        val = r.get("validation") or {}
        mj = "pass" if val.get("passed") else ("fail" if val else "not run")
        det = ""
        if second_run is not None:
            det = "yes" if second.get(r["name"]) == r["geometry_hash"] else "NO"
        lines.append(
            f"| {r['name']} | {g['source_faces']:,} | {g['num_hulls']} | {p['mass']:.3f} | "
            f"{'yes' if p['stable_at_rest'] else 'no'} | {mj} | _run tomorrow_ | {r['timings_s']['total_convert']:.1f}s | {det} | _time tomorrow_ |"
        )

    if ok:
        times = [r["timings_s"]["total_convert"] for r in ok]
        passed = sum(1 for r in ok if (r.get("validation") or {}).get("passed"))
        lines += [
            "",
            "## Summary",
            "",
            "| | Agent-only (current workflow) | scan2sim |",
            "|---|---|---|",
            f"| Median time per asset | _time tomorrow_ | {statistics.median(times):.1f}s |",
            f"| Slowest asset | _time tomorrow_ | {max(times):.1f}s ({max(ok, key=lambda r: r['timings_s']['total_convert'])['name']}) |",
            f"| Same output on repeat runs | _check tomorrow_ | "
            + (f"{sum(1 for r in ok if second.get(r['name']) == r['geometry_hash'])}/{len(ok)}" if second_run is not None else "not run (use --determinism)")
            + " |",
            f"| Pass rate, MuJoCo rest/drop checks | _run tomorrow_ | {passed}/{len(ok)} |",
            "| Pass rate, Isaac Sim (PhysX) checks | _run tomorrow_ | _run tomorrow_ |",
        ]
    lines += ["", "Numbers marked _tomorrow_ have not been measured yet."]
    path = out_dir / "BENCHMARK.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "bench_reports.json").write_text(json.dumps(reports, indent=2, default=str))
    return path
