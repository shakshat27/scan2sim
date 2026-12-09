"""Replica benchmark: score finished builds against FIXED reference crops so runs are comparable.

    python -m scan2sim.replica_bench -o OUT --run LABEL:OBJECT:MODEL.glb[:ROUNDS_DIR] ... --ref OBJECT=ref_clean.glb ...

A run's own crop choice is a source of noise; here every model for an object is scored against one canonical
reference. Per run it records the compare numbers, missing-volume total, invented parts, part and triangle
counts, and (when ROUNDS_DIR is given) the number of rounds. Writes results.json and results.md in OUT.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def score(model: Path, ref: Path, out: Path, up: str = "y") -> dict:
    from .compare import compare
    from .volume_diff import volume_diff

    out.mkdir(parents=True, exist_ok=True)
    c = compare(model, ref, out, up=up)
    v = volume_diff(model, ref, out, up=up)
    return {
        "iou_min": c["iou_min"],
        "iou_mean": round(sum(x["iou"] for x in c["views"].values()) / len(c["views"]), 4),
        "depth_mae": c["depth_mae_mean"],
        "p90_model_to_scan": c["model_to_scan_pct_diag"]["p90"],
        "p90_scan_to_model": c["scan_to_model_pct_diag"]["p90"],
        "parts": c["parts"],
        "triangles": c["triangles"],
        "missing_cm2": v["missing_total_cm2"],
        "missing_regions": len(v["missing_regions"]),
        "invented_parts": len(v["invented_parts"]),
        "size_model_m": c["size_model_m"],
        "size_scan_m": c["size_scan_m"],
        "gate_passed": c["gate_passed"],
    }


def _rounds(rounds_dir: Path | None) -> int | None:
    if not rounds_dir or not rounds_dir.is_dir():
        return None
    return sum(1 for p in rounds_dir.glob("r*") if (p / "model.glb").exists())


def run_benchmark(runs: list[tuple], refs: dict[str, Path], out: Path) -> dict:
    out = Path(out)
    rows = []
    for label, obj, model, rd, *rest in runs:
        up = rest[0] if rest else "y"
        row = {"label": label, "object": obj, "model": str(model), "rounds": _rounds(rd)}
        try:
            row.update(score(model, refs[obj], out / f"{obj}__{label}", up))
        except Exception as e:  # keep scoring the others
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    res = {"generated": datetime.now().isoformat(timespec="seconds"),
           "refs": {k: str(v) for k, v in refs.items()}, "rows": rows}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    L = ["# Replica benchmark", "", f"Generated {res['generated']}. References are fixed crops; lower missing/p90 is better.", ""]
    for obj in refs:
        L += [f"## {obj}", "",
              "| Run | IoU min | IoU mean | Depth MAE | p90 model→scan % | p90 scan→model % | Missing cm² | Regions | Invented | Parts | Tris | Rounds |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["object"] == obj):
            if "error" in r:
                L.append(f"| {r['label']} | ERROR {r['error']} |" + " |" * 10)
                continue
            L.append(f"| {r['label']} | {r['iou_min']} | {r['iou_mean']} | {r['depth_mae']} | {r['p90_model_to_scan']} | "
                     f"{r['p90_scan_to_model']} | {r['missing_cm2']:.0f} | {r['missing_regions']} | {r['invented_parts']} | "
                     f"{r['parts']} | {r['triangles']:,} | {r['rounds'] if r['rounds'] is not None else ''} |")
        L.append("")
    (out / "results.md").write_text("\n".join(L))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--ref", action="append", required=True, help="OBJECT=ref_clean.glb")
    ap.add_argument("--run", action="append", required=True, help="LABEL:OBJECT:model.glb[:rounds_dir[:up]]")
    a = ap.parse_args()
    refs = {k: Path(v) for k, v in (s.split("=", 1) for s in a.ref)}
    runs = []
    for s in a.run:
        p = s.split(":")
        runs.append((p[0], p[1], Path(p[2]), Path(p[3]) if len(p) > 3 and p[3] else None, p[4] if len(p) > 4 else "y"))
    res = run_benchmark(runs, refs, Path(a.out))
    print((Path(a.out) / "results.md").read_text())


if __name__ == "__main__":
    main()
