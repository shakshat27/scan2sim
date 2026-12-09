"""One build-and-check round in one call: Blender build -> 6-side render -> compare -> deltas vs the last round.

    scan2sim iterate build.py --ref ref_clean.glb -o OUTPUT_DIR/rounds

Writes round N into OUT/rN/ (model.glb, sheet.png, compare.json, round.png) and returns compact JSON. If the
build fails it stops there and returns only the error tail (no render, no compare). `round.png` is ONE small
image: the render sheet with the compare overlay underneath. Look at it once per round.

Stop signal: `gain` compares this round with the previous one (worst-view IoU and model->scan p90). Below
the threshold it reports "no measurable gain". The recipe stops on that, or after round 3, once every side
looks right. It does not wait for the gate, which scan-side defects can keep from ever passing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

IOU_EPS = 0.005   # worst-view IoU change that counts as a gain
P90_EPS = 0.15    # model->scan p90 (% of diagonal) change that counts as a gain


def _next_round(out: Path) -> int:
    ks = [int(m.group(1)) for p in out.glob("r*") if (m := re.fullmatch(r"r(\d+)", p.name)) and p.is_dir()]
    return max(ks, default=0) + 1


def _combined(sheet: Path, overlay: Path, dst: Path, width: int = 1000) -> None:
    a = Image.open(sheet).convert("RGB")
    b = Image.open(overlay).convert("RGB")
    a = a.resize((width, round(a.height * width / a.width)))
    b = b.resize((width, round(b.height * width / b.width)))
    c = Image.new("RGB", (width, a.height + b.height + 4), "white")
    c.paste(a, (0, 0))
    c.paste(b, (0, a.height + 4))
    ImageDraw.Draw(c).text((6, a.height + 8), "overlay: green both, red model only, blue scan only", fill=(0, 0, 0))
    c.save(dst, quality=85)


def iterate(script: Path, ref: Path, out: Path, timeout: int = 900) -> dict:
    from .blender_run import render_sheet, run_build
    from .compare import compare

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = _next_round(out)
    rd = out / f"r{n}"
    rd.mkdir()
    (rd / "build.py").write_text(Path(script).read_text())  # snapshot of the script used this round

    b = run_build(Path(script), rd / "model.glb", timeout=timeout)
    if b["status"] != "success":
        return {"round": n, "status": "build_error", "log_tail": "\n".join(b["log_tail"].splitlines()[-12:])}

    r = render_sheet(rd / "model.glb", rd / "sheet.png")
    c = compare(rd / "model.glb", Path(ref), rd)
    if r["status"] == "success":
        _combined(rd / "sheet.png", rd / "overlay.png", rd / "round.png")

    res = {
        "round": n,
        "status": "success",
        "parts": c["parts"],
        "triangles": c["triangles"],
        "iou_min": c["iou_min"],
        "iou_by_view": {k: v["iou"] for k, v in c["views"].items()},
        "depth_mae": c["depth_mae_mean"],
        "p90_model_to_scan": c["model_to_scan_pct_diag"]["p90"],
        "p90_scan_to_model": c["scan_to_model_pct_diag"]["p90"],
        "size_model_m": c["size_model_m"],
        "size_scan_m": c["size_scan_m"],
        "mirror_warning": c["mirror"]["warning"],
        "gate_passed": c["gate_passed"],
        "image": str((rd / "round.png").resolve()) if r["status"] == "success" else None,
        "glb": str((rd / "model.glb").resolve()),
    }
    try:  # where volume is missing or invented, compact; the full list is volume_diff.json in the round folder
        from .volume_diff import volume_diff

        v = volume_diff(rd / "model.glb", Path(ref), rd)
        res["volume"] = {
            "missing_total_cm2": v["missing_total_cm2"],
            "missing_regions": [{k: x[k] for k in ("area_cm2", "box_script_m", "mean_gap_cm", "nearest_part")}
                                for x in v["missing_regions"][:5]],
            "invented_parts": [{k: x[k] for k in ("part", "mean_gap_cm")} for x in v["invented_parts"][:5]],
            "note": "classify each region as a real feature or scan junk (with a reason) before stopping",
        }
    except Exception as e:
        res["volume"] = {"error": f"{type(e).__name__}: {e}"}
    prev = out / f"r{n - 1}" / "round.json"
    if prev.exists():
        import difflib

        a = (out / f"r{n - 1}" / "build.py").read_text().splitlines()
        b = (rd / "build.py").read_text().splitlines()
        res["script_lines_changed"] = sum(1 for ln in difflib.ndiff(a, b) if ln[:2] in ("+ ", "- "))
        p = json.loads(prev.read_text())
        d_iou = round(res["iou_min"] - p["iou_min"], 4)
        d_p90 = round(p["p90_model_to_scan"] - res["p90_model_to_scan"], 3)  # positive = better
        if res["script_lines_changed"] < 3:  # a round that changed nothing says nothing about gain
            verdict = "no change: the script was not edited, so this is NOT a gain verdict. Do not stop on it."
        else:
            verdict = "gain" if (d_iou > IOU_EPS or d_p90 > P90_EPS) else "no measurable gain"
        res["gain"] = {"d_iou_min": d_iou, "d_p90_model_to_scan": d_p90, "verdict": verdict}
    else:
        res["gain"] = None
    (rd / "round.json").write_text(json.dumps(res, indent=1))
    return res
