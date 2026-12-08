"""Ingest a phone capture folder (photos + depth + camera files + optional GLB) into a
manifest an agent can work from.

    scan2sim capture DIR -o OUT

Writes OUT/frames/<id>.jpg (decoded photos), OUT/references/<id>.jpg, OUT/contact_sheet.jpg
(numbered thumbnails) and OUT/capture.json (per-frame manifest + camera intrinsics).

Generic by design: files are found by stem, not by fixed paths. Photos may be HEIF/JPG/PNG;
depth maps are 16-bit PNG (nominally millimetres); camera JSON is optional.

Depth is NOT trusted as metric. Dense, hole-free phone depth (photo/dual-camera depth) is often
relative and compresses with distance; use it for edges and shape only, never for scale. The
GLB's own units stay the scale reference unless a known real dimension is supplied.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ExifTags

IMG_EXT = {".heif", ".heic", ".jpg", ".jpeg", ".png"}
_DIAG_35MM = math.hypot(36.0, 24.0)


def _open(p: Path) -> Image.Image:
    if p.suffix.lower() in (".heif", ".heic"):
        import pillow_heif

        pillow_heif.register_heif_opener()
    return Image.open(p)


def _find(root: Path) -> dict:
    """Locate image/depth/camera folders and reference photos by layout."""
    dirs = {"images": None, "depth": None, "cameras": None, "references": None}
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        n = d.name.lower()
        for key, names in (("images", ("images", "rgb", "color")), ("depth", ("depth",)),
                           ("cameras", ("cameras", "camera", "poses")), ("references", ("references", "reference"))):
            if n in names and dirs[key] is None:
                dirs[key] = d
    glbs = sorted(root.rglob("*.glb"))
    dirs["glb"] = glbs[0] if glbs else None
    if dirs["images"] is None:
        raise FileNotFoundError(f"no images/ folder under {root}")
    return dirs


def _exif_intrinsics(img: Image.Image) -> dict:
    """fx in photo pixels from EXIF 35 mm-equivalent focal length.

    The 35 mm equivalent refers to the sensor's full frame (ExifImageWidth x Height). If the
    stored photo is smaller with the same aspect, it is either a downscale (fx scales) or a
    centre crop at native pitch (fx unchanged); `crop_ratio` from the camera file decides.
    """
    ex = img.getexif()
    sub = ex.get_ifd(0x8769)
    tags = {ExifTags.TAGS.get(k, k): v for k, v in list(ex.items()) + list(sub.items())}
    f35 = tags.get("FocalLengthIn35mmFilm")
    fw, fh = tags.get("ExifImageWidth"), tags.get("ExifImageHeight")
    out = {"make": tags.get("Make"), "model": tags.get("Model"), "lens": tags.get("LensModel"),
           "focal_mm": float(tags["FocalLength"]) if tags.get("FocalLength") else None,
           "focal_35mm": f35, "full_frame_px": [fw, fh] if fw and fh else None}
    if f35 and fw and fh:
        out["fx_full_frame_px"] = float(f35) / _DIAG_35MM * math.hypot(fw, fh)
    return out


def _thumb(img: Image.Image, w: int) -> Image.Image:
    h = round(img.height * w / img.width)
    return img.convert("RGB").resize((w, h), Image.BILINEAR)


def ingest_capture(root: Path, out: Path, glb: Path | None = None, jpg_quality: int = 90, thumb_w: int = 120) -> dict:
    root, out = Path(root), Path(out)
    dirs = _find(root)
    if glb is not None:  # scan exported separately from the capture
        if not Path(glb).is_file():
            raise FileNotFoundError(glb)
        dirs["glb"] = Path(glb).resolve()
    (out / "frames").mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in dirs["images"].iterdir() if p.suffix.lower() in IMG_EXT)
    refs = {p.stem: p for p in sorted(dirs["references"].iterdir())
            if p.suffix.lower() in IMG_EXT} if dirs["references"] else {}

    frames, thumbs, intr = [], [], None
    for k, p in enumerate(imgs):
        img = _open(p)
        rgb = img.convert("RGB")
        if intr is None:
            intr = _exif_intrinsics(img)
            intr["photo_px"] = [rgb.width, rgb.height]
        rgb.save(out / "frames" / f"{p.stem}.jpg", quality=jpg_quality)
        fr = {"index": k, "id": p.stem, "photo": f"frames/{p.stem}.jpg", "photo_px": [rgb.width, rgb.height],
              "reference": p.stem in refs}

        cam = dirs["cameras"] / f"{p.stem}.json" if dirs["cameras"] else None
        if cam and cam.exists():
            c = json.loads(cam.read_text())
            if "blur_score" in c:
                fr["blur_score"] = round(float(c["blur_score"]), 1)
            if all(f"t_{i}{j}" in c for i in range(3) for j in range(3)):
                fr["rotation"] = [[c[f"t_{i}{j}"] for j in range(3)] for i in range(3)]
            fr["_cam_fx_field"] = c.get("fx")

        dp = dirs["depth"] / f"{p.stem}.png" if dirs["depth"] else None
        if dp and dp.exists():
            d = np.asarray(Image.open(dp))
            v = d[d > 0]
            fr["depth"] = f"{dp.relative_to(root)}"
            fr["depth_px"] = [int(d.shape[1]), int(d.shape[0])]
            fr["depth_mm"] = {"min": int(v.min()), "median": int(np.median(v)), "max": int(v.max())} if v.size else None
            fr["depth_valid"] = round(float(v.size) / d.size, 3)
            fr["_dense"] = bool(v.size == d.size)
        frames.append(fr)
        thumbs.append((k, _thumb(rgb, thumb_w), fr))

    # reference photos (copied as JPG)
    if refs:
        (out / "references").mkdir(exist_ok=True)
        for s, p in refs.items():
            _open(p).convert("RGB").save(out / "references" / f"{s}.jpg", quality=jpg_quality)

    # depth -> photo alignment: same aspect, depth stored in sensor (landscape) orientation
    align = None
    f0 = next((f for f in frames if "depth_px" in f), None)
    if f0:
        pw, ph = f0["photo_px"]
        dw, dh = f0["depth_px"]
        rotate = (pw < ph) != (dw < dh)
        rw, rh = (dh, dw) if rotate else (dw, dh)
        align = {"rotate_depth": "90cw" if rotate else "none", "scale_photo_over_depth": round(pw / rw, 4),
                 "aspect_match": abs(pw / ph - rw / rh) < 1e-3,
                 "note": "rotation direction verified by edge overlay on the AMR capture; re-check on new devices"}

    if align is not None:
        dense = all(f.pop("_dense", False) for f in frames if "depth_px" in f)
        align["depth_metric"] = "untrusted"
        align["depth_note"] = ("dense hole-free depth (likely photo/dual-camera, relative): edges/shape only, not scale"
                               if dense else "sparse depth (possibly LiDAR): verify against a known dimension before using for scale")
    for f in frames:
        f.pop("_dense", None)

    # intrinsics
    crop = None
    vals = {f.pop("_cam_fx_field", None) for f in frames} - {None}
    if intr and intr.get("full_frame_px") and len(vals) == 1:
        v = abs(next(iter(vals)))
        fw = max(intr["full_frame_px"])
        if abs(v - max(intr["photo_px"]) / fw) < 1e-3:
            crop = v  # camera file stores photo/full-frame ratio
    if intr and "fx_full_frame_px" in intr:
        ffx = intr["fx_full_frame_px"]
        if crop is not None:
            intr["photo_is"] = f"centre crop ({crop:.4f} of full frame) at native pixel pitch"
            intr["fx_photo_px"] = round(ffx, 1)
        else:
            intr["photo_is"] = "downscaled full frame (assumed; no crop ratio found)"
            intr["fx_photo_px"] = round(ffx * max(intr["photo_px"]) / max(intr["full_frame_px"]), 1)
        intr["fx_full_frame_px"] = round(ffx, 1)
        if align:
            intr["fx_depth_px"] = round(intr["fx_photo_px"] / align["scale_photo_over_depth"], 1)
        intr["principal_point"] = "image centre (assumed)"
        intr["uncertainty"] = "~2% (35 mm-equivalent rounding)"

    # contact sheet: numbered thumbnails, R = reference photo, b = blur score
    from PIL import ImageDraw

    cols = 10
    th = thumbs[0][1].height if thumbs else 0
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, rows * th), "white")
    dr = ImageDraw.Draw(sheet)
    for k, t, fr in thumbs:
        x, y = (k % cols) * thumb_w, (k // cols) * th
        sheet.paste(t, (x, y))
        label = f"{k}{' R' if fr['reference'] else ''}"
        if "blur_score" in fr:
            label += f" b{fr['blur_score']:.0f}"
        dr.rectangle([x, y, x + 7 * len(label) + 4, y + 12], fill="black")
        dr.text((x + 2, y), label, fill="yellow" if fr["reference"] else "white")
    sheet.save(out / "contact_sheet.jpg", quality=80)

    man = {"source": str(root), "glb": str(dirs["glb"]) if dirs["glb"] else None, "n_frames": len(frames),
           "n_references": len(refs), "intrinsics": intr, "depth_alignment": align,
           "contact_sheet": "contact_sheet.jpg", "frames": frames}
    (out / "capture.json").write_text(json.dumps(man, indent=1))
    return {k: v for k, v in man.items() if k != "frames"}
