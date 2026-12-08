# Replica recipe: scan (+ photos) -> high-fidelity multi-part USD

For any object. The agent makes every judgment by looking; the tools are deterministic.
MCP tool names are given first, with the CLI equivalent in brackets.

## Goal

An exact, high-fidelity replica of the real item: separate named parts with a clean finish. That means true
round cylinders with enough segments, bevelled edges, smooth shading and plausible PBR materials. It does not
mean the noisy scan mesh, and it does not mean low-poly blocks. Fidelity comes from part count and finish, not
from triangle count. A good model has tens of parts for a simple object and around a hundred for a machine,
at roughly 5k to 40k triangles. No physics.

## Frame contract

Everything is in metres, Z-up, centred on x/y, with z=0 at the lowest point. That is the frame of
`ref_clean.glb`. Imported into Blender, the reference lands in exactly the frame the build must use. Never
mirror or rotate at export: `compare_to_scan` checks handedness.

## Scale

The GLB's own units are the scale reference. Capture depth maps are untrusted for scale; use them for edges
and shape only. If the operator gives one real dimension, multiply by `real / measured` and pass that as
`scale` to `clean_scan`.

## Steps

1. **Look at the inputs.**
   - `ingest_capture(folder, out_dir, glb_path?)` [`scan2sim capture`] returns a contact sheet of every
     frame. Identify the object, its parts, materials, colours, labels, and which sides the photos cover.
   - `view_frame(capture_dir, index, box)` zooms into details such as text, buttons, fasteners, seams and
     straps.
   - Without a capture, use only the scan.
2. **Isolate it.**
   - `inspect_scan(glb)` [`scan2sim inspect`] gives annotated views and clusters. Decide what is the object
     and what is table, floor or background.
   - Choose a crop box and preview it with `inspect_scan(glb, crop=...)`. Check that no side of the object
     is clipped, the back included.
3. **Reference.**
   - `clean_scan(glb, out_dir, crop)` [`scan2sim clean`] produces `ref_clean.glb` and its size.
4. **Measure once.** Do all measuring before the first build and write it to `OUTPUT_DIR/measurements.md`:
   each value, its source (reference slice, photo frame and ratio) and its confidence. Later rounds read that
   file instead of re-measuring.
   - Read the overall size from `clean_scan`.
   - Take part proportions from the photos (feature size / overall size in a near-frontal frame) and profiles
     from the reference geometry.
   - Zoom crops at 700 px or less. Never re-open an image you have already looked at; quote the number you
     took from it.
5. **Build round 1 complete.** Write ONE parametric bpy script, with the measurements at the top and one
   function per part, that already holds every part and detail you intend to have.
   - Do not add detail round by round; later rounds exist to fix errors.
   - Use real primitives: 48+ segment cylinders, bevel modifiers, solidify, spin or screw for revolved
     profiles. Name each object after its real part. Put materials on Principled BSDF inputs, finding the
     node by type.
   - The script may load `ref_clean.glb` into a collection named `REF`; that collection is not exported.
6. **One call per round.** `iterate_round(script, ref_clean.glb, rounds_dir)` [`scan2sim iterate`] builds,
   renders six sides, compares and reports the gain versus the last round.
   - It returns compact numbers plus ONE image: the six-side sheet with the overlay underneath. Look at that
     image once and compare it with the photos of the same sides (photos you have already seen).
   - Fix errors by EDITING the script in place, then call iterate again.
7. **Stop rule** (cap: 4 rounds). Stop as soon as every side matches the photos with no visible defect AND
   one of these holds:
   - `gain.verdict` is "no measurable gain", or
   - round 3 is done.

   Do not chase the compare gate: scan-side junk (background fused to the object, surfaces never captured)
   can keep it from ever passing. Report the numbers instead.
8. **Export.**
   - `glb_to_usd(final glb, out.usda)` [`scan2sim usd`] writes one prim per part with materials; it refuses
     to overwrite.
   - Optional: `scan2sim stages` renders the four-stage lineup (input, cleaned, cropped, final).

## Stop conditions

Stop and report instead of guessing when:
- the object is ambiguous;
- the crop would cut the object;
- a needed side is never seen in the photos or the scan;
- the scale matters and is unknown;
- the round cap (4) is reached.

## Report (under 200 words)

- the object, the crop, the measurements and their sources;
- the part list with counts;
- the compare numbers;
- the sides checked;
- what is still wrong or guessed;
- the output paths.
