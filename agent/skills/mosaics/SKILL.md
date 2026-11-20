---
name: mosaics
description: Building mosaics - recognising panel data (several pointed sessions, or a smart telescope's moving-field mosaic), the pipeline's plan_mosaic route, the Siril astrometric route (seqplatesolve, seqapplyreg -framing=max, stack -maximize -overlap_norm -feather), seam and gradient handling, and checks. Use when a dataset spans more than one field.
---
# Mosaics

## Recognise one
- Several session folders of one target whose RA/DEC differ by more than ~half a field (`inspect_dataset` on each:
  `pointing`), a mosaic plan from the telescope controller, or one folder whose pointing spread is large (a native
  mosaic: Seestar / DWARF mosaic modes move the field across the subs).
- Field size: long side = `size x pixel_scale`; panel overlap is typically 10-30 %.

## Route A: Siril (your route)
Stack each panel (skill `siril-commands`), crop each panel's stacking edges, remove each panel's gradient
(`subsky -rbf` / GraXpert) **before** joining - per-panel gradients are what make seams. Then, with the panel stacks
copied into one folder as `panels_00001.fit`, `panels_00002.fit` ... (bash; that is the sequence `panels`):
```
seqplatesolve panels -force          # every panel needs a plate solution (header RA/DEC + -focal= -pixelsize= if missing)
seqapplyreg panels -framing=max      # astrometric registration onto one canvas
stack r_panels rej n 3 3 -norm=addscale -output_norm -rgb_equal -maximize -overlap_norm -feather=<px> -32b -out=mosaic
```
- `-overlap_norm` normalises the panels on their overlaps (needed: panels shot at different times differ in sky level).
- `-feather=<px>` blends the borders (about 1/4 of the overlap in px). `rej n` because each pixel has few panels.
- Then the normal linear chain on `mosaic.fit`: gradient (on the whole canvas, gently), SPCC (plate-solve the mosaic),
  deconvolution / denoise (tile-based tools handle large images; check memory), stars, stretch.

## Route B: the studio pipeline (only when the user asks for it)
1. `plan_mosaic panels=[{id, folders:[...]}, ...] target="<name>"` (panel centres from headers, footprint from their
   extent) - read the manifest; give `ra_deg/dec_deg` for panels whose headers lack them.
2. `plan_mosaic ... run=true` (or `run_pipeline kind=mosaic folder=<all folders joined by ':'> stack_params={mosaic: manifest}`).
   Each panel is calibrated, analysed, stacked and plate-solved on its own (`<session>/panels/<id>/`, reused while its
   subs do not change), then projected on one canvas by Siril and feathered; the finishing chain runs on the linear
   mosaic (gradients are removed on the whole canvas, so seams from per-panel gradients must be handled first).
   Native mosaic: `execution="native"` with ONE panel holding the session.
3. Result: `mosaic_report.json` (per panel: accepted integration, solved or not, coverage %, holes to reshoot).
Siril's limit is 32768 px per side.

## Checks
- Seams: `view_image` with `stretch=stf` (the harsh view shows them) and 1:1 crops along the overlaps; `image_stats`
  gradient grid. Visible seam = per-panel background mismatch -> fix panel gradients / normalisation, not by painting.
- Star shapes at panel corners (distortion: `register -disto=` / `seqplatesolve -disto=`), doubled stars in overlaps
  (bad solve), colour mismatch between panels (SPCC on the joined image, not per panel, or the same calibration).
- Coverage holes: report them (which panel to reshoot) - never fill them.
