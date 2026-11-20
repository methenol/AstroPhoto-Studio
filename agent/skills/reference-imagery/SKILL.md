---
name: reference-imagery
description: Using reference imagery to check your processing - survey cutouts matched to your plate solution (DSS2 colour, Pan-STARRS, DECaLS, NSNS H-alpha / OIII), published images (Wikipedia, NASA, URLs from web search), what each is good and bad for, the rule that references are never pasted into the picture, and turning the picture in quarter turns to the orientation the object is usually shown in. Use when judging structure, extent, framing, orientation or colour.
---
# Reference imagery

Two uses: **before you start**, a published picture shows what the object looks like when done well - keep
its path, your picture is judged beside it at the end; **while you work**, a survey cut on your own plate solution
tells real structure from artefact.

## Get one matched to your image
1. Your image must be plate-solved: your `l2_solved.fit` and every file derived from it are; any other
   FITS: `plate_solve path=...`.
2. `reference_image source=survey path=<solved FITS> survey=dss2_color` - cut on the same WCS: same centre, scale,
   rotation, framing, displayed top-down like `view_image` shows your file. Then
   `compare_images paths=[<your image>, <saved reference jpg>]` (same region names work on both).
3. Surveys: `dss2_color` (all sky, photographic, the default), `panstarrs` / `decals` / `sdss` (deep, galaxies, north /
   partial sky), `nsns_ha` / `nsns_oiii` (narrowband emission maps, northern sky: where the faint Ha / OIII really is),
   `finkbeiner_ha` (wide fields), `2mass` (dust-hidden stars), `mellinger` (very wide Milky Way fields).
   CDS hips2fits can be down; DSS2 / 2MASS then come from NASA SkyView (slower).
4. Without a plate solution: `source=survey name=<object>` (SIMBAD position, fov from the object size) or ra/dec + fov.

## Published images
- `object_info name=...` lists NASA image-library hits; `reference_image source=nasa index=N`.
- `source=wikipedia name=...` - the article's lead image.
- `web_search` for "<object> astrophotography" / APOD / ESA Hubble / AstroBin, then `reference_image source=url url=...`.

## What they tell you (and what not)
- Survey cuts: real structure vs noise or artefact, the object's true extent (did gradient removal eat the outer
  halo?), dark nebulae vs holes, star positions (registration / distortion), framing. DSS colour is photographic and
  uneven between plates (seams in the survey itself are not in your data) - judge colour only relatively.
- Narrowband maps (NSNS): where Ha and OIII emission are, for checking a palette's red / teal distribution.
- Published images: achievable depth and the usual look; palettes are often artistic. Your data limits depth.
- Never copy pixels, colours, masks or structure from a reference into your picture; never "match" a reference by
  painting. They are for judging only.

## Orientation: turning the picture the way the object is usually shown
The sensor's orientation on the sky is an accident of the rig - how the camera sits on the scope, and on an alt-az
mount the field rotation of the night - so "as shot" usually means nothing on the sky. A viewer recognises an object
by the way it is customarily shown, and you can turn the picture to that orientation in quarter turns.
- **The conventions.** Survey cuts (`reference_image source=survey name=<object>`, or ra/dec) are north up, east
  left, the astronomical standard. Well-known published pictures of an object (Wikipedia's lead image, NASA, APOD,
  ESA/Hubble) often keep north up, but many famous objects have a customary orientation of their own. The published
  pictures you collected before you started are the ones that show it; when they agree with each other, that is the
  orientation viewers expect, and when they do not, north up is the neutral choice.
- **Find where your picture stands.** `view_image` your plate-solved picture beside the north-up survey cut of the
  same field (`compare_images`), then beside the published picture: which quarter turn - 0, 90, 180 or 270 degrees
  clockwise - brings the same stars and structures to the same place? The residual tilt left over is your field angle.
  Quarter turns only: an arbitrary angle resamples every pixel and cuts the corners off (or adds black wedges).
- **A mirror image is not an orientation.** No turn matches a mirrored picture. If the only match is mirrored,
  something read or wrote the rows in the wrong order (`ROWORDER`, a tool that flips): find that and fix it at the
  stage that caused it. Do not mirror a picture to make it match.
- **The frame.** A quarter turn swaps landscape and portrait. For an elongated object (an edge-on galaxy, a long
  filament, a pair) also judge which framing suits it, and crop after turning, with `view_image` coordinates of the
  turned file.
- **How.** `rotate_image path=<FITS> rotation=<0|90|180|270>` writes an exactly turned copy (pixels transposed,
  nothing resampled, the plate solution turned with it); the copy records its orientation, so `rotation=0` cancels
  the turn and puts it back as shot. Or keep working as shot and deliver with `save_output rotation=<deg>` (0 = as
  shot). The studio pipeline's `render` / `run_pipeline export` take `params.rotation` the same way. Siril's
  `rotate <degree>` is the general-angle command: it interpolates (`-interp=`) and crops or pads.
- **Say it.** The orientation is a choice you make for the viewer, not a correction. Name it in `finish_task`
  ("turned 90 degrees clockwise to the usual north-up orientation", or "left as shot: north is already near the
  top"), so the user can ask for another one or for as shot.
