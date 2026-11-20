---
name: reference-imagery
description: Using reference imagery to check your processing - survey cutouts matched to your plate solution (DSS2 colour, Pan-STARRS, DECaLS, NSNS H-alpha / OIII), published images (Wikipedia, NASA, URLs from web search), what each is good and bad for, and the rule that references are never pasted into the picture. Use when judging structure, extent, framing or colour.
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
