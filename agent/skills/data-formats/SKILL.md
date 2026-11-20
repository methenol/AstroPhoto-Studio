---
name: data-formats
description: Recognising and preparing the data you are given - smart telescopes (DWARF 3, Seestar S50/S30), dedicated OSC and mono astro cameras, DSLR / mirrorless RAW, SER video, telescope-made stacks, calibration frame layouts, multi-night and multi-filter collections. Use when inspecting a new dataset or anything unusual.
---
# Data and collection formats

Always confirm with `inspect_folder` / `inspect_dataset` / `fits_header`: names lie, headers rarely do.

## Smart telescopes
- **DWARF 3** (`DWARF_RAW_TELE_<target>_EXP_<s>_GAIN_<g>_<date>` folders): OSC FITS subs, 12-bit data stored in 16-bit
  (a stack peaks near 0.0625 before normalisation), `shotsInfo.json` beside the subs, `failed_*` subs = the live
  stack's rejects (graded by analysis, not dropped unseen), `stacked-*.fits` = the scope's own stack (not lights).
  Filters: VIS, Astro (UV/IR cut), Duo-Band (Ha + OIII: dual-band workflow). Calibration library `CALI_FRAME/`
  (darks by exposure / gain / temperature, flats per filter, bias); `inspect_dataset` / `stage_lights` report the
  masters the scan matched to each group.
  Mount: alt-az or equatorial (both are used) - never assume it: measure the field rotation from the registration
  (`sequence_report` -> `field_rotation_deg`). Rotation -> wedges at `-framing=max` edges to crop.
  The WIDE camera (`DWARF_RAW_WIDE_...`) is a different sensor and scale: never mix with TELE subs.
- **Seestar S50 / S30**: `<Target>_sub/` holds the light subs (OSC FITS, GRBG on S50), `<Target>/` the scope's
  `Stacked_*.fit` (already debayered RGB: fine for a quick look, not for processing). LP filter = dual-band-ish
  (Ha + OIII): treat as dual-band for colour. The S50 Pro bins 2x2 in some sessions: mixed binning is registered on the
  finest grid. Seestar mosaic mode = one set of subs whose pointing moves (a native mosaic).
- Both: often short subs and many of them, clouds / satellites common -> rejection and frame selection matter.
  Mount mode, tracking quality and rotation are measured per dataset (registration, star elongation), never assumed.

## Dedicated astro cameras (ASIAIR / NINA / SharpCap / KStars)
- OSC (`BAYERPAT` in the header: RGGB / GRBG / BGGR / GBRG) or mono (no BAYERPAT; one folder or name tag per filter:
  L, R, G, B, Ha, OIII, SII). `IMAGETYP` / `FRAMETYP` says Light / Dark / Flat / Bias / DarkFlat.
- Common layouts: `lights/ darks/ flats/ biases/` (or `darkflats/`), or everything in one folder with types in the
  header / file name; per-night folders `YYYY-MM-DD/`. Gain, offset, temperature and exposure must match between lights
  and darks; flats must match the optical train (same night / rotation / focus) and filter.
- Mono multi-filter: stack each filter separately, register the stacks to one reference (register them as one
  sequence: `link`/`convert` the stacks into a folder, `register stacks -2pass`, `seqapplyreg stacks -framing=min`),
  then combine (skill `narrowband-color`). LRGB: L carries detail, RGB carries colour (`rgbcomp -lum=`).

## DSLR / mirrorless RAW (CR2, CR3, NEF, ARW, RAF, ORF, RW2, DNG)
Not read by the studio's scanner (FITS only), and Siril cannot `cd` into the read-only library: symlink the RAW files
into a folder of your work area with bash, `cd` there in Siril and `convert light -out=../process` (LibRaw reads
them; the CFA is kept for drizzle, or `-debayer`). Then the preprocessing procedure (skill `siril-commands`). Darks / flats / biases the same way. RAW headers give exposure and ISO; pixel size and focal
length usually must be given to `platesolve` (`-focal=`, `-pixelsize=`; look the camera's pixel size up).
X-Trans (Fuji RAF): `calibrate ... -fix_xtrans`; debayer, no Bayer drizzle.

## Other
- **SER / AVI video** (planetary, lunar, solar): Siril `convert` / `-ser` sequences; this studio is built for deep
  sky - planetary needs lucky imaging (AutoStakkert-style best-frame selection: Siril `register -2pass` +
  `-filter-quality=`; then wavelets `wavelet` / `wrecons`). Tell the user what is and is not optimal.
- **TIFF / PNG stacks** from other software: `view_image` / `image_stats` read them; Siril `load` them for finishing.
  Already stretched? Then only non-linear steps apply (no gradient removal on stretched data if avoidable).
- **XISF** (PixInsight): convert with Siril (`load file.xisf` then `save`).
- **Telescope-made stacks** (`Stacked_*`, `stacked-*`): mention them as a comparison, process the subs.

## Calibration frames of a colour (OSC) camera
- Raw subs, darks, flats and biases of an OSC camera are CFA mosaics: the R, G and B photosites of the Bayer pattern
  sit next to each other at different levels (a flat's channels differ by its colour response). Measure such a frame
  per Bayer plane (split it into its four planes, e.g. `img[0::2,0::2]`, `img[0::2,1::2]` ... or Siril `split_cfa` /
  `seqsplit_cfa`), never across the mosaic: the pattern itself reads as huge "noise" and as false structure.
- A flat is judged on its planes: smooth illumination (vignetting, dust) and a sensible level, each plane on its own.
- `calibrate ... -cfa -equalize_cfa` keeps the mosaic and balances the flat's planes; let Siril do the division.

## Multi-night and mixed exposures
Same target, camera and filter: one picture. `stage_lights` makes one sequence per night folder and exposure / gain;
calibrate each with its own dark, `merge` them, register and stack together (`-weight=noise` when exposures differ,
so the cleaner subs weigh more). Different rotation between nights is fine (registration handles it; crop the
uneven borders). Different filters are separate stacks, combined as channels or layers (skill `narrowband-color`).
A target with a very bright core shot at two very different exposures: stack each exposure on its own, then use the
short stack for the core ("Two developments blended" in `stretching-finishing`, with the two stacks registered to
each other).
