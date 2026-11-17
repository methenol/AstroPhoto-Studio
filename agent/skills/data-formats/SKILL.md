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
  (darks by exposure / gain / temperature, flats per filter, bias); the pipeline finds it beside or above the dataset.
  Mount: alt-az or equatorial (both are used) - never assume it: measure the field rotation from the registration
  (the homographies' rotation per sub, `frames.json` / the `.seq` file). Rotation -> wedges at `-framing=max` edges to crop.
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
Not read by the pipeline's scanner (FITS only): use Siril. `convert light -out=<work>/process` (inside the RAW
folder; Siril reads them with LibRaw; keep the CFA for drizzle, or `-debayer`). Then the OSC preprocessing recipe
(skill `siril-commands`). Darks / flats / biases the same way. RAW headers give exposure and ISO; pixel size and focal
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

## Multi-night
Same target, camera, filter: process together (the pipeline takes several folders joined with ':' as one dataset;
check `nights` in inspect_dataset). Different rotation per night is fine (registration), different filters are not
one stack. Different exposure lengths (or gains) of one target: every group is used, each with its own darks
(`exposure_groups_stacked` in inspect_dataset). `exposure_combine=blend` (default) stacks exposures within 2x of each
other together and HDR-blends tiers 2x apart (30 s | 60 + 90 s); `joint` puts every exposure in one stack - pair it
with `stack_weighting=noise` so the longer subs weigh more (wfwhm ignores exposure).
