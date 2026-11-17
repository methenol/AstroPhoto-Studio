---
name: stretching-finishing
description: The non-linear stage - choosing and tuning the stretch (Statistical Stretch, GHS, asinh, HyperMetric), star handling (separate stretch, reduction, colour, halos), saturation, local contrast, noise reduction after stretching, black point and sky level, crop, and recombining starless + stars. Use when turning a linear image into the final picture.
---
# Stretch and finish

Work order: (linear: gradient, colour, deconvolution, denoise, star separation) -> stretch the starless image ->
stretch the stars separately -> starless enhancements (contrast, saturation, local contrast, noise) -> recombine stars
-> final levels, crop. Keeping stars separate stops them bloating and lets nebula contrast be pushed without star halos.

## Targets to hit (the pipeline's export gates use these too)
- Sky (background) level after the stretch 0.08-0.12 (Brecher's 0.09-0.11; darker reads "contrasty", lighter "washed").
- No black clipping of the sky (`image_stats` black_clipped_pct ~ 0 outside the frame edges) - the sky keeps its
  noise texture; no white clipping in the object's core (bright cores keep structure: `hdr`).
- Sky noise not dominant at 1:1: smooth but not plastic.
- Stars: small, round, coloured, not dominating the frame; no dark rings, no halos.

## Pipeline knobs (render / export params)
- Start from defaults; `render` and look. Then one change at a time, compare (`compare_images` of two renders saved
  from the capture paths, or render twice and view).
- Stretch: `stretch` sets the background (0.08-0.12), `stretch_boost` lifts midtones (small targets in a big field),
  `hdr` 0.5-1 keeps bright cores (M 42, galaxy nuclei), `stretch_method=ghs2` with `contrast` (b 3-5) for more local
  contrast in the nebula.
- Colour: `saturation` 1.3-2 (broadband 1.2-1.5; narrowband up to 2+), `chroma_denoise` 0.9-1.
- Stars: `star_reduction` 0.4-0.6 typical (1 = starless), `star_intensity` 0.7-1, `star_saturation` 1-1.4
  broadband / < 1 dual-band, `halo_suppress` for blue / purple halos (refractor fringe).
- Detail: `local_contrast` 0.5-1 (CLAHE: too much gives halos round bright regions), `luminance_denoise` 0.7-0.9,
  `sharpen` small. `cc_sharpen` / `cc_denoise` when Cosmic Clarity models are installed.
- Levels: `black_point` small (0-0.02) only if the sky is lifted grey; `brightness` (midtones) or `sky_levelling`.

## Siril by hand (full control) - on starless.fits (linear) and stars.fits
```
load starless
ght -D=2.0 -B=0 -SP=<sky median from image_stats> -LP=0 -HP=1 -human -clipmode=clip   # first, big stretch
ght -D=1.0 -B=3 -SP=<new sky median> -LP=<sky median - a little> -HP=0.95 -human     # second: contrast in the nebula
satu 0.3 0                                                                       # colour (repeat small steps)
save starless_s
load stars
ght -D=3 -B=0 -SP=0 -LP=0 -HP=1 -even        # stars: brighter, smaller pass; keep colour with -even/-independent
satu 0.4 0
save stars_s
pm "~(~$starless_s$ * ~$stars_s$)"           # screen recombine (no clipping); or "$starless_s$ + $stars_s$ * 0.8"
save final
```
- Find the sky median: `image_stats` on the image -> `sky.median` (linear values are tiny: ~0.01-0.05).
- Statistical Stretch (community script, the pipeline's default): `pyscript Statistical_Stretch.py -median 0.10
  -sigma 5 -linked [-boost 0.3] [-hdr -hdramount 0.3 -hdrknee 0.75]` in a siril_run after `load`; then `save`.
- VeraLux HyperMetric Stretch, NarrowbandNormalization, HDR_multiscale etc.: skill `community-scripts`.
- Masks: build a luminance mask with pm (`pm "iif($img$ > 0.2, 1, $img$ / 0.2)"`) and blend a processed copy:
  `pm "$enhanced$ * $mask$ + $orig$ * (1 - $mask$)"`.

## Crop
Crop stacking edges and rotation wedges (uneven noise / colour at the borders) - check corners at 1:1. A composition
crop (to frame the object better) is a taste decision: propose it, keep the full frame as an alternative output.

## Common failure looks and fixes
| look | cause | fix |
|---|---|---|
| grey, flat, washed | sky too high, no contrast | lower `stretch`, raise contrast (ghs2 b), small black point |
| blotchy / colour mottle sky | over-stretched noise, chroma noise | stronger linear denoise / chroma denoise, less stretch |
| dark ring round object / stars | gradient tool took signal / over-deconvolution | gentler gradient (reference / samples off the object), lower deconvolution |
| bloated white stars | stars stretched with nebula | separate stars, reduce, lower star_intensity |
| magenta stars (dual-band) | palette colours on stars | lower star_saturation, desaturate stars only |
| teal/green sky | colour calibration off | SPCC with correct filter, neutralise background, SCNR (broadband) |
| halos round bright cores | CLAHE / local contrast too strong | lower local_contrast |
