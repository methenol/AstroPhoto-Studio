---
name: image-assessment
description: How to judge an astrophoto with your eyes and numbers - the checklist for each stage (stack, linear, stretched, final), which views to take (full frame, 1:1 crops, harsh STF), the image_stats numbers that matter, comparing with survey and published references, and when a picture is finished. Use after every step and before delivering.
---
# Judging a picture

Look at **every** product you make. A finished picture passes every check below at full size AND at 1:1.

## Views to take
1. Full frame (`view_image path=...`): composition, gradients, colour balance, overall levels.
2. 1:1 crops (`one_to_one=true`): `region=center`, the object's brightest part (find it with objects_in_field or by eye,
   give `[x0,y0,x1,y1]`), `bottom-right` / `top-left` corners, a bright star. Stars, noise, artefacts live here.
3. Harsh view of linear data (`stretch=stf linked=false`): exposes gradients, seams, colour casts, walking noise,
   amp glow, dust donuts that a gentle view hides.
4. Before / after (`compare_images` with the same region): did the step help everywhere?
5. Reference (`reference_image source=survey path=<your plate-solved FITS>`): same framing - is that faint arc real?
   Is that dark lane dust or a gradient-removal hole? Does the object extend further in the survey (you lost it)?

## Numeric tools
| tool | answers |
|---|---|
| `image_stats` | levels, clipping per channel, sky level / noise / colour ratios, 5 x 5 gradient grid, stars summary |
| `histogram` | the sky peak and width per channel (black point, GHS SP), clipping at 0 / white, channel peak spread (cast) |
| `background_map` | the gradient: direction and size (in % of sky and noise sigmas) and what a plane cannot explain |
| `star_analysis` | FWHM / elongation over a 3 x 3 grid, saturated stars, star colours (spread, washed-out, off-locus), rings / halos |
| `diff_images` | before vs after a step: signal removed (and whether it was the object's), star flux kept, FWHM, noise; residual map |
| `quality_report` | the finished picture against the studio's finishing gates, each with a hint (stretched images only) |

## Numbers (image_stats)
- `sky.colour_ratio_R_over_G`, `B_over_G` ~ 1.00 (+-0.05) after colour calibration (broadband).
- `gradient.span_in_noise_sigmas` < ~2 on linear data after gradient removal; `brightest` / `darkest` positions tell
  the direction of what is left.
- `channels_stats.*.black_clipped_pct` ~ 0 (sky must not be crushed); `white_clipped_pct` small (only star cores).
- Stretched: `sky.median` (= luminance sky) 0.08-0.12.
- `stars.fwhm_px_median` should drop after deconvolution, never rise; `elongation_median` < 1.2 (centre and corners:
  corners much worse = tilt / curvature; everywhere = tracking / wind); `saturated_fraction` small.

## Checklist by stage
**Stack**: round stars everywhere; no double stars (registration); no satellite / plane trails (rejection);
no hot / cold pixel worms (calibration, cosmetic correction); no colour mottle in the dark sky; no banding; edges
cropped (pipeline auto-crop) and no rotation wedges left.
**Linear restored**: flat neutral background; nebula / galaxy halo intact (compare with the stack and the survey);
no dark moats; stars tighter, no rings; colour calibrated; noise lower without smearing.
**Stretched / final**: sky 0.08-0.12, neutral, smooth at 1:1 but not plastic; object structure visible from core to
faint outskirts, core not blown; colours plausible for the object and data (Ha red, OIII teal, reflection blue,
galaxy cores yellowish, arms blue with pink HII regions); star field natural (varied colours, small, not dominating),
no halos, no clipped-white blobs; no artefacts (seams, tile edges from AI tools, ringing, posterisation, JPEG blocks).

## Comparing with published images
Use them to judge what is achievable and how the object usually looks (structure, colour distribution) - your data
sets the limit: a 1-hour smart-telescope stack will not show what a 40-hour observatory image shows, and must not be
pushed until noise dominates. Accuracy beats drama: never invent structure the survey does not show.

## When it is finished
`quality_report` passes (or every remaining failure is explained by the data, with the measurement), every visual
check passes, the last change made no visible improvement at 1:1, and you can name what limits the picture
(integration time / noise, sky gradients, optics). Then deliver - and say those limits in the summary.
