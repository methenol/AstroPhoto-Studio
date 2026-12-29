---
name: pipeline-studio
description: The studio's own automatic pipeline (run_pipeline, render, frame_selection) - NOT your processing route (you process with Siril scripts); use it only when the user asks for it. Also where the pipeline's cached products and scripts for a dataset live.
---
# The studio pipeline

**Not your processing route.** You make the picture with your own Siril scripts (`processing-workflow`). Use the
pipeline below only when the user asks for it. Its scripts (`<session_dir>/process/scripts/*.ssf`) are working Siril
examples you may read.

`pipeline_options` returns every setting with its current default and the finishing `PARAM_SPEC` (label, range).
The pipeline keeps one session folder per dataset (`inspect_dataset` -> `session_dir`), shared with the web UI:
`stack.fits` (linear stack, plate-solved), `linear.fits` (restored linear image), `starless.fits` / `stars.fits`,
`exports/` (JPEG / TIFF / JSON sidecar), `stack_meta.json`, `restore_meta.json` (which tool ran each step, with
parameters and failures), `frames.json` (per-sub measurements), `process/logs/*.log` and `process/scripts/*.ssf`
(every Siril script it ran - a good source of working commands).

Running a stage replaces the cached product for that dataset (also what the user sees in the web UI). Before
replacing a product the user made, copy it into your work folder if you may want to compare.

## Stages (run_pipeline kind=...)
| kind | does | output |
|---|---|---|
| calibrate | masters from darks / flats / biases (DWARF CALI_FRAME, darks/ flats/ biases/ folders) | calibration.json |
| analyse | link + calibrate + 2-pass register, per-sub FWHM / roundness / stars / background, frame rejection | frames.json |
| stack | apply registration (drizzle / demosaic), rejection stack, auto-crop, plate solve | stack.fits |
| denoise | linear restoration: gradient, SPCC, deconvolution, noise reduction | linear.fits |
| starnet | star separation (SXT if licensed, else StarNet2; DarkStar if chosen) | starless.fits, stars.fits |
| export | finishing chain with `params` at full size | exports/*.jpg, .tif, .json |
| all | analyse, stack, plate solve, restore, stars, export | all of the above |
| mosaic | panels -> one canvas, then the finishing chain (see `mosaics`) | stack.fits, mosaic_report.json |

`frame_selection folder= action=summary|list|set` reads the per-sub measurements after `analyse` and changes which subs
the stack uses (sensitivity, accept / reject by name; the web UI's Frames tab shows the same overrides).

`render folder= params=` renders the finishing chain at preview size (about 1400 px) without writing exports -
iterate here, then `export` the chosen params. Rendering needs `linear.fits` (and starless for star controls).

## stack_params (integration and restoration)
- `mode`: auto | drizzle (Bayer drizzle, OSC dithered) | demosaic. `scale`: 1 | 1.5 | 2 (drizzle only granted with
  >= 100 sharp dithered subs; the reason lands in stack_meta `resampling_reason`); 2/3/4 with
  `superres_method=cosmic_clarity` (stack at 1x, CC super-resolution on the finished image).
- `drizzle_pixfrac` (0 = 1/scale), `drizzle_kernel` square | point | turbo | gaussian | lanczos2 | lanczos3.
- `rejection`: auto (= compare_warp at 1x, MAD for drizzle > 1x) | compare_warp | winsorized | sigma | mad | linear |
  median | none; `sigma_low` 4 / `sigma_high` 3 (Siril's clippings only). compare_warp = the HSC survey's artifact
  rejection (Aihara et al. 2019): subs matched to one Gaussian PSF, compared with a 2-sigma-clipped static-sky model,
  footprints seen in at most 2 + 0.03 N subs taken out of those subs (stack_meta `artifact_rejection`), then Siril's
  linear mean - stars keep their light (winsorized lost up to 7 % (DWARF) / 18 % (Seestar R) on bright stars).
- `stack_weighting`: noise (default) | wfwhm | nbstars | nbstack | none. `sensitivity` 0.5-2 (frames dropped: 1.0 keeps
  90 %). noise = Zackay & Ofek's F^2 / sigma^2 on the normalised subs (star S/N +13 % on IC 1805 vs wfwhm); wfwhm ignores
  transparency, sky brightness and exposure time.
- `defect_map` (default on): warm / cold pixels found on the lights (persistent over their same-colour neighbours where
  the sky moved across them), corrected by Siril seqcosme_cfa before the registration is applied, every session
  judged and corrected on its own (state.json `defect_map`, `units`).
- `dark_scaling` (default on): the master dark's glow and pixel pattern scaled to what the raw subs hold of it (factor and check per
  exposure group in state.json / stack_meta `calibration.dark_scaling`); a dark warmer than the lights otherwise adds noise.
  `channel_alignment` (default on): red and blue shifted onto green per sub in the registration's resampling (atmospheric
  dispersion; stack_meta `channel_alignment` has the shifts, or why nothing was done).
  `dark_optimisation` (default off): Siril calibrate -opt, wins over `dark_scaling`, refused when the bias is above the dark (recorded why).
- `exposure_combine` (several exposure times / gains of one target - join the nights with ':' - every group is used,
  each calibrated with its own darks): `blend` (default) stacks exposures within 2x of each other together and
  HDR-blends tiers 2x apart or more (inverse variance in radiance, clipped cores from the short subs); `joint` = one
  stack of every exposure (one rejection over all subs, long subs' clipped cores averaged in). stack_meta
  `exposures` lists each exposure used and its tier; `hdr` the blend.
- `normalisation`: photometric (default: each sub's channels scaled by the flux ratio of common stars, then Siril
  `-norm=add`) | addscale (Siril's location + dispersion scale - the dispersion is mostly sky noise, so a night with a
  brighter sky is scaled down too far: uneven rejection, coloured speckles in galaxy cores). stack_meta
  `normalisation_info` has the factors' range, stars used and why it fell back to addscale if it did.
- `local_norm` per-frame background (seqsubsky deg 1 per sub) - for gradients that change between subs (measured), and
  for field rotation (measured from the registration).
- `pattern_correction` CMOS row banding fix when measured.
- `deconv_method` (objects) / `deconv_stars_method` (stars): auto (BXT if licensed, else GraXpert, else Siril RL) |
  bxt | graxpert | rl | imagemm (multi-frame, slow, needs torch) | none. An explicit choice runs alone; failures recorded.
- `denoise_method`: auto (NXT, else GraXpert, else Siril) | nxt | graxpert | siril | none.
- `satellite_removal` (Cosmic Clarity on the stack), `graxpert_psfsize` (0 = measured FWHM),
  `roi_crop_percent` (keep this % of the frame, after restoration; `roi_crop_arcmin` = the short side's size on the sky instead, wins over the %; centred on the plate-solved target by default: `roi_center` target | frame, `roi_target` = a catalogue name or "ra,dec" when the object name is not the target), `star_remover` (run starnet in all).
- `autofinish` / `hypertune`: never - the pipeline's auto-finish is broken and is forced off for agent jobs; you do the finishing.

The defaults `pipeline_options` shows may be the user's own (set in the web UI): they apply to whatever you leave out.

## params (finishing; render / export)
Linear: `background` on, `bg_method` auto | reference (NSNS survey model, plate solve needed) | graxpert | poly | rbf,
`bg_correction` subtract | divide, `bg_smoothing`, `white_balance` auto (SPCC) | stars | background | none,
`spcc_sensor`, `spcc_filter`, `spcc_white_ref`, `deconvolution` 0-1, `denoise` 0-1, `bxt_auto` + bxt_* strengths,
`linear_denoise_auto` + `linear_denoise_strength`, `nxt_iterations`.
Stretch: `stretch_method` hms (VeraLux HyperMetric, the default: keeps the colour of bright cores) | statstretch (Seti
Statistical Stretch) | ghs2 (GHS two-pass) | autoghs | modasinh | autostretch; `stretch` = target background 0.04-0.35 (0.08-0.12 typical); `stretch_boost`;
with hms: `hms_color_grip` 0-1 (1 = channel ratios kept, 0 = each channel by itself: softer colour, like statstretch),
`hms_shadow_convergence` 0-3 (less tint in the dark parts), `hms_convergence` 1-10 (lower = bright parts go pale sooner);
`hdr` 0-1.5 (bright cores); `contrast` (GHS b, 3-5); `auto_stretch`; `color_preservation`.
Colour: `palette` auto | natural | hoo | hoo_improved | sho | hso | osh | ohs | hos | foraxx | hoo_warm | nbn,
(for a Hubble look: foraxx = gold / red fronts, teal cavities; sho = gold and blue; both raise OIII to the level of Ha,
`oiii_boost` > 1 = more teal), `hubble_formula` (auto = normalised), `sii_stack` (synthetic = SII derived from Ha; or the output folder name of a UV/IR-cut stack of the same field from the SAME telescope: SII measured from the two filters where significant, in proportion to Ha elsewhere; it is refused with a reason on shallow, faint or hazy data, and the palette step then leaves the picture unchanged; look at the result for coloured patches; choices: GET /api/sii_stacks?folder=), `synthetic_luminance`, `oiii_unmix`, `saturation` 0-4 (with hms, and with the Hubble-like
palettes after any stretch, relative to the data: 1 = the subject's own linear colour; otherwise x the picture's mean saturation; below 1 = less colour, 0 = grey), `chroma_denoise`, `scnr` (green removal).
Stars: `star_separation`, `star_removal` auto | sxt | starnet | darkstar | none, `star_reduction` 0-1 (1 = starless),
`star_intensity` 0-1.5, `star_saturation` 0-2.5, `star_color_preservation`, `halo_suppress`.
Detail: `luminance_denoise`, `cc_sharpen` off | both | stellar | nonstellar (+ amounts), `cc_denoise`, `local_contrast`
0-2, `sharpen` 0-1.5. Finish: `black_point` 0-0.2, `brightness` -1..1 (midtones), `sky_levelling` + `sky_level`,
`sky_median_guard`. Grade: `grade_*` (temperature, tint, warm / cool hue and saturation, contrast) - only to correct.

## Reading results
- A job result's `warnings` lists failed steps (e.g. "deconvolution (bxt): not licensed") - the picture shipped
  without that step. Act on every warning.
- `restore_meta.json` (read it) tells which tool ran each step and the star photometry checks.
- The export's `.json` sidecar has the finishing gates (sky level, clipping, noise): read `gates` for failures.
- Stage logs: `<session_dir>/process/logs/`.
