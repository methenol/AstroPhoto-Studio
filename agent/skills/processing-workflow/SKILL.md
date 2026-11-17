---
name: processing-workflow
description: Master plan for processing a deep-sky dataset end to end with Siril CLI scripts (siril_run) - inspect, calibrate, register, select, stack, linear restoration, stretch, finish, deliver - with the visual and numerical checks after every stage. Read first on every processing task.
---
# End-to-end processing workflow (Siril)

**You process with Siril.** The picture is made by operating Siril CLI yourself: the `siril` tool is a live siril-cli
session (state kept between calls; `view=true` shows the image in memory after the commands), `siril_run` runs a whole
script one-shot through the job queue. Plus the external AI tools through `run_tool` (GraXpert, StarNet2, RC-Astro, Cosmic Clarity) and community
scripts through `pyscript`. The studio's other tools are your eyes and instruments (`view_image`, `compare_images`,
`image_stats`, `histogram`, `background_map`, `star_analysis`, `diff_images`, `quality_report`), your research
(`object_info`, `objects_in_field`, `reference_image`) and your delivery (`save_output`, `finish_task`).
The studio's own pipeline (`run_pipeline`, `render`) is not your processing route: use it only when the user asks for
it. Read skill `siril-commands` (syntax, recipes, pitfalls) and grep `reference/siril-commands-1.4.md` for any command.

**Analyse every product two ways, every time**: with your eyes (`view_image` full frame + 1:1 crops, `compare_images`)
and with numbers (`image_stats`, `histogram`, `background_map`, `star_analysis`, `diff_images`, and `quality_report` on
stretched candidates). Numbers catch what the eye misses at preview size; the eye catches what no number names.

Work in your task work folder (`work/` - the path is in your task facts). Keep each stage's script in `work/scripts/`
(siril_run saves it under `<cwd>/scripts/` too) so the chain is reproducible and you can rerun one stage.

## 0. Inspect
1. `status` (tools installed / licensed, the job queue), `inspect_dataset folder=...` for each session (camera, Bayer
   pattern, filter, exposure / gain, subs, nights, calibration frames the scan matched: dark / flat / bias paths),
   `inspect_folder` for anything unusual (skill `data-formats`). Several sessions of one target: inspect each.
2. `object_info` on the target; a published image (`reference_image source=wikipedia|nasa`) for what it looks like.
3. Look at a few subs of every session (`view_image`; a CFA sub shows as super-pixels) and measure one
   (`image_stats`): tracking, clouds, gradients, satellites, hot pixels. Decide broadband / dual-band (skill
   `narrowband-color`), mosaic (skill `mosaics`), how to handle different exposures.

## 1. Preprocess: calibrate, register, measure, select, stack (Siril)
In the `siril` session (`siril restart=true cwd=<work>/process` to start there) or as one `siril_run` script per stage.
Recipe details in `siril-commands`.
1. **Link** each session's lights into the process folder with its own name, from the read-only library:
   `cd "<session folder>"` / `link n1_ -out="<work>/process"` (one prefix per night: n1_, n2_, ...). Telescope stacks
   (`stacked-*`) and thumbnails are not lights; the device-rejected `failed_*` subs are lights to be judged.
2. **Calibrate** each night with the masters that match it (dark: same exposure / gain, nearest temperature; flat:
   same filter / optical train; never `-bias` together with `-dark`): `calibrate n1_ -dark=<master> -flat=<master>
   -cc=dark 3 3 -cfa -equalize_cfa -prefix=pp_` (no darks: `-cc=bpm` or cosmetic correction by rejection). Raw
   calibration frames are stacked into masters first (`stack dark rej 3 3 -nonorm`, flats `-norm=mul`).
3. **Merge** the calibrated nights into one sequence (`merge pp_n1_ pp_n2_ ... all`) and **register**:
   `register all -2pass -transf=homography -minpairs=10 -maxstars=2000` (transforms only).
4. **Measure** every sub from the registration data: FWHM, weighted FWHM, roundness, background, star count are in
   the `.seq` file (or `seqstat all stats.csv`); look at the worst subs of each night (`view_image`). Rank the nights.
5. **Select and apply**: `seqapplyreg all -framing=max -drizzle -scale=1 -pixfrac=1 -kernel=square
   -filter-wfwhm=<x>% -filter-round=<k>k ...` (or `select` / `unselect` explicit subs then `-filter-included`). Choose
   the cuts from the measurements (clouds, trailing, a soft night), and say how much integration each night keeps.
6. **Stack**: `stack r_all rej w 3 3 -norm=addscale -output_norm -rgb_equal -maximize -32b -weight=wfwhm -out=stack`
   (mixed exposures: `-weight=noise` lets the cleaner subs weigh more; large sets `-fastnorm`).
Check `stack.fit`: `view_image` + 1:1 centre and corners (round stars, no doubled stars, no trails, no hot-pixel worms,
no colour mottle, no banding), `star_analysis` (FWHM / elongation over the field), `background_map` (the gradient to
remove), `histogram` (sky peak, nothing at 0). Fix problems here (calibration, selection, rejection), never later.

## 2. Linear restoration
Order: crop the stacking edges -> gradient removal -> plate solve -> colour calibration -> deconvolution -> linear
noise reduction -> star separation. In the `siril` session: `load` the stack, run each step, `view=true` to look,
`save` a new name per step (so `diff_images` can compare them); `run_tool` for the AI tools on the saved FITS:
- crop: `crop x y w h` (check it with `view_image`); gradient: `subsky -rbf -samples=20 -tolerance=1.0 -smooth=0.5`
  or `subsky <degree>`, or `run_tool graxpert_bge`; `background_map` + `diff_images` must show the removed light is
  smooth and not the object (compare with `reference_image source=survey path=<solved FITS>` / survey=nsns_ha);
- `platesolve -force` (header RA / DEC; `-focal=` `-pixelsize=` when missing) or the `plate_solve` tool;
- colour: `spcc "-oscsensor=<db name>" "-oscfilter=<db name>" "-whiteref=Average Spiral Galaxy"` (dual-band:
  `-narrowband ...`), `pcc` when the sensor is not in the database;
- deconvolution: `run_tool bxt` (correct_only first, then sharpen) / `graxpert_deconv_*`, or Siril `makepsf stars` +
  `rl -iters=.. -alpha=.. -tv` - `star_analysis` (FWHM down, no ring dip) and `diff_images` (star flux kept);
  or the pipeline's multi-frame ImageMM on the registered subs (`pyscript <workspace>/scripts/VeraLux_ImageMM.py`, skill
  `community-scripts`): it runs on the *uncropped* stack before this chain and its output replaces the stack;
- noise: `run_tool nxt` / `graxpert_denoise`, or Siril `denoise -mod=<0-1>`; check the sky at 1:1;
- stars: `run_tool sxt` (stars=true) / `starnet` (stars_output), or Siril `starnet -stretch`.

## 3. Stretch and finish (non-linear, Siril)
Skill `stretching-finishing`: stretch the starless image (`ght` passes with SP at the sky median from `histogram` /
`image_stats`, or `pyscript Statistical_Stretch.py ...`), stretch the stars separately and gently, colour (`satu`,
`ght -sat`), local contrast (`clahe` blended with `pm`), `unpurple` for halos, recombine (`pm "~(~$starless$ *
~$stars$)"`), black point / sky level (`linstretch -BP=`, `mtf`), crop, `savetif final -astro` (16-bit).

## 4. Judge (skill `image-assessment`) - every time
Full frame + 1:1 crops (centre, the brightest part, a corner, a bright star), `quality_report` (every gate with a hint),
`histogram`, `star_analysis` (star colour, size, halos), and `compare_images` against the survey cut on your plate
solution and a published image. Fix the worst problem at the stage that causes it, rerun from there, compare again.
Stop when every check passes - not before, and not by lowering the bar.

## 5. Deliver
`save_output path=<final 16-bit TIFF / FITS> name=<object> final=true`, then `finish_task` with the chain (every
Siril step and tool with its key settings), what each night contributed, and what the data limits. Then delete the big
intermediates in `work/process` (calibrated / registered sequences: tens of GB) - keep the scripts and the stacks.

## Failure handling
- A failed siril_run: read `log_tail` (`wait_job full_result=true`); Siril names the failing line; `help <command>` in a
  script prints its usage; the full log is the `log` path. Fix and rerun that stage only.
- A tool not licensed / not installed: say so; use the user's alternative.
- Plate solve fails: the header's FOCALLEN / XPIXSZ (give them explicitly), a stack too small or cropped, clouds.
