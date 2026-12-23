---
name: siril-commands
description: Operating Siril 1.4 CLI in this studio - the session and script tools, how preprocessing is done here (stage_lights, calibrate, merge, register, sequence_report, select, seqapplyreg with Bayer drizzle or demosaic, stack) with the decisions that are yours at each point, sequence naming, the linear single-image commands (crop, plate solve, background, SPCC), pixel math, saving, and the facts and pitfalls measured on this Siril. Mechanics and facts, not a fixed chain. Read before preprocessing and before writing any Siril script.
---
# Operating Siril 1.4 CLI

- `siril` - the live session: `commands=[...]` run in order; image, folder and sequence persist between calls;
  `view=true` shows the image in memory; `cwd=` sets the folder. Use it for single-image work, step by step.
- `siril_run` - one script through the job queue: for long batch stages (calibrate / register / drizzle / stack of
  hundreds of subs). Start it, then `wait_job`.
- Exact syntax of every command: `reference/siril-commands-1.4.md` (grep `^## <command>`). `help <command>` prints it too.

## Rules of the tool (each one cost hours when ignored)

- Siril scripts hold Siril commands only: no `mkdir`, `ls`, `cp`, `rm`, `mv`. Do file handling with `bash` first.
- **Siril cannot `cd` into the read-only library**, so `link` / `convert` cannot be run there. Use `stage_lights`.
- File and sequence names: letters, digits, `_`, `-`. **No dots** in a base name (`load s_0.5` fails).
- Extension: sessions and scripts here run `setext fit`. A file named `.fits` is opened by giving its full name
  (`load stack.fits`); masters are simplest linked as `.fit` (`stage_lights masters={...}`).
- A sequence is named by its base name without the trailing `_` and without `.seq`: files `pp_n1_00001.fit` are the
  sequence `pp_n1`.
- `register` rewrites the selection: do `unselect` **after** the final `register`, before `seqapplyreg`.
- `seqapplyreg -drizzle` writes its weight files into `drizztmp/`: `stack` needs them. Delete `drizztmp/` and the
  `r_` frames only after the stack is saved and checked.
- Drizzled frames at scale 2 are 4x the size (and RGB): check free space (`bash: df -h <work>`) against
  subs x frame size before `seqapplyreg`; `status` shows the volume.
- A failing `pyscript` does not fail the Siril script: read the log for the script's own success line.
- `pm` (pixel math) needs all images the same size **and channel count**; it reads images by name from the current
  folder and leaves the result in memory - `save` it next.
- `platesolve` may flip the image to sky orientation ("Flipping image" in the log). Solve once, early (right after
  the crop), and derive every later file from the solved one, so all files share one orientation. Never compare or
  combine a file from before the solve with one from after.
- `platesolve` with explicit centre coordinates is rejected by this build: the centre comes from the header; pass
  only `-focal=` / `-pixelsize=` when the header lacks them.

## Preprocessing: the mechanics (verified on this studio's Siril 1.4.4) and the decisions

The commands below are how each operation is done here. Which subs, which rejection, which weighting, drizzle or
demosaic, which scale, and whether banding or per-sub background correction is needed are **your decisions from
the data** (`sequence_report`, looking at subs, the stack you get).

### 1. Stage the subs
`stage_lights folder=<dataset> masters={"dark_a": "<master dark path>", "flat_a": "<master flat path>"}`
-> symlinks `n1_00001.fit ...` (one sequence per night folder and exposure / gain) into `<work>/process`, and the
masters as `dark_a.fit` ... beside them. The result lists each sequence with its exposure, gain, temperature and the
masters the scan matched (`inspect_dataset` -> `calibration` has the same paths). No `link`, no copying.

Masters: each sequence is calibrated with a dark of **its own exposure and gain** (nearest temperature) and the flat
of **its filter and optical train**. Never `-bias` together with `-dark` on the lights. A master may be given by its
full path with its extension (`-dark=/data/images/.../dark_x.fits`); linking it with `masters=` only shortens the line.

**The flat must have its bias removed.** A library flat is usually a raw flat (the scan then also reports a `bias`
for it). Calibrate it once, and use the result as the flat:
```
calibrate_single <flat path> -bias=<bias path> -prefix=cal_          # writes cal_<flat name>.fit in the cwd
```
A flat used with its bias pedestal still in it under-corrects vignetting and dust: a gradient and rings in every stack. Raw calibration frames instead of masters:
stack them first (`stack dark rej 3 3 -nonorm -out=dark_a`; flats: `calibrate flat -bias=<bias>` then
`stack pp_flat rej 3 3 -norm=mul -out=flat_a`).

### 2. Calibrate, merge, register (`siril_run`, cwd = `<work>/process`)
```
setmem 0.6
calibrate_single <flat path> -bias=<bias path> -prefix=cal_
calibrate n1 -dark=<dark for n1> -flat=cal_<flat name> -cc=dark 3 3 -cfa -equalize_cfa
calibrate n2 -dark=<dark for n2> -flat=cal_<flat name> -cc=dark 3 3 -cfa -equalize_cfa
merge pp_n1 pp_n2 all
register all -2pass -transf=homography -minpairs=10 -maxstars=2000
```
- `-cfa -equalize_cfa`: keep the Bayer mosaic (needed for Bayer drizzle). Demosaic route: `-debayer` instead of `-cfa
  -equalize_cfa`. Mono camera: neither. No darks: `-cc=bpm <map>` or leave hot pixels to rejection.
- One night only: skip `merge` and register `pp_n1`.
- `register -2pass` computes the transforms and picks the reference; it writes no images.
- Sensor row banding seen in the subs: `seqsplit_cfa pp_n1` -> `seqfixbanding CFA0_pp_n1 1 1` (each of the four
  planes) -> `seqmerge_cfa unband_CFA0_pp_n1 unband_CFA1_pp_n1 unband_CFA2_pp_n1 unband_CFA3_pp_n1 <pattern>`.
- Sky gradient that changes from sub to sub (measured field rotation, moving light): `seqsubsky <seq> 1` before
  registering (on CFA data per plane, as for banding).

### 3. Measure and choose the subs
`sequence_report seq=<work>/process/all groups={"n1": [1, 166], "n2": [167, 245]}` -> per-sub FWHM, roundness,
background, star count, registration, rotation; the subs that stand out; each night's distribution.
- Look at two or three of the flagged subs (`view_image` on `pp_..._000NN.fit`) before dropping them.
- Drop: not registered, trailed (roundness far below the night's), clouded (few stars + bright sky), far softer
  than their night. Keep a whole night that is merely brighter or a little softer: weighting handles it.
- `unselect all <index> <index>` for each dropped sub (1-based index from the report; a range is `from to`).
- Say how many subs and how much integration each night keeps.

### 4. Apply the registration and stack (`siril_run`)
Bayer drizzle (CFA sequences):
```
seqapplyreg all -framing=max -drizzle -scale=1 -pixfrac=1 -kernel=square -filter-included
stack r_all rej w 4 3 -norm=addscale -output_norm -rgb_equal -maximize -32b -weight=wfwhm -out=../stack
```
Demosaiced / mono sequences: `seqapplyreg all -framing=max -interp=lanczos4 -filter-included`, same `stack`.
- **Brightness scale of the subs.** `-norm=addscale` scales each sub by the spread of its pixels, which is mostly sky
  noise: a night with a brighter sky is scaled down too far (uneven rejection, coloured speckles in bright cores). When
  nights, transparency, gain or exposure differ, run `normalise_subs seq=<work>/process/r_all` between `seqapplyreg` and
  `stack` (channels scaled by the flux of common stars), then stack the same command with `-norm=add -weight=noise`. It
  changes the `r_` frames in place, running it twice changes nothing more, and it names the hazy subs. It refuses
  sequences it cannot measure: read why, and use `addscale` only then.
- Result: `<work>/stack.fit`. Mixed exposures: next section, or one stack with `-weight=noise`. More than ~1000 subs: add `-fastnorm`.
- Rejection is a choice: `rej w <low> <high>` winsorized sigma (a lower high limit removes more trails and more
  signal), `s` sigma, `a` MAD, `l` linear fit, `m` median, `n` none. Look at the stack for surviving trails and at the
  rejection percentages in the log. Avoid `g` (GESDT) on this version.
  What any per-pixel clipping does to stars (measured 2026-11-30 against the same registered frames stacked with
  `rej n`): subs of different seeing are not draws from one distribution, so clipping takes the top of the best subs'
  star cores and the sparse R/B samples of the wings, more the brighter the star (Bosch et al. 2018, HSC pipeline 3.3.2).
  `rej w 4 3`: IC 1805 (DWARF 3) brightest stars R -5.4 % / G -0.7 % / B -7.0 %; C 34 (Seestar, 1x Bayer drizzle) R -16..18 %
  / G -4 % / B -10 % - star colours shift green, and the PSF a deconvolution sees depends on brightness. `rej n` keeps the
  stars but also every warm pixel and trail: on IC 1805 its sky noise was 6 % higher (warm pixels the dark left, a
  sensor-fixed defect every sub puts somewhere else on the rotating field). Siril tools that take defects out before a
  linear stack: `calibrate ... -cc=dark` (the dark's own hot pixels), `seqcosme_cfa <seq> <list>` (a pixel list - one found
  on the lights by persistence is what the studio's `defect_map` does), `calibrate -opt` (scales the dark; needs a bias of
  the lights' own offset - DWARF 3's only bias, 200 ADU, is above its darks, so it does not apply there).
  `seqfind_cosme_cfa 3 3` on DWARF 3 subs changed ~2 % of all pixels and 85-90 % of the stars (faint ones -7..8 %, the
  worst 5 % of stars -90 %): an undersampled star's core looks like a hot pixel to a neighbour test.
- Weighting is a choice: `-weight=noise` (each sub by 1 / its sky noise after normalisation: Zackay & Ofek's
  maximum-S/N weight F^2 / sigma^2 on frames of one flux scale), `wfwhm` (sharpness, ignores transparency and sky),
  `nbstars`, or none. Measured on the same frames, noise vs wfwhm: IC 1805 sky noise -13 % for star peaks -3.5 % (star
  S/N +13 %); C 34 noise -7..10 % for peaks -1.5 %.
- "different image sizes but no registration data" after `-framing=max`: re-apply with `-framing=current`.

### Several exposure times of one target
Long subs hold the faint parts, short subs the bright cores the long ones clip. One stack of all averages clipped cores
in; two stacks blended keep both. Worth it when the long subs' cores are clipped (`star_analysis`, `image_stats` on a
long sub over the object's core), and the short set has enough subs to hold the core.
```
register all -2pass                               # ONE registration of every exposure (merged sequence, each with its own dark)
seqapplyreg all -framing=current -filter-included # one frame for all (not max)
```
`normalise_subs seq=r_all scale=per_exposure`, then one stack per exposure from that same sequence (`select` /
`unselect r_all <from> <to>`, `stack r_all rej w 4 3 -norm=add -weight=noise -filter-included -32b -out=../s60`; no
`-maximize`, no `-output_norm`: it rescales each stack on its own), then
`blend_exposures stacks=[{"path": "s60.fit"}, {"path": "s15.fit"}] output=stack.fit`.
Read its report: every channel's gain near 1 and alike, `psf_sigma` alike in the channels. A gain far from 1 means that
exposure's stack is on another scale (haze, another camera gain): it was matched, look for the cause. QC at 1:1 on the
brightest stars and the object's core: no coloured discs or rings, core structure present.

### Drizzle or demosaic, and the scale
- **Bayer drizzle at scale 1** (above) is the standard for dithered OSC data: true colour at every pixel, no
  demosaic interpolation. Needs dithering between subs (shifts in `sequence_report`) and ~30+ subs.
- **Scale 2** (`-scale=2 -pixfrac=0.7`) when the stars are undersampled (FWHM under ~2.5 px in `sequence_report`),
  the subs are dithered, and there are many of them (about 100 or more): it recovers sampling, at the price of
  noise per pixel and 4x the disk and time. A smaller `pixfrac` (0.5 - 0.7) is what buys the resolution and what
  costs the noise; with `pixfrac=1` scale 2 only enlarges. Fewer subs or coarse dithering: stay at scale 1.
- When the user asks for drizzle, use it and state the scale and pixfrac you chose and why.
- Few subs, no dithering, or X-Trans: demosaic (`calibrate ... -debayer`).

## Linear single-image work (`siril` session, cwd = `<work>`)
The commands every restoration uses; what else it needs (gradient model, deconvolution, noise reduction, star
separation) and with which tool is chosen per image - skill `external-tools`. Save a new file after each step.
```
load stack
crop <x> <y> <w> <h>                 # cut the uneven borders; x, y = top-left corner as view_image shows it
save l1_crop
platesolve -force                    # [-focal= -pixelsize=] when the header lacks them
save l2_solved
spcc "-oscsensor=<database name>" "-oscfilter=<database name>" "-whiteref=Average Spiral Galaxy"
```
Order that matters: the plate solve early (it may flip the image; everything after shares its orientation); a
gradient removed before colour calibration (a gradient biases it); an aberration-only correction, if used, before
colour calibration; deconvolution after it; star separation last.
- Crop box: the largest rectangle with full coverage. Find it by viewing the stack with `stretch=stf` (edges with
  fewer subs are noisier / darker) and check all four borders after the crop.
- `subsky <degree>` (1 - 4) is the polynomial model: degree 1 for a plain tilt; higher degrees ring on real fields.
  `-tolerance` lower (0.5) keeps samples off faint nebula; samples on the object remove the object.
- SPCC: an argument with spaces is quoted **whole** (`"-whiteref=Average Spiral Galaxy"`). Names must match Siril's
  database exactly: `spcc_list oscsensor`, `spcc_list oscfilter`. The sensor comes from the headers
  (`inspect_dataset` -> `sensor_for_spcc`); if they do not identify it, use `pcc` and say so. Dual-band filters:
  skill `narrowband-color` (narrowband mode; "imprecise solution" in its log is usual there - check the star
  colours instead). SPCC needs the plate solution in the loaded image.
- A linear dual-band image viewed as plain RGB looks green / teal (the oxygen line sits in G and B). That is not a
  calibration fault and not something to correct: the palette step of the development deals with it. Judge the
  calibration by the sky (neutral) and the stars (`star_analysis`: not green, a natural spread).
- SPCC gains can push values above 1: fine in 32-bit, but tools that expect [0, 1] rescale - check `image_stats`
  max and, if above 1, `pm "$l5_spcc$ / <max>"` before the next tool.
- Star separation: candidates in `external-tools`. Siril's own `starnet -stretch` works here on linear data.

## Pixel math, channels, saving
- `pm "<expression>"` with images as `$name$`: `+ - * /`, `~x` = 1 - x, `min() max() iif(cond, a, b) mtf(m, x) abs()`,
  statistics `med($x$) mean($x$)`. Blend through a mask: `pm "$a$ * $m$ + $b$ * (1 - $m$)"`. Screen:
  `pm "~(~$a$ * ~$b$)"`.
- `split r g b` (writes three mono files), `rgbcomp r g b -out=name`, `rgbcomp -lum=L rgb -out=name`.
- `linear_match <reference> 0 1` fits the loaded image's levels to a reference (mono channel balancing).
- Smoothing a mask: `gauss <sigma px>`. Negative: `neg`. Resize: `resample <factor> -interp=lanczos4`.
- Saving: `save name` (32-bit FITS, your working format). Deliver through `save_output` from the FITS; Siril's
  `savetif name -astro` / `savejpg name 95` only when a script needs the file itself.

## Sequence naming (what each command writes)
| command | output |
|---|---|
| `stage_lights` | `n1_00001.fit ...` = sequence `n1` |
| `calibrate n1 ...` | `pp_n1` (`-prefix=` changes `pp_`) |
| `merge a b out` | `out` |
| `register seq -2pass` | transforms only, in `seq_.seq` |
| `seqapplyreg seq ...` | `r_seq` (+ `drizztmp/` with `-drizzle`) |
| `seqsubsky seq 1` | `bkg_seq` |
| `seqsplit_cfa seq` | `CFA0_seq` ... `CFA3_seq` |
| `seqfixbanding seq a s` | `unband_seq` |
| `seqmerge_cfa p0 p1 p2 p3 RGGB` | `mCFA_p0` |
| `seqextract_HaOIII seq` | `Ha_seq`, `OIII_seq` |
| `normalise_subs` | the `r_seq` frames themselves, in place |
| `stack seq ... -out=name` | `name.fit` |

## Other inputs
- DSLR / mirrorless RAW, TIFF, odd FITS: copy or link the files into a work folder with `bash`, then
  `convert light -out=../process` there (add `-debayer` for the demosaic route).
- Mono filters: one sequence per filter through the same steps; register the per-filter stacks to each other
  (copy them into a folder as `f_00001.fit ...`, `register f -2pass`, `seqapplyreg f -framing=min`), then combine
  (skill `narrowband-color`).
