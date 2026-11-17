---
name: siril-commands
description: Siril 1.4 headless scripting reference for siril_run - exact command syntax, sequences and prefixes, preprocessing / registration / stacking / colour / stretch / pixel math recipes, and the pitfalls measured in this studio. Read before writing any Siril script.
---
# Operating Siril 1.4 CLI (siril / siril_run)

Two ways to run commands:
- `siril` - a live siril-cli session (pipe mode): `commands=[...]` run in order with their status and log; the image,
  folder, sequence and settings stay between calls; `view=true` shows the image in memory. Every successful command is
  appended to `work/scripts/siril-session.ssf`. Use it for nearly everything, step by step, looking as you go.
- `siril_run` - one whole script through the server's job queue (shown in the Jobs tab, cancellable there): for a long
  batch stage (calibrate + register + stack of hundreds of subs) you start and then wait on with `wait_job`.

Verbatim syntax of every command: `reference/siril-commands-1.4.md` in the workspace (grep it). In a script,
`help <command>` prints Siril's own usage into the log. Docs: https://siril.readthedocs.io/en/stable/Commands.html

## Script basics
- Siril scripts and the session take Siril commands only: there is no `mkdir`, `ls`, `cp`, `rm` or `mv` ("Unknown command" ends
  the script). Create or move folders and files with bash first; Siril's own commands create their output files.
- One command per line; `#` comments. `siril_run` adds `requires 1.4.0`, `setext fit`, `set32bits` unless present;
  a new `siril` session starts with Siril's defaults (`set32bits` / `setext` yourself when it matters).
  Want `.fits` files? put `setext fits` in the script. Want 16-bit outputs? `set16bits`.
- The working folder is the task work folder unless `cwd` is given. `cd <dir>` changes it; quote paths with spaces:
  `cd "/data/images/My Target"`. Paths inside commands are relative to the current folder.
- `load img` / `save img` work on ONE image in memory (extension from `setext`); commands without a sequence name
  act on it. Sequence commands take a sequence name (`light` for `light_00001.fit ...`, written `light.seq`).
- Each processing step writes a new sequence with a prefix: `calibrate` -> `pp_`, `register ... ` / `seqapplyreg`
  -> `r_`, `seqsubsky` -> `bkg_`, `seqextract_HaOIII` -> `Ha_` / `OIII_`, `seqfixbanding` -> `unband_`.
- A failing `pyscript` does NOT fail the Siril script: check the log for the script's own success line.
- Siril needs write access to the cwd; the library (/data/images) is read-only: `link`/`convert` FROM the library
  with `-out=` into your work folder:
  ```
  cd "/data/images/SESSION"
  link light -out="/data/output/agent/tasks/<id>/work/lights"
  cd "/data/output/agent/tasks/<id>/work/lights"
  ```
  `link` symlinks FITS (fast, no copy); `convert` copies and converts RAW (CR2/NEF/ARW...), TIFF, FITS with
  odd layouts; `convert light -debayer` debayers on the way (not for drizzle).

## Preprocessing (OSC, the official OSC_Preprocessing scripts)
```
# masters (each folder holds the raw frames)
cd biases ; link bias -out=../process ; cd ../process ; stack bias rej 3 3 -nonorm -out=../masters/bias_stacked
cd ../flats ; link flat -out=../process ; cd ../process
calibrate flat -bias=../masters/bias_stacked
stack pp_flat rej 3 3 -norm=mul -out=../masters/pp_flat_stacked
cd ../darks ; link dark -out=../process ; cd ../process ; stack dark rej 3 3 -nonorm -out=../masters/dark_stacked
# lights
cd ../lights ; link light -out=../process ; cd ../process
calibrate light -dark=../masters/dark_stacked -flat=../masters/pp_flat_stacked -cc=dark 3 3 -cfa -equalize_cfa
register pp_light -2pass -transf=homography -minpairs=10 -maxstars=2000
seqapplyreg pp_light -framing=max -drizzle -scale=1 -pixfrac=1 -kernel=square
stack r_pp_light rej w 3 3 -norm=addscale -output_norm -rgb_equal -maximize -32b -weight=wfwhm -out=result
```
- Never pass `-bias` together with `-dark` (bias subtracted twice). No darks: `-cc=bpm` with a bad-pixel map, or
  rely on rejection + `find_cosme`.
- Demosaic route instead of Bayer drizzle: `calibrate light ... -debayer`, then `register pp_light -2pass ...`,
  `seqapplyreg pp_light -framing=max -interp=lanczos4` (or `register` without `-2pass` writes r_ directly).
- Mono: no `-cfa/-debayer`; one sequence per filter, each registered to the same reference (register all filters as
  one merged sequence or register each and align the stacks with `register` on the stacks), then `rgbcomp`.
- Frame selection: `seqapplyreg ... -filter-wfwhm=90%` (keep the best 90 %), `-filter-round=2.5k` (k = sigmas).
  Or `select` / `unselect seq from to` (1-based) then `-filter-included`.
- Multi-night: link each night into the same process folder with distinct names then `merge seqA seqB all`.
- Per-frame gradient (measured field rotation, gradients that change between subs): `seqsubsky pp_light 1` before
  registration (prefix `bkg_`).
- CMOS banding: `seqfixbanding seq 1 1` (on CFA data split planes first: `seqsplit_cfa`, then per plane, `seqmerge_cfa`).
- Stack rejection letters: `w` winsorized (default), `s` sigma, `a` MAD, `l` linear fit, `p` percentile (fractions),
  `g` GESDT (buggy before 1.4.5: avoid), `n` none, `m` median; `rej w 3 3`. Weights: `-weight=wfwhm|nbstars|noise|nbstack`.
  More than ~1000 frames: `-fastnorm`. Mosaic canvas: `-maximize -overlap_norm -feather=<px>`.
- Large sequences: `setmem 0.6` lowers Siril's memory share; FITS cubes (`-fitseq`) reduce file counts.

## Sequence naming (what each command writes - measured on Siril 1.4.4)
A sequence is named by its base name (`pp_light_` for `pp_light_00001.fit`...; commands take the base, never `.seq`).
| command | output sequence |
|---|---|
| `link light -out=DIR` | `light_` in DIR (files `light_00001.fit` ...); `link` / `convert` read the files of the current folder |
| `calibrate light ...` | `pp_light_` (`-prefix=` changes `pp_`) |
| `register seq ...` (no `-2pass`) / `seqapplyreg seq` | `r_seq` |
| `seqsubsky seq 1` | `bkg_seq` |
| `seqfixbanding seq a s` | `unband_seq` |
| `seqsplit_cfa seq` | `CFA0_seq` `CFA1_seq` `CFA2_seq` `CFA3_seq` (the Bayer planes in reading order) |
| `seqmerge_cfa p0 p1 p2 p3 RGGB` | `mCFA_p0` (e.g. `mCFA_unband_CFA0_seq`) |
| `seqextract_HaOIII seq` | `Ha_seq`, `OIII_seq` |
| `merge a b c out` | `out` |
| `stack seq ... -out=name` | `name.fit` |
The pipeline's own scripts under any session's `process/scripts/*.ssf` show these chains working (banding: split ->
fixbanding per plane -> merge_cfa; per-frame background: split -> seqsubsky per plane -> merge_cfa).

## Single image (linear)
```
load result
crop 40 40 3800 2100                 # x y w h: cut stacking edges (verify the cut with view_image)
subsky -rbf -samples=20 -tolerance=1.0 -smooth=0.5     # or: subsky 2 (polynomial degree 1-4)
platesolve -force                    # header RA/DEC + FOCALLEN/XPIXSZ; -focal= -pixelsize= if missing
spcc "-oscsensor=Sony IMX585" "-oscfilter=UV/IR Block" "-whiteref=Average Spiral Galaxy"
#   dual-band OSC: spcc -oscsensor=... -narrowband -rwl=656.28 -rbw=12 -gwl=500.7 -gbw=12 -bwl=500.7 -bbw=12
#   no sensor in the database: pcc (photometric, needs plate solution)
makepsf stars ; rl -iters=10 -alpha=3000 -tv                   # Siril deconvolution (gentle; watch for rings)
denoise -mod=0.5                                               # Siril NL-Bayes; -vst for low-photon data
save linear
```
- Arguments containing spaces are quoted WHOLE: `"-whiteref=Average Spiral Galaxy"`, never `-whiteref="Average ..."`.
- SPCC names must match Siril's database exactly (the pipeline's `spcc_sensor` / `spcc_filter` options list them; the
  database is `~/.local/share/siril-spcc-database`). Plate solving must succeed first.
- `starnet` needs StarNet installed (status): `starnet -stretch` on linear data writes `starless_<name>` and
  `starmask_<name>` (stars = original - starless unless -nostarmask). Prefer `run_tool tool=starnet|sxt`.

## Stretch and finish (non-linear)
- `autostretch -linked` (quick STF-like, good for a first look, rarely final).
- GHS: `ght -D=2.5 -B=0 -SP=<sky median> -LP=0 -HP=1 -clipmode=clip -human`. D = stretch amount (0-10), B = local
  intensity (focus of contrast; >0 concentrates contrast near SP), SP = symmetry point (set at or just below the sky
  peak), LP/HP protect shadows/highlights. Repeat with smaller D to refine. `-even` / `-independent` / `-human`
  colour models; `-sat` stretches saturation instead. `invght` inverts.
- `asinh -human 50 0` (stretch, offset), `modasinh -D= -LP= -SP= -HP=`, `mtf low mid high`, `linstretch -BP=`.
- Black point: `linstretch -BP=<value>` or `mtf <bp> 0.5 1`. Saturation: `satu 0.3 0` (amount, background factor).
- Green cast (OSC broadband): `rmgreen 0 1` (type 0 average neutral, amount). Not on dual-band HOO with OIII in G.
- Local contrast: `clahe 2.0 8` (clip limit, tile size) - blend lightly (pixel math). Sharpen: `unsharp 1.5 0.3`.
- Purple/blue star halos: `unpurple -starmask -blue=0.5 -thresh=0.2`.
- Pixel math (images by name, loaded from cwd): `pm "$starless$ + $stars$ * 0.8"`, screen blend
  `pm "~(~$starless$ * ~$stars$)"`, functions: `iif()`, `min()`, `max()`, `mtf(m, x)`, `adev()`, `med($img$)` ...
  `pm` writes the result into memory: `save` it next.
- Channels: `split r g b` / `rgbcomp r g b -out=rgb`; LRGB: `rgbcomp -lum=L rgb -out=lrgb`.
- Outputs: `savetif name -astro` (16-bit unless set32bits; -astro keeps the FITS orientation),
  `savejpg name 95`, `savepng name`. Prefer delivering via `save_output` from a FITS / TIFF.

## Pitfalls measured here
- `platesolve` with explicit centre coordinates is rejected by Siril 1.4.4 (every format): give the centre through
  the header (RA/DEC) and pass only `-focal=` / `-pixelsize=`.
- `-framing=max` on undithered frames can produce "different image sizes but no registration data, cannot stack":
  re-apply with `-framing=current` (same grid).
- Siril stores FITS bottom-up (ROWORDER BOTTOM-UP) while `view_image` shows them top-down like every viewer: a `crop`
  rectangle measured on the view may be mirrored vertically in Siril's coordinates - check the result after cropping.
- Values above 1 after SPCC (gains) are legal in 32-bit; tools that expect [0, 1] rescale silently - normalise first.
- Seestar S50 Pro bins 2x2 in some sessions: mixed binning in one dataset -> register at the finest grid.
