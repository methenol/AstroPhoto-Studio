---
name: community-scripts
description: Using the Siril community scripts (siril-scripts repository) headless, and the studio's own VeraLux_ImageMM.py (the pipeline's multi-frame ImageMM restoration of your registered subs, via pyscript) - what the notable preprocessing / processing / stretch / colour scripts do, how to run Python scripts with pyscript and .ssf scripts through siril_run, which need a GUI, and how to install more. Use when a community method fits a step better than built-in commands.
---
# Siril community scripts

Repository (installed, patched by the studio): `~/.local/share/siril-scripts/` - `siril_scripts action=list|search|show`.
Your own installed scripts: `<workspace>/scripts/` (`siril_scripts action=install url=...`).

## Running them
- **.ssf** (Siril command scripts, e.g. `preprocessing/OSC_Preprocessing_WithoutDBF.ssf`): they assume a folder layout
  (`lights/ darks/ flats/ biases/` under the cwd) and fixed names. Read the file, adapt the paths, run the lines with
  `siril_run` (cwd = a work folder holding the frames in that layout - symlinked there with `stage_lights` / bash).
- **.py** (sirilpy scripts): `pyscript <name or path> <args>` inside a `siril_run` script, after `load <image>` when the
  script works on the loaded image, then `save <out>`. Siril creates its Python venv on first use.
  Many have a Qt GUI and only run headless when they parse command-line arguments: `siril_scripts action=show` lists
  their argparse options and whether they have GUI code. A GUI-only script cannot run here ("Which scripts run here").
- A failing pyscript does not fail the Siril run: check the log tail for the script's own output.

## The studio's own: VeraLux ImageMM (the pipeline's multi-frame restoration)
**When:** only when the user asks for it, or as the one alternative deconvolution you compare *after* a first
finished picture exists. It is long, and its trial is a `-region=` window, never the full field first. Two gates
before its output is used: it was given `-raw=` (otherwise saturated star cores are treated as data), and its JSON
says `converged: true`. It needs the stack on the reference framing (`seqapplyreg -framing=current`, `stack` without
`-maximize`): with a `-maximize` canvas it stops with a placement residual. One failed attempt = drop it and say so.

`<workspace>/scripts/VeraLux_ImageMM.py` (shipped; `siril_scripts action=show path=VeraLux_ImageMM.py` prints its usage)
runs the pipeline's ImageMM stage - VeraLux ImageMM with the pipeline's measured fixes and defaults (Sukurdeep et al.
2025: the registered *subs* restored jointly, a PSF and noise model per frame) - on a sequence you made in Siril. It runs
in the studio's Python (torch, GPU; `status` -> imagemm), Siril does its preparation. Heavy: always through `siril_run`:
```
cd <work folder>
pyscript <workspace>/scripts/VeraLux_ImageMM.py pp_light -stack=stack.fit -raw=light -out=imagemm.fit
```
- `pp_light`: the calibrated FITS sequence whose `.seq` holds the registration (`register pp_light` writes it there,
  `-2pass` too); its selected frames are used. RGB (`calibrate -debayer`) or CFA: then `-drizzle -pixfrac= -kernel=`
  exactly as you stacked (`-scale=` too), otherwise the frames are debayered.
- `-stack=`: the linear, **uncropped** stack of that registration (`-framing=max` or the default reference framing);
  the output lands on its pixel grid with its WCS, matched to its photometric scale. Crop after ImageMM.
- `-raw=light`: the raw frames' sequence (`convert`, same numbers) - saturated pixels are measured on them. Without it
  saturation is not measured (the log says so) unless you give `-saturation=<level>`.
- Settings: any pipeline `imagemm_<name>` as `-<name>=<value>` (`-iterations=`, `-r=2` super-resolution,
  `-lower_bound=`, `-latent_sigma=` ...); `-objects_only` when the stars will come from another tool; `-device=`.
- Trials on a window first: `-region=x,y,w,h` (stack pixels). The PSF is then measured on that window's stars only -
  choose a window with many unsaturated stars, or the kernels' wings are noisy.
- Result: `<out>` (`.fit` added when you give no extension) + `<out>.json` (frames used / skipped and why, PSF,
  iterations, saturation, placement residual). Progress: `<out>.log`, written while it runs - Siril shows a pyscript's
  output only when the script has ended, so read the log (`read` / `tail`) while you `wait_job`. The Siril log ends with
  `ImageMM: wrote ...` or `ImageMM failed: <reason>` - check it, a failed pyscript does not fail siril_run.
- A full field of a large set at 2x is long (hours: Siril's preparation, the engine's per-frame statistics / PSFs,
  then up to 150 iterations over every frame): try settings on a `-region=` first.
- Its output replaces the stack *and* the deconvolution: continue (crop, gradient, colour, noise, stars) on it; do not
  deconvolve it again. Compare it with the stack (`star_analysis`, `diff_images`: star flux kept, no rings).

## Which scripts run here
`siril_scripts action=show path=<script>` lists a script's command-line arguments and whether it has window code.
A script with a window and no command-line mode **cannot run headless** - do not try to drive it, and do not port
its maths to Python: use the Siril commands in the skills instead.
- **Run headless (command-line arguments)**: `Statistical_Stretch.py` (`-median -sigma -linked -boost -hdr
  -hdramount -hdrknee`), `AutoBGE.py`, `AutoGradientRemoval.py`, `GraXpert-AI.py`, `JR_DarkStructureEnhance.py`,
  the Cosmic Clarity and RC-Astro wrappers (prefer `run_tool`), `GaiaGlowSubtraction.py`,
  `utility/Autocrop.py`. Check the arguments with `action=show` before the first use.
- **Windowed, but the studio runs them for you** through `run_tool`: `VeraLux_HyperMetric_Stretch.py` = `hms`;
  `Hubble_Palette_from_Dual-Band_OSC.py` = `palette` with a named `formula`; `NarrowbandNormalization.py` = `palette` with
  `palette=nbn`, and its normalisation inside every other remapped palette.
- **Window only** (not usable here): `HOComposer.py`, `NB_2_RGB.py`, `PalettePicker.py`, `DSA-Star_Reduction.py`, `ER-Bill_Star_Reduction.py`,
  `ContinuumSubtraction.py`, `AstroColorMixer.py`, the rest of the `VeraLux/` suite. Palettes: skill `narrowband-color`; star
  size: the star tools in `stretching-finishing`.
- **Preprocessing `.ssf`** (`OSC_Preprocessing*.ssf`, `Mono_Preprocessing*.ssf`, `Seestar_Preprocessing.ssf`): they
  assume `lights/ darks/ flats/ biases/` under the cwd; the procedure in `siril-commands` is the same chain adapted
  to this studio's read-only library.
- **Forbidden** (synthetic light): `utility/Patch_Inpainting_Tool.py`, `utility/StarSpikes_Generator.py`,
  `utility/Diffraction_Spike_Overlay.py`, Siril `synthstar`.
- A script's effect is judged like any step: `compare_images` before / after at full frame and 1:1; keep it only if
  the picture is better.

## Installing more
`siril_scripts action=install url=<raw .py/.ssf URL or git repo>`; read it (`action=show`) before running; keep
what proved useful and note it in a skill. Python packages a script needs go into Siril's venv:
`~/.local/share/siril/venv/bin/pip install <pkg>` (bash) - say what you installed.
