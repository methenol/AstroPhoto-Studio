---
name: external-tools
description: The restoration toolbox - for each restoration task (gradient, deconvolution, noise reduction, star separation, sharpening, super-resolution) the tools you have, with RC-Astro BlurXTerminator / NoiseXTerminator / StarXTerminator as the primary tools for deconvolution, noise reduction and star separation when licensed, and Siril, GraXpert, StarNet2 and Cosmic Clarity as the gradient tools and the alternatives - each one's method, options, how to run it correctly, its behaviour as measured in this studio, and how to QC its result. Read before every restoration step.
---
# The restoration toolbox

**Deconvolution, noise reduction and star separation: the RC-Astro tool runs first, every task, when licensed**
(BXT, NXT, SXT). Alternatives are run beside it on the same input and used only when the side-by-side at 1:1 and the
measurements show them better on this data - with the comparison shown. An RC-Astro result with a defect is a cause
to find (input above 1, settings, place in the chain, a defect already in the input), then a rerun - not a reason to
switch tools by assumption. Gradient removal, sharpening and super-resolution have no RC-Astro tool: choose among
the candidates by measurement. `status` lists what is installed and licensed. Siril's commands run in the `siril` session; the other
tools through `run_tool` (FITS in, FITS out with the input's header; the plate solution is kept except after
super-resolution).

## How to choose

1. Say what you want from the step on this image, and what would count as harm (lost faint signal, rings,
   changed star brightness, plastic noise, invented texture).
2. Pick the candidates whose method suits the data (the notes below).
3. Cut a representative 1:1 crop (`load`, `crop`, `save`) holding some object, some sky and stars; run the
   candidates and a couple of strengths on it - seconds each.
4. Compare each result **with its own input**: `compare_images` at 1:1, `star_analysis` (FWHM, elongation, ring
   dip), `diff_images` (what was removed or added, star flux kept), `image_stats` (noise).
5. Choose the one that gives the most of what you wanted with none of the harm. Then run it on the full frame and
   run the full visual QC again (full frame + 1:1 at the object, its edge, sky, a bright star, a corner). Any defect:
   back to the cause, rerun, QC again.

## Gradient / background
| candidate | method | suits | costs / watch |
|---|---|---|---|
| `subsky <degree>` | polynomial surface through sky samples | simple tilts (degree 1), smooth vignetting residue (2) | higher degrees ring on real fields and bend through large objects |
| `subsky -rbf -samples= -tolerance= -smooth=` | radial basis functions through samples | complex gradients with enough empty sky | samples landing on faint nebula remove it: lower `-tolerance`, check against the survey |
| `run_tool graxpert_bge` (smoothing 0 - 1, correction subtraction / division) | AI model of the background | fields with little empty sky; default smoothing 0.5 | low smoothing follows - and removes - large faint nebulosity |
| `run_tool survey_bge` (smoothing 0 - 1) | the narrowband sky survey says what is emission; the gradient is modelled on the image minus that | nebulae that fill the frame, where every other model has no sky to sample and removes nebula with the gradient | needs the plate solution and the network; refuses fields the survey does not cover (it says so). Measures only what the survey explains: compare galaxies and reflection nebulae with `graxpert_bge` |
| `seqsubsky <seq> 1` before stacking | plane per sub | gradients that change from sub to sub | only that case |
| nothing | | a flat background (`background_map` span within the noise) | removing a gradient that is not there removes signal |
Judge: `background_map` before / after; `diff_images` - the removed light must be smooth and must not have the
object's shape; the object's outskirts against `reference_image source=survey`.

## Deconvolution (linear data, after colour calibration)
BXT runs on every task (when licensed). Measure the stars first (`star_analysis`) so its result can be judged. The
Siril and GraXpert methods below are alternatives to compare beside BXT, never to use without that comparison.
| candidate | method | measured here / watch |
|---|---|---|
| **`run_tool bxt` - primary** (ss sharpen stars 0-1, sn sharpen nonstellar 0-1, ash halos, nsd 0 = automatic PSF; correct_only) | AI deconvolution trained on real optics; corrects aberrations across the field and sharpens stars and structure separately | **Run it on every task.** Linear, after gradient removal, input max <= 1 (`run_tool` refuses more: a value above 1 makes the CLI rescale the whole image - which dims it and clips cores, the most likely cause of the "clipped star cores" once measured here). Start at the tool's defaults, then try `sn` and `ss` on either side; compare at 1:1. Conserved star light in the measurements here when run on [0, 1] input; over-set: dark rims, worm texture - lower the strength, do not drop the tool. `correct_only` alone fixes aberrations without sharpening (an optional first pass before colour calibration), it is not the deconvolution. Check star hue at 1:1 against the input; a change there is a finding to trace (input, settings), not a reason to skip BXT. |
| `makepsf stars [-sym] -savepsf=psf.fit` then `rl -loadpsf=psf.fit -iters= [-mul] [-tv \| -fh] -alpha= [-gdstep=]` | Richardson-Lucy with the PSF measured from this image's stars | the default gradient-descent mode with its default step changed nothing measurable in 10 - 50 iterations; `-mul` (multiplicative) with 10 iterations and `-tv` tightened stars about 7 % with their light kept and noise up about 20 %, and pushed star cores above 1 (rescale before tools that expect [0, 1]). More iterations / weaker regularisation (higher alpha): sharper, then rings and noise. |
| `sb -loadpsf= -alpha= -iters=` | Split Bregman | sharper per iteration than RL; negative ringing round stars appeared at its defaults - check minima |
| `wiener -loadpsf= -alpha=` | Wiener filter | very sensitive to alpha; a wrong value destroys the image |
| `makepsf blind` / `manual` | PSF without stars / from optics | when stars are saturated or too few |
| `run_tool graxpert_deconv_obj` / `_stellar` (strength, psfsize = star FWHM px) | AI deconvolution, objects / stars model | the objects model conserved light but often changed little; the stars model changed star brightness by -55 % to +75 % and coloured star cores on several fields - if used, measure and report it |
| star-masked application | deconvolve, then blend with the original through a star or object mask (`pm`) | lets stars and object take different strengths |
| nothing | | undersampled or noisy data may gain nothing |
Judge: stars tighter and rounder, no dark ring in the radial profile, star light conserved (`diff_images`), fine
structure crisper at 1:1 with no worms or rims, noise not much higher.

## Noise reduction
Two moments: lightly on linear data (so later steps do not amplify the worst of it) and properly on the stretched
starless image (where what you see is what you get). NXT is the tool; the others are alternatives to compare beside it.
| candidate | method | measured here / watch |
|---|---|---|
| **`run_tool nxt` - primary** (`dn`, or `di` + `dc` - never `dn` with them) | AI, separate intensity and colour strengths; keeps structure better than the classical filters | **Run it on every task**, at least on the stretched starless image (strengths about 0.6 - 0.9, judged at 1:1); lightly (low `dn`) on linear data when the noise would be amplified by later steps. colour denoise belongs on the starless image - on a star layer it amplifies false colour. Needs a licence. |
| `denoise [-mod=] [-da3d \| -sos=n] [-vst] [-indep]` | Siril's NL-Bayes; `-mod` blends with the original | `-mod=0.8` took sky noise to roughly 1/4, `-da3d` a little further, both softening stars slightly: best on a starless image |
| `run_tool graxpert_denoise` (strength) | AI | above about 0.8 smears faint detail |
| `run_tool cc_denoise` (mode full / luminance, strength, color_strength) | AI | stretched data only |
| `epf`, `wavelet` + `wrecons`, `fmedian` | classical filters | light, targeted touches |
Judge at 1:1 in the sky and on the faintest real structure: grain down, structure kept, no worms, not plastic.
Low-frequency blotches that no denoiser removes mean the stretch asks more than the data has.

## Star separation
| candidate | measured here / watch |
|---|---|
| **`run_tool sxt` - primary** (stars=true, unscreen=false on linear data) | writes `<output>-stars.fit`; clean on nebulae that fill the frame. **Run it on every task**; StarNet may be compared beside it on the object at 1:1. Needs a licence. |
| `starnet [-stretch] [-upscale]` in Siril | Siril's own StarNet integration: `-stretch` for linear data; loads the starless result and writes `starless_<name>` and `starmask_<name>` (the stars). `-upscale` helps on very small stars. |
| `run_tool starnet` (linear, stride, stars_output) | the same network run directly |
| `run_tool cc_darkstar` | digs holes on noisy linear data; better after noise reduction |
StarNet can take faint nebulosity with the star wings on frame-filling objects. Under a very bright star every
remover leaves a smooth patch in the starless image; the star image holds the rest.
Judge at 1:1 on the object: no holes, smears or dark blotches where stars were; nebula detail identical; stars on
black in the star image; starless + stars adds back to the input on linear data.

## Sharpening and super-resolution (stretched data)
`unsharp`, `wavelet` / `wrecons`, `run_tool cc_sharpen` (mode Both / Stellar Only / Non-Stellar Only, amounts);
`run_tool cc_superres` (scale 2 - 4, only when the user asks; on the developed starless image, removes the plate
solution). Compare at 1:1 with the input: real edges crisper, no invented texture, no tile seams.

## Facts about the tools
- AI tools work in tiles: look for seams in flat sky at 1:1 after each.
- Run tools on data in [0, 1]; values above 1 (after colour calibration, after `rl -mul`) make the RC-Astro tools
  rescale the whole image.
- RC-Astro: an option equal to the tool's own default is not written on the command line; the result's
  `effective_parameters` lists what ran, `warnings` what went wrong ("all denoise strengths are zero ...").
- Cosmic Clarity sharpen / denoise / super-resolution expect stretched data (on linear data they change flux);
  DarkStar and satellite take linear data. `cc_satellite` repaints trails: prefer stack rejection.
- A plate solve may flip the image: never compare or combine a file from before it with one from after.
- A tool that is not licensed or installed is reported as such (quote `status`); use the best alternative with the
  same QC and say so. A tool that fails is not "unavailable": read the error, fix input or options, rerun.
