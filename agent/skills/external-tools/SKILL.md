---
name: external-tools
description: The restoration toolbox - for each restoration task (gradient, deconvolution, noise reduction, star separation, sharpening, super-resolution) every candidate you have, Siril's own commands first and then the tools Siril drives (GraXpert, StarNet2, RC-Astro, Cosmic Clarity), with each one's method, what it is good at, what it costs, its options, and its behaviour as measured in this studio - and how to compare candidates on a crop. No candidate is the default. Read before choosing a tool for any restoration step.
---
# The restoration toolbox

For each task below there are several ways to do it. None is "the" way: the right one depends on this data
(sampling, noise, how the object fills the frame, how dense the stars are) and you find it by reasoning and by
trying. `status` lists what is installed and licensed. Siril's commands run in the `siril` session; the other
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
5. Choose the one that gives the most of what you wanted with none of the harm. "None of them" is a valid result:
   an optional step that does not help is skipped. Then run the choice on the full frame and check it once more.

## Gradient / background
| candidate | method | suits | costs / watch |
|---|---|---|---|
| `subsky <degree>` | polynomial surface through sky samples | simple tilts (degree 1), smooth vignetting residue (2) | higher degrees ring on real fields and bend through large objects |
| `subsky -rbf -samples= -tolerance= -smooth=` | radial basis functions through samples | complex gradients with enough empty sky | samples landing on faint nebula remove it: lower `-tolerance`, check against the survey |
| `run_tool graxpert_bge` (smoothing 0 - 1, correction subtraction / division) | AI model of the background | fields with little empty sky; default smoothing 0.5 | low smoothing follows - and removes - large faint nebulosity |
| `seqsubsky <seq> 1` before stacking | plane per sub | gradients that change from sub to sub | only that case |
| nothing | | a flat background (`background_map` span within the noise) | removing a gradient that is not there removes signal |
Judge: `background_map` before / after; `diff_images` - the removed light must be smooth and must not have the
object's shape; the object's outskirts against `reference_image source=survey`.

## Deconvolution (linear data, after colour calibration)
Whether to deconvolve at all is the first question: it needs signal (it amplifies noise) and it is most useful
where blur, not sampling, limits detail. Measure the stars first (`star_analysis`).
| candidate | method | measured here / watch |
|---|---|---|
| `makepsf stars [-sym] -savepsf=psf.fit` then `rl -loadpsf=psf.fit -iters= [-mul] [-tv \| -fh] -alpha= [-gdstep=]` | Richardson-Lucy with the PSF measured from this image's stars | the default gradient-descent mode with its default step changed nothing measurable in 10 - 50 iterations; `-mul` (multiplicative) with 10 iterations and `-tv` tightened stars about 7 % with their light kept and noise up about 20 %, and pushed star cores above 1 (rescale before tools that expect [0, 1]). More iterations / weaker regularisation (higher alpha): sharper, then rings and noise. |
| `sb -loadpsf= -alpha= -iters=` | Split Bregman | sharper per iteration than RL; negative ringing round stars appeared at its defaults - check minima |
| `wiener -loadpsf= -alpha=` | Wiener filter | very sensitive to alpha; a wrong value destroys the image |
| `makepsf blind` / `manual` | PSF without stars / from optics | when stars are saturated or too few |
| `run_tool bxt` (ss stars, sn nonstellar, nsd 0 = automatic PSF, correct_only) | AI deconvolution; `correct_only` fixes optical aberrations (elongated corner stars) without sharpening | conserved star light in every measurement here; over-set: dark rims, worm texture. `correct_only` belongs before colour calibration. Needs a licence. |
| `run_tool graxpert_deconv_obj` / `_stellar` (strength, psfsize = star FWHM px) | AI deconvolution, objects / stars model | the objects model conserved light but often changed little; the stars model changed star brightness by -55 % to +75 % and coloured star cores on several fields - if used, measure and report it |
| star-masked application | deconvolve, then blend with the original through a star or object mask (`pm`) | lets stars and object take different strengths |
| nothing | | undersampled or noisy data may gain nothing |
Judge: stars tighter and rounder, no dark ring in the radial profile, star light conserved (`diff_images`), fine
structure crisper at 1:1 with no worms or rims, noise not much higher.

## Noise reduction
Two moments: lightly on linear data (so later steps do not amplify the worst of it) and properly on the stretched
starless image (where what you see is what you get). Either may be skipped if the data does not need it.
| candidate | method | measured here / watch |
|---|---|---|
| `denoise [-mod=] [-da3d \| -sos=n] [-vst] [-indep]` | Siril's NL-Bayes; `-mod` blends with the original | `-mod=0.8` took sky noise to roughly 1/4, `-da3d` a little further, both softening stars slightly: best on a starless image |
| `run_tool graxpert_denoise` (strength) | AI | above about 0.8 smears faint detail |
| `run_tool nxt` (`dn`, or `di` + `dc` - never `dn` with them) | AI, separate intensity and colour strengths | colour denoise belongs on the starless image - on a star layer it amplifies false colour. Needs a licence. |
| `run_tool cc_denoise` (mode full / luminance, strength, color_strength) | AI | stretched data only |
| `epf`, `wavelet` + `wrecons`, `fmedian` | classical filters | light, targeted touches |
Judge at 1:1 in the sky and on the faintest real structure: grain down, structure kept, no worms, not plastic.
Low-frequency blotches that no denoiser removes mean the stretch asks more than the data has.

## Star separation
| candidate | measured here / watch |
|---|---|
| `starnet [-stretch] [-upscale]` in Siril | Siril's own StarNet integration: `-stretch` for linear data; loads the starless result and writes `starless_<name>` and `starmask_<name>` (the stars). `-upscale` helps on very small stars. |
| `run_tool starnet` (linear, stride, stars_output) | the same network run directly |
| `run_tool sxt` (stars=true, unscreen=false on linear data) | writes `<output>-stars.fit`; clean on nebulae that fill the frame. Needs a licence. |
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
- A tool that is not licensed or installed is reported as such; choose among the rest and say so.
