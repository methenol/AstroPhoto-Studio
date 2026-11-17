---
name: external-tools
description: The AI and external tools in the container - GraXpert (background extraction, denoise, deconvolution), StarNet2 and StarXTerminator (star removal), BlurXTerminator and NoiseXTerminator (RC-Astro), Cosmic Clarity (sharpen, denoise, super-resolution, DarkStar, satellite trails) - what each is for, linear vs stretched input, run_tool options, and pitfalls. Use before running any of them.
---
# External tools (run_tool)

`status` says what is installed and licensed. Every tool takes a FITS and writes a FITS with the input's
header. Run them through `run_tool` (job queue). When running by hand in bash (quick tests only), RC-Astro and the
GPU tools need `LD_LIBRARY_PATH=$TOOL_LD_LIBRARY_PATH`, and RC-Astro's licence needs `HOME` and `USER=astrophoto`
exactly as the server's (already the case in your shell).

| tool | input | use for | key options |
|---|---|---|---|
| graxpert_bge | linear | gradient / light pollution removal (AI) | smoothing 0-1 (0.5 default; higher = smoother model), correction subtraction (LP) / division (vignetting) |
| graxpert_denoise | linear or stretched | noise reduction | strength 0-1 (0.5; above 0.7 smears faint detail) |
| graxpert_deconv_obj / _stellar | linear | deconvolution of nebula / stars | strength 0-1, psfsize = star FWHM in px (measure with image_stats) |
| bxt | linear, after colour calibration (correct_only before) | deconvolution: stars + nonstellar | ss 0.2-0.4, sn 0.4-0.7 (lower on noisy data), ash 0, nsd 0 (auto PSF), correct_only=true (fix aberrations only) |
| nxt | linear (gentle) or stretched | noise reduction | either `dn` 0.5-0.9 (one strength; linear lower) or `di` intensity + `dc` colour (0.9) separately - never `dn` with `di`/`dc`; `it` 2 |
| sxt | linear or stretched | star removal | stars=true (writes the stars image), unscreen=false on linear |
| starnet | linear (linear=true) or stretched in [0,1] | star removal | stride 256, stars_output=<path> writes stars = input - starless |
| cc_sharpen | stretched | sharpening (stellar / non-stellar) | mode Both / Stellar Only / Non-Stellar Only, stellar_amount, nonstellar_amount (0.5) |
| cc_denoise | stretched | noise reduction | mode full / luminance, strength, color_strength |
| cc_superres | stretched | 2x / 3x / 4x upscaling | scale |
| cc_darkstar | linear or stretched | star removal | mode additive / unscreen |
| cc_satellite | linear stack | satellite trail removal | (cli list) - it repaints trails: prefer stack rejection; check the result for flat fills |

RC-Astro flags: an option equal to the tool's own default (NXT `dn` / `di` / `dc` 0.9, BXT `ss` / `sn` 0.5 ...) is not written
on the command line - the tool applies that same default. The result's `flags` therefore lists only non-default values;
`effective_parameters` lists every value the tool used. An omitted at-default flag is not a dropped option.

## Order and rules of thumb
- Gradient removal first on the cropped linear stack (before colour calibration and deconvolution).
- BXT: `correct_only=true` before SPCC, full sharpen after; stars and nonstellar sharpening read the noise level -
  lower on short integrations. Over-deconvolution shows as dark rings and "crunchy" worms: back off.
- Denoise: linear denoise lightly (dn ~0.5-0.7), a second pass on the stretched starless image if needed.
- Star removal on linear data keeps star colour (stars = linear - starless, then stretch stars separately).
- Cosmic Clarity tools expect stretched data (except DarkStar / satellite): run them after the stretch.
- AI tools work in tiles: check tile seams at 1:1 in flat sky; GraXpert / CC are reflect-padded by the studio.
- A tool that refuses (not licensed: exit 77, not installed) is reported in the job error - tell the user, use the
  next tool only if the user's settings allow it (the pipeline's `auto` chain documents the fallbacks).
- Star photometry: deconvolution may move a star's light inward, never delete it - compare star brightness before /
  after (image_stats on a crop round a star, or the pipeline's restore_meta star_photometry).
