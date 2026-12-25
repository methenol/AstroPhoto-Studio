---
name: stretching-finishing
description: The craft of developing a linear image into a finished picture with Siril - what the development has to achieve, the principles experienced processors work by, the whole toolbox (every Siril stretch, contrast, colour, mask, star and level tool, with how each behaves and what it costs, as measured in this studio), how to explore and compare developments, and one worked example. Knowledge to reason with, not a recipe. Read in full before developing.
---
# Developing the picture (Siril)

You have a linear image (usually a starless image and a star image). What you make of it is your decision. This
skill gives you what an experienced processor knows: what to aim for, what each tool does to the data, what goes
wrong and why. It does not tell you which tool or setting this picture needs - you find that by trying candidates
on this data and looking.

## What the development has to achieve

- **Depth in the object**: faint outskirts lifted out of the sky, mid-tones full, the brightest parts still showing
  structure and colour.
- **Contrast and colour at moderate brightness.** Impact comes from tonal separation and colour inside the object,
  not from its absolute brightness. A filament or galaxy disc at 0.4 - 0.6 with deep colour and visible inner
  structure looks rich; pushed to 0.9 it is pale, flat and blown out.
- **A sky that is dark, neutral and quiet**: published pictures sit at about 0.08 - 0.11 (lower reads harsh and
  hides faint signal, higher reads washed), channels equal, noise not lifted into blotches.
- **Stars that serve the object**: present all over the field, small, coloured, the bright ones not blown into
  discs - never missing, never the main thing.
- **Nothing clipped that matters**: almost nothing at 0, only star cores near 1.

## Principles

1. **Two failures bound the work.** *Blown out*: bright parts pale or white, structure gone, neon colour, blotchy
   sky - from too much stretch. *Under-developed*: a dim grey trace under the stars - from stopping at the stretch.
   After every operation look at the brightest part of the object at 1:1 (structure? colour?) and at the sky.
2. **The stretch is the foundation, not the picture.** A sound stretch looks flat and a little grey. Depth comes
   afterwards from local contrast, colour and the black point. Reaching for more stretch to get impact is the
   classic mistake.
3. **Different things need different curves.** That is why stars are separated: the object takes a strong
   development, the stars a gentle one that keeps them small, and they are combined afterwards. One curve for both
   gives bloated stars over a dim object.
4. **Protect the sky.** Contrast and colour operations amplify noise; apply them through a mask that is 0 on the
   sky and 1 on the object. A mask limits where an operation acts - it never removes colour or light.
5. **Noise first, then enhancement.** Reduce noise before the steps that amplify it; never after, as a cover-up.
6. **Small moves, looked at.** One operation, save under a new name, look (full frame and 1:1), compare with the
   version before. Reload the earlier file to try another value - never stack trials.
7. **Compare developments, do not guess.** Make two or three candidate stretches of the same data, look at them
   side by side (`compare_images`), carry the best one forward. The same for contrast strength, saturation, star
   prominence.
8. **The data sets the ceiling.** A short, noisy stack cannot take what a deep one can: it wants a gentler
   stretch, more noise reduction, and honesty in the summary.

## Reading the data before you choose

`image_stats` (its `levels` block), `histogram`, and your eyes on a `stretch=stf` view tell you:
- **The pedestal**: `levels.black_point_without_clipping` and how far the sky sits above it.
- **How strong the object is**: `levels.above_sky_in_noise_sigmas` - p99.9 at 10 sigmas is a faint object on a
  noisy stack; at hundreds it is a bright one.
- **Dynamic range**: is there a core thousands of times brighter than the faint parts (`p99.99` near 1 while the
  body is near the sky)? Then highlights need protecting.
- **How much of the frame the object fills**: a frame-filling object has no empty sky for a "sky at 0.10" rule to
  hold on to, and a median-based stretch behaves differently on it.
- **Channel balance**: the three sky medians; narrowband data's channel signals.
These decide which stretch family suits, how hard it can be pushed, and whether you need highlight protection.

## The toolbox

Exact syntax of every command: `reference/siril-commands-1.4.md`. Behaviours below were measured in this studio.

### Black point, levels
| command | what it does | know |
|---|---|---|
| `linstretch -BP=<v>` | subtracts v and rescales to 1 | removing the pedestal before a zero-based stretch; the final black point. `[channels]` limits it to R, G, B: levelling the channels' sky. Clips what is below v. |
| `mtf <lo> <mid> <hi>` | midtones transfer function | to move a level x to y: mid = x (y - 1) / (2 x y - x - y). Lifts or lowers mid-tones without clipping. |
| `offset`, `pm` with constants | add / subtract | per-channel sky levelling via `split`, `pm "$r$ - c"`, `rgbcomp` |

### Stretches (all are candidates; they differ in where they put contrast)
| stretch | character | know |
|---|---|---|
| `ght -D= -B= -SP= -LP= -HP=` (generalised hyperbolic) | the most controllable: steepest at SP, B sets how concentrated, LP / HP keep shadows / highlights linear | Maps 0 to 0: **remove the pedestal first**, or it stretches empty range and the object stays at sky level. SP just above the sky (sky + a few sigmas) puts the contrast where faint signal begins; SP at or below the sky lifts only noise. D 0 - 10: about 1.5x in sky level per 0.5. HP below 1 protects a bright core but darkens everything else for the same D. Several gentle passes (each with its own SP) give finer control than one hard one. `-human` / `-even` keep hue (luminance stretch); `-independent` per channel; `-sat` stretches saturation. |
| `autoghs [-linked] k D [-b= -hp= -lp=]` | GHS with SP = median + k sigma | its defaults (b 13, hp 0.7) are very concentrated; needs the pedestal removed |
| `asinh [-human] <stretch> [offset]` | lifts faint parts, keeps colour ratios | low contrast in the faint end; gentle on stars; a good base for bright objects |
| `modasinh -D= -SP= -LP= -HP=` | arcsinh with GHS's control points | |
| `autostretch [-linked] [shadows] [target]` | Siril's auto-stretch (the screen stretch made permanent) | `-linked -2.8 0.10` puts the sky at 0.10; flat, safe base. Unlinked alters the colour balance. |
| `pyscript Statistical_Stretch.py -median <t> -sigma 5 -linked [-boost b] [-hdr -hdramount a -hdrknee k]` | sets its own black point, pins the **median** at t, optional contrast boost and highlight roll-off | Because it pins the median, on a small or faint object the sky lands at t and the object stays modest (measured: p99.9 about 0.3) - which is a sound foundation, not a fault. `-boost` adds contrast (0.2 - 0.5; more blows out). A frame-filling object needs a higher target (the script's default is 0.25). |
| `run_tool hms` (VeraLux HyperMetric Stretch; `sky` target level, `protect` highlight protection) | stretches the lightness and keeps each pixel's channel ratios, converging to white only near the top; the strength, black and white point are found from the data | Give it the linear starless image. It levels the channels' sky itself; no pedestal step, no trials for the strength. Holds colour in bright cores, where per-channel curves lose it. The object looks a little grey at first because the sky's grey is still in every pixel: `own_colour` next. |
**Bright parts losing their colour is the stretch, not the data.** A curve applied to R, G and B separately pushes all
three towards 1 wherever it is bright: M 42 kept 7 % and M 31 5 - 10 % of their own saturation that way, and no later
saturation step brings back a hue that is gone. Compare candidates with
`quality_report path=<stretched> linear=<the linear image>` -> `subject_colour`: the share of the data's colour still shown.
Finding a strength by hand: do not step through values. Two trials either side of the sky target, interpolate, done;
if five trials have not settled it, the method or the pedestal is wrong, not the value.
Measured on the same data: a hard two-pass GHS that put the object's bright parts at 0.9 was rejected by the owner
as blown out; a moderate stretch (object 0.3 - 0.6) followed by local contrast, saturation and a black point was
accepted. Any of these stretches can reach that foundation; how you get there is yours to find.

### Noise reduction (after the stretch)
**`run_tool nxt` on the stretched starless image is the noise-reduction step** (when licensed; `di` + `dc`, about
0.6 - 0.9, chosen at 1:1). Alternatives to compare beside it, never to use without that comparison: `denoise
-mod=<0-1> [-da3d | -sos=n] [-vst]` (Siril's NL-Bayes; measured: sky noise to about 1/4 with `-mod=0.8`, a little more
with `-da3d`, at a small cost in star sharpness), `run_tool graxpert_denoise`, `run_tool cc_denoise`; `epf`
(edge-preserving filter) for a final light touch.
Compare at 1:1 in the sky and on the faintest structure: grain down, structure kept, no worms, not plastic.

### Masks (pixel math)
- Brightness (range) mask: `pm "min(max(($img$ - <low>) / <high - low>, 0), 1)"`, then `gauss <sigma>`, `save mask`.
  low a little above the sky (sky + ~3 sigma), high in the object's bright body. Look at it before using it.
- Blend through it: `pm "$base$ + <k> * $mask$ * ($processed$ - $base$)"`.
- `pm` needs every image the same size **and channel count**: a mask made from a colour image is a colour mask; a
  mono one must be made three-channel (`rgbcomp m m m -out=mask`).
- Inverted: `~$mask$`. A star mask: the stretched star image itself.

### Contrast and detail
| command | what it does | know |
|---|---|---|
| `clahe <clip> <tiles>` | local contrast (adaptive histogram equalisation) | second argument = **number of tiles** across the image: few tiles = large-scale contrast, many = fine. Clip limit about 1.5 - 2. Full strength is harsh: blend through the mask at 0.2 - 0.4. Two scales in turn (large, then fine) give depth. Too much: halos round bright regions, noise up. |
| `wavelet <n> <type>` + `wrecons c1 ... cn` | multiscale: boost or damp each scale separately | c > 1 sharpens that scale, < 1 smooths it; the first scales are mostly noise |
| `unsharp <sigma> <amount>` | unsharp mask | small amounts, through the mask |
| a second, gentle `ght` with SP inside the object and LP at the sky | tonal contrast in the object's body | this is a stretch: watch the highlights |
| `run_tool cc_sharpen` | AI sharpening of stellar / non-stellar detail | on stretched data; compare at 1:1 for invented texture |

### Colour
| command | what it does | know |
|---|---|---|
| `ght -sat -D=<d> -B=0 -SP=0` | stretches saturation: grey gains most, saturated pixels are compressed | nothing clips; the gentlest way to strong colour; d about 1 - 1.5 raises a subject's saturation by roughly half |
| `run_tool own_colour` (`linear` = the linear starless image, `amount`) | raises saturation until the object's bright part is as colourful as the linear data (amount 1), under a sky mask, no channel driven to its ceiling | a measured amount instead of a guess: the place to start, `amount` above 1 only as a stated choice. Refuses when the data hold no colour above their noise. Use it after `hms` and after a palette |
| `run_tool ha_leak` (linear dual-band image, after SPCC and before the stretch) | takes the Ha that the sensor's green and blue filters let through out of G and B, by SPCC's own sensor curves | for the palettes that recolour Ha and OIII (foraxx, sho, ...); then `palette` with `ha_leak_removed` true, or its 0.3 of the stretched red is taken out on top |
| `satu <amount> [bg_factor [hue]]` | linear saturation gain, optionally only above a brightness threshold, optionally one hue range | simple; on faint subjects its threshold leaves them grey (use bg_factor 0 and a mask instead) |
| `rmgreen [type] [amount]` | removes green excess (SCNR) | broadband OSC casts; never on a palette with signal in green |
| palettes for narrowband | `split` / `pm` / `rgbcomp` | skill `narrowband-color`; can be composed on linear or stretched data - try which keeps the weak line better |
| `ccm`, per-channel `mtf` / `linstretch` | colour grading | to correct, stated in the summary |
Saturation after the object is at moderate brightness gives deep colour; saturation on an over-bright object gives
neon. The sky's channel levels must be equal before saturating, or the sky takes a tint.

### Bright cores (large dynamic range)
Options: highlight protection in the stretch (`ght -HP=`, Statistical Stretch `-hdr`); a second development made
for the core and blended into the burnt-out region through a soft mask of that region. For a blend, check before
blending that the core version is about as bright as the main version where the mask begins - a much darker core
version puts a grey disc inside a bright ring (tone inversion; measured here). Short-exposure data of the same
target, when the dataset has it, is the best source for the core.

### Stars
| operation | command | know |
|---|---|---|
| stretch the linear star image | `mtf 0 <m> 1` (m = 1 / (3^a + 1): a 3 -> 0.0357, 4 -> 0.0122, 5 -> 0.0041, 6 -> 0.0014) or any stretch | higher a = more and brighter stars. The star image has a black background, so no pedestal step. |
| colour | `satu` on the star layer | broadband stars should show blue-white to orange |
| dual-band magenta stars | `neg`, `rmgreen 0`, `neg` on the star layer | removes magenta without touching the object |
| recombine | `pm "~(~$starless$ * ~$stars$)"` (screen) | never clips; addition `$a$ + $b$` is exact for linear layers and clips on stretched ones |
| reduce stars on the recombined picture | `pm "~((~mtf(~<v>, $full$) / ~mtf(~<v>, $starless$)) * ~$starless$)"` | the community star-reduction formula; v 0.5 = none, 0.3 moderate, 0.2 strong |
| halos / purple fringes | `unpurple -starmask -blue=<b> -thresh=<t>` | |
| saturated cores | `unclipstars` (linear) | |
The balance is a judgement: make two or three versions and look at the whole frame. Compare with a stretched view
of the star image to see that the field's stars are all still there. Do not denoise, sharpen or super-resolve the
star layer.

### Geometry and output
`crop x y w h` (x, y = top-left as `view_image` shows the picture, full-size pixels), `resample <factor>
-interp=lanczos4` (overshoots slightly above 1 on stars: `min($x$, 1)` before a screen blend), `rotate`, `mirrorx`.
Orientation in quarter turns (to the way the object is usually shown: skill `reference-imagery`, Orientation):
`rotate_image rotation=0|90|180|270` (exact, keeps the plate solution, 0 = back as shot) or `save_output rotation=`;
Siril `rotate` is for other angles and interpolates.
Super-resolution (`run_tool cc_superres`), when the user asks: on the developed starless image, with the star layer
resampled to match and recombined afterwards - on a picture containing stars the network invents star detail.

File names: letters, digits, `_`, `-` only; a dot in a base name makes `load` fail.

## A worked example (one development that produced an accepted picture)

For orientation only - it shows the kind of chain that works and the size of each move, on a faint dual-band
nebula with a rich star field. Another object, or deeper data, will want other choices.

1. Sky channels levelled on the linear starless image.
2. `pyscript Statistical_Stretch.py -median 0.09 -sigma 5 -linked -boost 0.35` -> sky 0.09, object p99.9 0.36.
3. Noise reduction on the result (sky noise roughly halved; filaments kept).
4. HOO palette composed by `split` / `pm` / `rgbcomp`.
5. Range mask: low = sky + 0.02, high about the object's bright body, `gauss 8`.
6. `clahe 1.5 <long side / 150>` blended 0.35 x mask, then `clahe 1.5 <long side / 40>` the same way.
7. `ght -sat -D=1.19 -B=0 -SP=0`, blended through the mask.
8. Stars: `mtf 0 0.004098 1`, then `neg`, `rmgreen 0`, `neg`.
9. Screen recombination; star reduction with v = 0.4; `unpurple -starmask -blue=0.6 -thresh=0.4`.
10. `linstretch -BP=` at (sky - 2.8 x the stretched image's sky noise before denoising), then `mtf` to bring the sky
    back to 0.10 - this pair gave the picture its contrast against the sky.
What made it work was not any one value: a moderate stretch, then contrast and colour under a mask, stars developed
apart, and a black point at the end.

## What a look tells you

| the picture shows | usual cause | where to look |
|---|---|---|
| bright parts pale but not clipped; dust and core the same cream | a per-channel stretch bleached them | the stretch: one that keeps the channel ratios; `quality_report linear=` measures it |
| bright parts pale / white, structure gone, neon colour | over-stretched | the stretch: less of it, highlight protection; never a second stretch on top |
| blotchy, mottled sky | noise stretched too far, or contrast / saturation reached the sky | the stretch, noise reduction, the mask's low edge |
| object dim under the stars | development stopped at the stretch; one curve for stars and object | contrast, colour, black point, star balance |
| flat, no depth inside the object | no local contrast | contrast tools |
| pale, pink-grey nebula | no palette, or no saturation | palette, colour |
| grey, washed, low contrast overall | no black point, sky too high | levels |
| black sky, faint parts cut off | black point too high | levels |
| coloured sky | channel sky levels differ | level the channels before colour work |
| white burnt core | no highlight protection | bright cores |
| grey disc / dark ring in a bright region | tone inversion from a blend, or local contrast too strong | bright cores, contrast strength |
| halos round bright regions | local contrast too strong | contrast strength |
| magenta stars | dual-band star colour | stars |
| no stars / hard dominating star field | star stretch or reduction out of balance | stars |
| dark rings round stars | deconvolution too strong, or star-removal residue | restoration, not here |
| soft, blobby detail at 1:1 | upsampling beyond the data | say so; deliver the scale the user asked for |
