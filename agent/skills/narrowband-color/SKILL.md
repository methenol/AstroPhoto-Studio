---
name: narrowband-color
description: Colour, from calibration to the finished look - SPCC / PCC for broadband, narrowband-mode SPCC for dual-band OSC filters, extracting H-alpha and OIII, composing palettes in Siril pixel math (HOO, variants, SHO from mono filters), balancing a weak OIII, mono LRGB / SHO combination, star colour, and judging colour. Use when calibrating colour and when composing a palette or developing colour.
---
# Colour

Two separate jobs: **calibrate** (on linear data: make the colours true) and **develop** (make the true
colours visible). A calibrated image looks pale until it is developed; that is normal and not a reason to stop.

## Calibration (linear, after the plate solve)

**Broadband OSC / RGB**
```
spcc "-oscsensor=<name>" "-oscfilter=<name>" "-whiteref=Average Spiral Galaxy"
```
- Names from Siril's database: `spcc_list oscsensor`, `spcc_list oscfilter` (mono: `-monosensor=`, `-rfilter=` ...).
  The sensor is the one the headers identify (`inspect_dataset` -> `sensor_for_spcc`); never pick an entry because a
  device name looks similar. Not identifiable or not in the database -> `pcc`, and say so.
- Check: `image_stats` sky colour ratios within 5 % of 1; `star_analysis` star colours spread from blue-white to
  orange. An all-white star field means clipped or over-stretched stars, not a calibration fault.
- Green excess after calibration on broadband OSC: `rmgreen 0` on the stretched starless (never on palettes that
  carry signal in green).

**Dual-band OSC** (one filter passing H-alpha and OIII). Whether the filter is one is `dual_band_filter` in
`inspect_dataset` / `stage_lights`, never a guess from its name or from a red nebula: UV/IR-cut filters (`IRCUT`,
`Astro`) are broadband, and a palette on them is false colour - they get the broadband route below and their own colour.
```
spcc "-oscsensor=<name>" "-oscfilter=<database entry of this filter>"            # when the database has the filter
spcc "-oscsensor=<name>" -narrowband -rwl=656.28 -rbw=<Ha width nm> -gwl=500.7 -gbw=<OIII width nm> -bwl=500.7 -bbw=<OIII width nm>
```
Use the database entry only when it is this very filter - a similar name from the same maker is a different
filter; otherwise the second form. The band widths are the filter's published ones (look them up; do not guess). What the sensor recorded: R = H-alpha;
G and B = OIII (plus a little H-alpha leaking into G on most sensors).

## Dual-band: the palette

A dual-band image left as plain RGB gives a pink-grey nebula. Compose a palette. It can be composed on the linear
starless image or on the stretched one (the example below); on linear data each line can then be stretched to its
own strength, on stretched data the composition is simpler - try which keeps the weaker line better on this data.

**HOO** (the natural-looking default: red hydrogen, teal oxygen):
```
load sl2
split p_r p_g p_b
pm "($p_g$ + $p_b$) * 0.5"              # OIII = the mean of G and B
save p_o
rgbcomp p_r p_o p_o -out=sl3            # R = Ha, G = OIII, B = OIII
```
**Colour contrast between the lines: `run_tool palette`** (on the stretched starless image)
| palette | look | know |
|---|---|---|
| `foraxx` | gold and red fronts, teal cavities | Ha and OIII only, nothing synthetic |
| `sho` (also hso, osh, ohs, hos) | gold and blue, the Hubble look | needs an SII the data do not have: it is derived from Ha - always say so |
| `hoo`, `hoo_improved`, `hoo_warm`, `nbn` | red and teal | `improved` takes the Ha that leaks into G and B out of the OIII |

Why the plain pixel math for these comes out in one colour: dual-band OIII is several times fainter than Ha, so every
channel ends up mostly Ha. The tool takes the Ha leak out of the OIII, removes its large-scale noise, raises it to the
level of the Ha, maps the lines and puts the sky back to neutral. `oiii_boost` above 1 = more teal / blue. A named
`formula` runs the community script exactly as published instead, without that normalisation. QC: the cavities differ in
hue from the fronts; no teal or blue mottling in the empty sky (OIII noise raised too far: lower `oiii_boost`).
Without the user asking, the choice between the natural look (HOO) and Foraxx is yours - show both.

**By hand: is OIII strong enough?** `image_stats` on `p_r` and `p_o`: compare how far `p99.9` rises above the sky median in
each. If OIII rises less than about half as far as H-alpha, the picture comes out all red. Raise OIII about its own
sky level before composing (k = Ha rise / OIII rise, at most 2; s = OIII's sky median):
```
pm "min(<s> + ($p_o$ - <s>) * <k>, 1)"
save p_ob
rgbcomp p_r p_ob p_ob -out=sl3
```
This scales the oxygen signal and its noise together; it adds nothing. State the factor in the summary.

**Variants** (a stated choice; say which you used):
- Warmer / golden hydrogen: G = 0.8 x OIII + 0.2 x Ha -> `pm "$oiii$ * 0.8 + $sl_r$ * 0.2"` as the green channel.
- Hubble-like SHO from dual-band needs a synthetic SII (there is no SII in the data): only when the user asks, and
  say it is synthetic.

Local contrast and a saturation stretch (skill `stretching-finishing`) are what turn the composed palette into deep
red and teal. Never SCNR / `rmgreen` an HOO picture.

**Stars of dual-band data** carry the filter's colours, not their own (magenta / teal). Develop the star layer from
the calibrated RGB `stars.fit` (not from the palette), remove the magenta (`neg`, `rmgreen 0`, `neg`), keep them
unsaturated. If the user has a broadband capture of the same field, its stars may replace them (the user's data only).

## Mono cameras
- **Narrowband (SHO / HOO)**: stack each filter; register the stacks to each other; crop to the common area; remove
  each one's gradient; balance: `load oiii`, `linear_match ha 0 1` (and SII likewise) or the signal scaling above;
  compose `rgbcomp sii ha oiii -out=sho` (SHO) or `rgbcomp ha oiii oiii -out=hoo`. The green cast of SHO is tamed
  with `rmgreen 0` after the stretch - a stated artistic choice.
- **LRGB**: calibrate the RGB (`spcc` with `-monosensor` and the three filters), develop L and RGB to similar
  levels, then `rgbcomp -lum=L rgb -out=lrgb`. L carries the detail, RGB the colour.

## Judging colour
- The object's known colours (from the published picture and what it is): emission nebulae red (hydrogen) with teal
  (oxygen) where excited; reflection nebulae blue; dust brown; galaxy cores cream-yellow, arms blue with pink knots;
  globular clusters white-yellow with blue and orange stars. Yours should show the same kind, at a strength a viewer
  sees without looking for it.
- The sky stays neutral. A coloured sky is fixed at its cause (unequal channel sky levels), not by desaturating.
- Colour is never removed from regions of the picture to hide noise; colour noise is reduced by noise reduction
  and by keeping saturation off the sky with a mask.
- Narrowband survey maps (`reference_image source=survey survey=nsns_ha|nsns_oiii`) show where each line really is.
