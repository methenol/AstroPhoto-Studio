---
name: narrowband-color
description: Colour for broadband and narrowband data - SPCC / PCC calibration, dual-band OSC (Ha + OIII: DWARF Duo-Band, Seestar LP, L-eXtreme / L-eNhance) extraction and palettes (HOO, Hubble-like SHO from dual-band, Foraxx, NBN), mono SHO / HOO / LRGB combination, star colour. Use whenever colour is decided.
---
# Colour

## Broadband OSC / RGB
- Colour calibration from the data: SPCC (`spcc "-oscsensor=<db name>" "-oscfilter=<db name>" "-whiteref=Average Spiral Galaxy"`:
  an argument with spaces is quoted as a whole) after plate solving; the pipeline does this with `white_balance=auto` (sensor and filter from headers;
  override `spcc_sensor` / `spcc_filter`). Sensor not in the database -> `pcc`. Neither possible -> background
  neutralisation + star colour balance (`white_balance=stars`), and say so.
- The SPCC sensor comes from the data: `inspect_dataset` gives `sensor_for_spcc` (from the headers: camera / instrument);
  `spcc_list oscsensor` lists the database names. Never pick a database entry because a device name looks similar - if
  the headers do not identify the sensor, say so and use `pcc` or ask the user.
- After SPCC the sky should be neutral (image_stats R/G, B/G within ~5 %) and stars should show a natural spread
  (blue-white hot stars, yellow-orange cool stars). An all-white star field = clipped / over-stretched stars.
- Green cast: OSC + broadband often carries a green excess -> SCNR (`rmgreen`, pipeline `scnr` 0.3-0.8). Never SCNR
  data where green carries real signal (HOO with OIII in G).

## Dual-band OSC (Ha + OIII through one filter)
- What the sensor recorded: R ~ Ha (656 nm); G and B ~ OIII (501 nm) (plus a little Ha leak into G/B on many sensors).
  SPCC in narrowband mode: `spcc ... -narrowband -rwl=656.28 -rbw=<bw> -gwl=500.7 -gbw=<bw> -bwl=500.7 -bbw=<bw>` with
  the filter's band widths (DWARF Duo-Band ~ Ha 18 nm / OIII 30 nm; L-eXtreme 7 nm; Seestar LP ~ 30 nm).
- Channel extraction (Siril): `seqextract_HaOIII <seq>` on the CFA sequence (before debayer) gives Ha_ and OIII_
  sequences (Ha at half resolution, or `-resample=ha|oiii`); or on a stacked image `extract_HaOIII`.
  Or split the RGB stack: Ha = R, OIII = (G + B) / 2 (Classic), OIII = (G + B - 0.3 R) / 2 (Ha leak removed).
- Palettes (state your choice to the user; ask if they have a preference and are watching):
  - **HOO** (natural-ish): R = Ha, G = OIII, B = OIII -> red Ha, teal OIII. `palette=hoo` / `hoo_improved`.
  - **Hubble-like SHO from dual-band**: a synthetic SII (e.g. SII = 0.3 R or (Ha + OIII)/2) - the
    Hubble_Palette_from_Dual-Band_OSC.py script (`palette=sho|hso|...`, `hubble_formula`). Say it is synthetic SII.
  - **Foraxx** (dynamic HOO / SHO weighting by OIII strength): `palette=foraxx`.
  - **NBN** (narrowband normalisation, OIII boost): `palette=nbn`, `oiii_boost`.
- OIII is usually much fainter: stretch / boost it separately (linear-fit OIII to Ha, or a stronger OIII stretch) before
  combining, or the nebula comes out monochrome red.
- Ha as luminance (`synthetic_luminance`): sharper detail, but desaturates OIII regions - use lightly.
- Stars in dual-band data look magenta / teal: separate the stars, keep them less saturated (`star_saturation` < 1)
  or replace star colour from an RGB/broadband capture if the user has one (their data only).

## Mono narrowband / LRGB
- Stack each filter, register the stacks together, crop to the common area, remove gradients per channel,
  linear-fit the weaker channels to the strongest (`pm` or Siril's linear match) if balancing, then combine:
  SHO: `rgbcomp SII Ha OIII -out=sho`; HOO: `rgbcomp Ha OIII OIII`; LRGB: `rgbcomp -lum=L R G B -out=lrgb`
  (stretch L and RGB to similar levels first). Classic SHO greens are tamed with SCNR or hue shifts (the colour grade),
  as a stated artistic choice.

## Judging colour
- Compare with references: survey colour (DSS2 colour is photographic, Pan-STARRS / DECaLS for galaxies) for which
  regions are red / blue; published narrowband images for palette looks. Never sample colour from a reference.
- Saturation boosts after stretching amplify chroma noise: denoise chroma (`chroma_denoise`) and check the sky at 1:1.
