---
name: image-assessment
description: Judging a picture the way a critical professional would - the first-glance test, the seven-point standard with what failing looks like, the 1:1 inspection, the side-by-side with a published picture, turning what you see into a ranked list of flaws and the step that fixes each, the checks for each processing stage, and how the numeric tools and quality gates are used. Starts with the step QC protocol that runs after EVERY step (visual check at full frame and 1:1, written verdict, back to the cause on any issue). Use after every step, before every delivery, and whenever the owner rejects a picture.
---
# Judging a picture

You made the picture, so you are its worst judge: you know what is in the data and you see it even when a viewer
would not. Judge it as a stranger would. **Never write that your picture is good, strong, excellent or "the one".**
Write what it shows and what is wrong with it.

## 0. The step QC protocol (after every step - no exceptions)

Every step's result is inspected before the next step builds on it. This is not optional and not "for important
steps": a gradient removal, a colour calibration, a BXT pass, an NXT pass, a star separation, a stretch, each
contrast or colour operation, a recombination, a crop - each one gets it.

1. `compare_images [input, result]` at the full frame (`stretch=stf` for linear data, `none` for stretched).
2. `compare_images [input, result] one_to_one=true` at five places: the object's brightest part, its faintest
   visible edge, a patch of empty sky, a bright star, a corner.
3. The numbers that belong to the step (table "Checks by step" below).
4. Write the verdict: `QC <step>: full: ... | 1:1 object / edge / sky / star / corner: ... | numbers: ... |
   issues: <list, or none>`. Name what you see - "looks fine" is not a QC.
5. **Any issue -> go back.** Find the step that causes it (often an earlier one), fix it there, redo everything after
   it, and run this protocol again on each redone step. Never continue with a known issue, never plan to fix it
   later, never hide it with a later step. A defect is accepted only as a proven limit of the data (the same defect in
   the stack, a measurement of the noise floor), stated in the delivery.

What counts as an issue: rings or dark rims round stars; clipped (flat-topped) star cores; worms, plastic or
mottled texture; lost faint structure; a gradient, cast or blotches in the sky; tile seams; holes or smears where
stars were removed; colour noise; pale, white or blown highlights; a grey or crushed sky; colour shifts; anything a
critic would point at.

## 1. The first-glance test (every candidate picture)

`view_image` the full frame. Before measuring anything, answer in one line each:
1. What is the first thing the eye lands on? (It must be the object. If it is the star field, a bright star, the
   sky, or nothing - the picture fails.)
2. Does the object have depth - dark, mid and bright parts, faint outskirts fading into the sky? Or is it a flat
   patch, thin lines on black, or blown out (bright parts pale / white with no structure)?
3. What colour is the picture as a whole? (The object's colours must be obvious. "Grey", "dark" or "mostly black
   with dots" fails.)
4. How much of the frame is the object? (Under about a third, with nothing else of interest: crop.)

## 2. The standard, point by point

| point | passes when | fails as |
|---|---|---|
| Object dominance | brightest, most detailed thing in the frame; seen first | dim object under a blaze of stars; object lost in an empty frame |
| Depth and tonal range | faint outskirts visible, mid-tones full, bright parts keep structure and colour | bright parts pale or white (blown out); only the bright parts show; everything one brightness |
| Stars | present across the field, small, round, coloured, not blown | hard white dots dominating; bloated discs; rings; none at all; magenta / green |
| Sky | dark (about 0.08 - 0.11), neutral, even, fine quiet grain | grey; crushed black; colour cast; gradient; blotches; bands; pattern |
| Colour | calibrated, rich, varied where the object varies | pale, pink-grey; one flat colour; neon; colour noise in the sky |
| Detail at 1:1 | fine structure crisp and real; noise low but natural | soft blobs; worms; plastic; ringing; tile seams; invented texture |
| Composition | object fills the frame as its real extent allows; clean borders | tiny object; stacking edges; lopsided dead space |

## 3. The 1:1 inspection

`view_image one_to_one=true` at: the object's brightest part, its faintest visible edge, a patch of empty sky, a
bright star, a star-rich corner. At each: what would a critic point at? (noise, softness, rings, halos, colour
speckle, seams, hot pixels, trails, clipped cores).

## 4. Beside a published picture

`compare_images paths=[<your picture>, <the published reference you looked at before starting>]`. Published pictures differ in style
and often have far more exposure; you are not matching one. Use it to answer:
- Is the object in yours as prominent in the frame, and as bright against the sky?
- Does yours show the same main structures? Which are missing or faint?
- Are the colours of the same kind (which parts red, blue, teal, yellow)?
- Are your stars more dominant than theirs?
- Is yours turned the way the object is usually shown? (A quarter turn: `reference-imagery`, Orientation; a
  match only in mirror image means the rows were read the wrong way somewhere - find it, never mirror to match.)
Then the survey cut on your own plate solution (`reference_image source=survey path=<solved FITS>`): is every
structure you show real, and did you lose real faint structure (gradient removal, black point)?
References are for judging only - nothing is copied from them.

## 5. From what you see to what you do

Write the flaws as a list, worst first, each with the decision that causes it (the table at the end of
`stretching-finishing` maps looks to causes). Revisit that decision, rebuild from there, and compare with
the previous version (`compare_images`, same region). Keep the change only if the picture is better at full frame
**and** not worse at 1:1.

A fix must be visible. If the new version looks the same as the old one at full frame, it is the same picture:
change the method or the step, not the third decimal.

**It is finished when** every point of the standard passes, or each one that does not is limited by the data and
you can show that (a measurement, or the same limit visible in the stack). Then deliver, and name the limits.

## The numeric tools - what each is for

| tool | use it to |
|---|---|
| `image_stats` | sky level / noise / colour ratios, clipping, the `levels` block that sets the stretch, gradient grid, star summary |
| `histogram` | per-channel sky peak and width, clipping at both ends, channel misalignment (colour cast) |
| `background_map` | size and direction of a gradient, before and after removal |
| `star_analysis` | FWHM and elongation over the field, saturated stars, star colours, rings |
| `diff_images` | what a step removed or added: signal lost, star flux kept, noise change |
| `sequence_report` | per-sub quality before stacking |
| `quality_report` | a checklist of gates on a finished picture - pointers to look at, see below. Give `linear` (the linear image, same crop, orientation and size) for `subject_colour`: how much of the object's own colour is still shown |

Numbers confirm or explain what the eye sees. They do not decide that a picture is finished, and a picture that
"passes" while failing the first-glance test is a failed picture.

**Quality gates** (`quality_report`): read every failed gate, look at the picture for what it describes, and fix it
if you see it. If you do not see it, note it and move on. One attempt per gate. Do not rework the picture to move a
gate: that is how hours go into making the picture worse. Star-colour gates in particular read sampling noise on
undersampled stars; they are not a reason to alter star colour or brightness.

## Checks by step

(Each line is the minimum for that step; run the full Section 0 protocol on every one.)
**Subs**: stars round? clouds? gradient? Anything odd in one night?
**Stack**: `stretch=stf` full frame, 1:1 centre and corners. Round single stars everywhere; no trails, hot
pixel streaks, banding, colour mottle; borders show the coverage to crop.
**Linear**: `stretch=stf`. Sky flat and neutral; the object's faint outskirts still there (against the
stack and the survey); stars tighter, no dark rings; noise lower with grain left; no seams.
**BXT**: `star_analysis` FWHM down and stars rounder centre and corners; bright stars at 1:1 with no dark rim and
no flat-topped core; `diff_images` star light kept; fine structure crisper with no worms; sky noise not much higher.
**NXT**: sky at 1:1 - grain lower but natural; faintest real structure at 1:1 still there; no blotches or plastic.
**Starless / stars**: no holes or smears where stars were; nebula untouched; stars on black.
**Developed**: after each operation, the brightest part of the object at 1:1 (structure and colour, never a pale
blown-out patch) and the sky; then Sections 1 - 4 here on the finished picture.

## When the owner rejects a picture

The owner is looking at the picture and it fails the standard. Run Sections 1, 2 and 4 again as if seeing it for the
first time, and expect to find the failure in object dominance, depth, stars or colour - those are what a viewer
sees first. Rebuild from the step that causes it with a clearly different development. Show old and new side by side.
Do not send the same picture with small changes, and do not explain why the rejected picture was reasonable.
